"""Functional checks for frozen data, shared indexes and iterative retrieval."""

import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from trirag.config import DEFAULTS
from trirag.data.hotpotqa import load_hotpotqa
from trirag.data.io import save_dataset, load_processed
from trirag.data.schema import Document
from trirag.embeddings import HashEmbedder
from trirag.llm.base import LLMResponse
from trirag.retrievers import Components, make_retriever
from trirag.retrievers.base import RetrievalResult
from trirag.retrievers.bm25 import _item
from trirag.retrievers.ircot import IRCoTRetriever
from trirag.generation import pack_context


def components(tmp_path):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
    return Components(cfg, embedder=HashEmbedder(32))


def raw_example():
    return {"_id": "q1", "question": "Where was the author born?", "answer": "Dijon",
            "type": "bridge", "level": "hard", "context": [["A", [" First. ", "", "Second."]]],
            "supporting_facts": [["A", 2]]}


def test_sentences_manifest_and_old_schema(tmp_path):
    path = tmp_path / "raw.json"
    path.write_text(json.dumps([raw_example()]))
    ds = load_hotpotqa(path)
    assert ds.examples[0].gold_sentence_ids == [["A", 2]]
    doc = ds.corpora["all"][0]
    assert len(doc.meta["sentences"]) == 3
    for sent in doc.meta["sentences"]:
        assert doc.text[sent["start"]:sent["end"]] == sent["text"]
    out = tmp_path / "processed"
    save_dataset(ds, out)
    assert load_processed(out) == ds
    save_dataset(ds, out)
    changed = copy.deepcopy(ds)
    changed.examples[0].question = "changed"
    with pytest.raises(ValueError, match="frozen"):
        save_dataset(changed, out)
    with (out / "corpora/all.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        load_processed(out)


def test_context_tracks_only_complete_source_sentences():
    text = "Short sentence. " + "Long sentence " * 200
    doc = Document("a", "A", text, {"sentences": [
        {"sentence_id": ["a", 0], "start": 0, "end": 15, "text": text[:15]},
        {"sentence_id": ["a", 1], "start": 15, "end": len(text), "text": text[15:]},
    ]})
    item = _item(doc, 1.0)
    ctx = pack_context([item], 60)
    assert ctx.sentence_ids == [["a", 0]]
    assert pack_context([replace(item, kind="summary")], 60).sentence_ids == []


@pytest.mark.parametrize("invalid", ["index", "variant"])
def test_reject_invalid_sources(tmp_path, invalid):
    ex = raw_example()
    rows = [ex]
    if invalid == "index":
        ex["supporting_facts"][0][1] = 902
    else:
        other = copy.deepcopy(ex)
        other["_id"] = "q2"
        other["context"][0][1][0] = "Different."
        rows.append(other)
    path = tmp_path / "raw.json"
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        load_hotpotqa(path)


def test_shared_indexes_survive_new_components(tmp_path, monkeypatch):
    docs = [Document("a", "A", "Paris France"), Document("b", "B", "Berlin Germany")]
    c = components(tmp_path)
    bm25 = make_retriever("bm25", {"k1": 1.5, "b": 0.75}, c)
    dense = make_retriever("dense", {}, c)
    bm25.ensure_index(docs)
    dense.ensure_index(docs)
    c2 = components(tmp_path)
    monkeypatch.setattr(c2.embedder, "encode", lambda *a, **kw: pytest.fail("document vectors rebuilt"))
    hybrid = make_retriever("hybrid", {"rerank": True}, c2)
    hybrid.build_index(docs, tmp_path / "hybrid")
    assert hybrid.bm25.index_dir == bm25.index_dir
    assert hybrid.dense.index_dir == dense.index_dir
    ircot = make_retriever("ircot", {}, c2)
    ircot.build_index(docs, tmp_path / "ircot")
    assert ircot.dense.index_dir == dense.index_dir
    old = dense.index_dir
    dense.ensure_index([replace(docs[0], text="changed"), docs[1]])
    assert dense.index_dir != old


def test_hybrid_reranks_content(tmp_path, monkeypatch):
    docs = [Document("a", "A", "alpha"), Document("b", "B", "beta")]
    hybrid = make_retriever("hybrid", {"rerank": True}, components(tmp_path))
    hybrid.build_index(docs, tmp_path / "hybrid")
    monkeypatch.setattr(hybrid.bm25, "scores", lambda q: np.array([3.0, 1.0]))
    monkeypatch.setattr(hybrid.dense, "scores", lambda q: np.array([3.0, 1.0]))

    class Reranker:
        def predict(self, pairs, **kwargs):
            return np.array([1.0 if "beta" in text else -1.0 for query, text in pairs])

    monkeypatch.setattr("trirag.retrievers.hybrid.get_reranker", lambda *a: Reranker())
    assert hybrid.retrieve("beta", 1).ranked_doc_ids() == ["b"]


@pytest.mark.parametrize("stop", ["done", "repeat", "no_new", "max_rounds"])
def test_ircot_two_hop_and_stop(tmp_path, monkeypatch, stop):
    c = components(tmp_path)

    class StepLLM:
        def generate_full(self, prompt, **kwargs):
            if stop == "repeat":
                step = {"sentence": "original", "done": False}
            else:
                step = {"sentence": "The author was born in Dijon.", "done": stop == "done"}
            return LLMResponse(json.dumps(step), 12, 8), False

    c.__dict__["answer_llm"] = StepLLM()
    r = IRCoTRetriever("ircot", {"max_rounds": 2}, c)
    first = Document("first", "Book", "Author is Eiffel.")
    second = Document("second", "Eiffel", "Born in Dijon.")
    queries = []

    def retrieve(query, k):
        queries.append(query)
        doc = first if len(queries) == 1 or stop == "no_new" else second
        return RetrievalResult([_item(doc, 1.0)])

    monkeypatch.setattr(r.dense, "retrieve", retrieve)
    result = r.retrieve("original", 10)
    expected = {"done": "sufficient_evidence", "repeat": "repeated_query",
                "no_new": "no_new_evidence", "max_rounds": "max_rounds"}
    assert result.extra["stop_reason"] == expected[stop]
    if stop == "max_rounds":
        assert set(result.ranked_doc_ids()) == {"first", "second"}
        assert queries[1] == "The author was born in Dijon."
    assert all(item.kind == "chunk" for item in result.items)


def test_ircot_one_round_matches_dense(tmp_path):
    c = components(tmp_path)
    docs = [Document("a", "A", "Paris France"), Document("b", "B", "Berlin Germany")]
    r = IRCoTRetriever("ircot", {"max_rounds": 1}, c)
    r.build_index(docs, tmp_path / "ircot")
    loaded = IRCoTRetriever("ircot", {"max_rounds": 1}, components(tmp_path))
    loaded.load(tmp_path / "ircot")
    for query in ["Paris", "Berlin"]:
        assert loaded.retrieve(query, 2).ranked_doc_ids() == r.dense.retrieve(query, 10).ranked_doc_ids()[:2]
