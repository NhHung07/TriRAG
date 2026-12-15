"""Unit tests & offline smoke tests cho thành phần LightRAG (0 tốn API quota)."""

from __future__ import annotations

from pathlib import Path

import pytest

from trirag.config import DEFAULTS
from trirag.data.schema import Dataset, Document, QAExample
from trirag.embeddings import HashEmbedder
from trirag.eval.runner import ExperimentRunner
from trirag.llm.base import CachedLLM, SQLiteCache, UsageTracker
from trirag.llm.fake import FakeBackend
from trirag.retrievers import Components, Retriever, make_retriever
from trirag.retrievers.lightrag_adapter import LightRAGRetriever, _split_sources
from trirag.utils import read_json, read_jsonl, write_json


def _toy_docs() -> list[Document]:
    items = [
        ("doc-1", "Paris", "Paris is the capital of France and is home to the Eiffel Tower."),
        ("doc-2", "Eiffel Tower", "The Eiffel Tower was built by Gustave Eiffel in Paris in 1889."),
        ("doc-3", "Berlin", "Berlin is the capital of Germany and is known for the Brandenburg Gate."),
        ("doc-4", "LightRAG", "LightRAG combines dual-level knowledge graph retrieval with vector chunk search."),
    ]
    return [Document(doc_id=i, title=t, text=txt) for i, t, txt in items]


def _make_components(tmp_path: Path) -> tuple[Components, FakeBackend, UsageTracker]:
    cfg = dict(DEFAULTS)
    cfg["paths"] = {k: str(tmp_path / v) for k, v in DEFAULTS["paths"].items()}
    tracker = UsageTracker()
    backend = FakeBackend(responder=lambda _p, _s: "Paris<SEP>Eiffel Tower")
    llm = CachedLLM(backend, SQLiteCache(tmp_path / "cache.sqlite"), rpm=None, tracker=tracker, default_tag="test")
    comp = Components(cfg, answer_llm=llm, index_llm=llm, judge_llm=llm, embedder=HashEmbedder(dim=128))
    return comp, backend, tracker


def test_split_sources_and_resolve_sources(tmp_path: Path):
    """Kiểm tra tách chuỗi file_path đa định dạng và tra cứu fallback qua chunk_to_doc."""
    valid = {"doc-1", "doc-2", "doc-3"}
    parsed = _split_sources("doc-1<SEP>doc-2, unknown-doc;\n doc-1\ndoc-3", valid)
    assert parsed == ["doc-1", "doc-2", "doc-3"]
    assert _split_sources("", valid) == []

    comp, _, _ = _make_components(tmp_path)
    retriever = LightRAGRetriever("lightrag", {"type": "lightrag"}, comp)
    retriever.valid_doc_ids = valid
    retriever.chunk_to_doc = {"chunk-a": "doc-2", "chunk-b": "doc-3"}

    # Ưu tiên file_path hợp lệ
    assert retriever._resolve_sources({"file_path": "doc-1<SEP>bad-id", "source_id": "chunk-a"}) == ["doc-1"]
    # Fallback sang source_id -> chunk_to_doc khi file_path rỗng hoặc không hợp lệ
    assert retriever._resolve_sources({"file_path": "invalid", "source_id": "chunk-a<SEP>chunk-b<SEP>chunk-a"}) == [
        "doc-2",
        "doc-3",
    ]


def test_lightrag_retrieve_parses_items_and_falls_back_to_naive(tmp_path: Path):
    """Kiểm tra đóng gói chunk/relation/entity và cơ chế fallback sang naive khi KG rỗng."""
    comp, _, _ = _make_components(tmp_path)
    retriever = LightRAGRetriever(
        "lightrag",
        {"type": "lightrag", "mode": "hybrid", "max_chunk_tokens": 6, "max_relations": 1, "max_entities": 1},
        comp,
    )
    retriever.valid_doc_ids = {"doc-1", "doc-2"}
    retriever.chunk_to_doc = {"c-2": "doc-2"}

    calls: list[str] = []

    class _FakeRAG:
        def __init__(self, empty_first: bool):
            self.empty_first = empty_first

        def query_data(self, _query: str, param):
            calls.append(param.mode)
            if self.empty_first and param.mode != "naive":
                return {"data": {"chunks": [], "relationships": [], "entities": []}}
            return {
                "data": {
                    "chunks": [{"content": "one two three four five six seven eight", "file_path": "doc-1"}],
                    "relationships": [
                        {"src_id": "Paris", "tgt_id": "Eiffel Tower", "keywords": "located_in", "description": "In Paris", "source_id": "c-2"},
                        {"src_id": "Extra", "tgt_id": "Rel", "keywords": "k", "description": "ignored", "file_path": "doc-1"},
                    ],
                    "entities": [
                        {"entity_name": "Paris", "entity_type": "city", "description": "Capital", "file_path": "doc-1"},
                        {"entity_name": "Ignored", "entity_type": "x", "description": "ignored", "file_path": "doc-2"},
                    ],
                },
                "metadata": {"keywords": {"high_level": ["capital"], "low_level": ["Paris"]}},
            }

    retriever.rag = _FakeRAG(empty_first=True)
    res = retriever._retrieve("Where is Eiffel Tower?", top_k=2)

    assert calls == ["hybrid", "naive"]
    assert [it.kind for it in res.items] == ["chunk", "relation", "entity"]
    assert res.items[0].source_doc_ids == ["doc-1"]
    assert len(res.items[0].text.split()) <= 6
    assert res.items[1].source_doc_ids == ["doc-2"]
    assert res.items[0].score > res.items[1].score > res.items[2].score
    assert res.extra["mode"] == "hybrid"
    assert res.extra["n_chunks"] == 1
    assert res.extra["n_relations"] == 2
    assert res.extra["n_entities"] == 2
    assert res.extra["keywords"] == {"high_level": ["capital"], "low_level": ["Paris"]}


def test_lightrag_resume_skips_processed_and_preserves_valid_doc_ids(tmp_path: Path, monkeypatch):
    """Kiểm tra _build bỏ qua tài liệu status=='processed', chèn lại doc lỗi/mới và giữ đủ valid_doc_ids."""
    comp, _, _ = _make_components(tmp_path)
    docs = [
        Document(doc_id="doc-1", title="D1", text="already processed"),
        Document(doc_id="doc-2", title="D2", text="failed earlier"),
        Document(doc_id="doc-3", title="D3", text="brand new"),
    ]
    idx_dir = tmp_path / "indexes" / "lightrag" / "all"
    idx_dir.mkdir(parents=True)
    write_json(
        idx_dir / "kv_store_doc_status.json",
        {
            "doc-1": {"status": "processed"},
            "doc-2": {"status": "failed"},
        },
    )

    inserted: list[tuple[list[str], list[str], list[str]]] = []

    class _StubRAG:
        def insert(self, texts, ids, file_paths):
            inserted.append((list(texts), list(ids), list(file_paths)))

        async def finalize_storages(self):
            return None

    stub = _StubRAG()
    retriever = LightRAGRetriever("lightrag", {"type": "lightrag", "insert_batch_size": 10}, comp)
    monkeypatch.setattr(retriever, "_make_rag", lambda _dir, _tag: stub)

    # Tránh phụ thuộc loop event thực khi stub finalize_storages
    import lightrag.utils as lr_utils

    class _FakeLoop:
        def run_until_complete(self, coro):
            coro.close()
            return None

    monkeypatch.setattr(lr_utils, "always_get_an_event_loop", lambda: _FakeLoop())

    extra = retriever._build(docs, idx_dir)
    assert extra == {"mode": "hybrid"}
    assert len(inserted) == 1
    assert inserted[0][1] == ["doc-2", "doc-3"]
    assert inserted[0][2] == ["doc-2", "doc-3"]
    assert set(read_json(idx_dir / "valid_doc_ids.json")) == {"doc-1", "doc-2", "doc-3"}

    # Nếu tất cả đã processed thì không gọi insert thêm lần nào
    write_json(
        idx_dir / "kv_store_doc_status.json",
        {"doc-1": {"status": "processed"}, "doc-2": {"status": "processed"}, "doc-3": {"status": "processed"}},
    )
    inserted.clear()
    retriever._build(docs, idx_dir)
    assert inserted == []
    assert set(read_json(idx_dir / "valid_doc_ids.json")) == {"doc-1", "doc-2", "doc-3"}


def test_lightrag_share_index_ablation_and_runner_offline(tmp_path: Path):
    """Kiểm tra chia sẻ chỉ mục share_index_from giữa hybrid/local/global/naive qua ExperimentRunner."""
    docs = _toy_docs()
    valid_ids = {d.doc_id for d in docs}
    ds = Dataset(
        name="toy_lightrag",
        corpora={"all": docs},
        examples=[
            QAExample(
                qid="q1",
                question="Which tower is in Paris?",
                answers=["Eiffel Tower"],
                gold_doc_ids=["doc-1", "doc-2"],
                corpus_id="all",
                meta={"type": "bridge"},
            )
        ],
    )
    cfg = {
        **DEFAULTS,
        "experiment": "exp_lightrag_ablation",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "index_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "methods": {
            "lightrag": {"type": "lightrag", "mode": "hybrid", "max_async": 1, "embedding_max_async": 1},
            "lightrag_local": {"type": "lightrag", "mode": "local", "share_index_from": "lightrag"},
            "lightrag_global": {"type": "lightrag", "mode": "global", "share_index_from": "lightrag"},
            "lightrag_naive": {"type": "lightrag", "mode": "naive", "share_index_from": "lightrag"},
        },
    }
    comp, _, _ = _make_components(tmp_path)
    runner = ExperimentRunner(cfg, components=comp, dataset=ds)

    for method, expected_mode in [
        ("lightrag", "hybrid"),
        ("lightrag_local", "local"),
        ("lightrag_global", "global"),
        ("lightrag_naive", "naive"),
    ]:
        out_path = runner.run(method, retrieval_only=True)
        rows = list(read_jsonl(out_path))
        assert len(rows) == 1
        row = rows[0]
        assert row["retrieval_extra"]["mode"] == expected_mode
        assert "retrieval_metrics" in row
        assert set(row["context_doc_ids"]) <= valid_ids

        idx_dir = tmp_path / "indexes" / "exp_lightrag_ablation" / method / "all"
        assert Retriever.is_built(idx_dir)
        stats = read_json(idx_dir / "index_stats.json")
        if method != "lightrag":
            assert (idx_dir / "shared_from.json").exists()
            assert stats["llm"]["calls"] == 0
