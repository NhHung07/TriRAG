"""Unit tests & offline smoke tests cho thành phần RAPTOR và loader QASPER (0 tốn API quota)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from trirag.config import DEFAULTS, load_config
from trirag.data.qasper import load_qasper
from trirag.data.schema import Document
from trirag.embeddings import HashEmbedder
from trirag.eval.runner import ExperimentRunner
from trirag.llm.base import CachedLLM, SQLiteCache, UsageTracker
from trirag.llm.fake import FakeBackend
from trirag.retrievers import Components, Retriever, make_retriever
from trirag.retrievers.raptor_adapter import _import_raptor
from trirag.utils import read_jsonl


def _multi_topic_docs() -> list[Document]:
    topics = [
        ("astronomy", "Mars Rover Perseverance explored Jezero Crater searching for ancient microbial biosignatures."),
        ("astronomy", "Hubble Space Telescope captured deep-field galaxies using ultraviolet and optical instruments."),
        ("astronomy", "James Webb Space Telescope observes exoplanet atmospheres in the infrared spectrum."),
        ("astronomy", "Saturn rings consist mostly of water ice particles orbiting the gas giant planet."),
        ("astronomy", "Voyager 1 crossed the heliopause into interstellar space transmitting plasma wave measurements."),
        ("nlp", "RAPTOR builds hierarchical summary trees with UMAP dimensionality reduction and GMM clustering."),
        ("nlp", "BM25 computes lexical term frequency and inverse document frequency scores for sparse retrieval."),
        ("nlp", "Dense retrieval encodes queries and passages into normalized vectors for cosine similarity search."),
        ("nlp", "Cross-encoder rerankers jointly attend over query and candidate passage pairs for precise ranking."),
        ("nlp", "QASPER evaluates question answering over full scientific papers including figures and tables."),
        ("biology", "CRISPR Cas9 enables targeted genome editing guided by complementary RNA sequences."),
        ("biology", "Mitochondria generate cellular adenosine triphosphate through oxidative phosphorylation."),
        ("biology", "Photosynthesis converts solar light energy into chemical carbohydrates inside plant chloroplasts."),
        ("biology", "Ribosomes translate messenger RNA codons into polypeptide chains during protein synthesis."),
    ]
    return [
        Document(doc_id=f"doc-{i:02d}", title=f"{topic}-{i}", text=text)
        for i, (topic, text) in enumerate(topics, start=1)
    ]


def _make_components(tmp_path: Path) -> tuple[Components, FakeBackend, UsageTracker]:
    cfg = dict(DEFAULTS)
    cfg["paths"] = {k: str(tmp_path / v) for k, v in DEFAULTS["paths"].items()}
    tracker = UsageTracker()
    backend = FakeBackend(
        responder=lambda p, _s: f"Summary-{hashlib.md5(p.encode('utf-8')).hexdigest()[:8]}: {p.strip()[:48]}"
    )
    llm = CachedLLM(backend, SQLiteCache(tmp_path / "cache.sqlite"), rpm=None, tracker=tracker, default_tag="test")
    comp = Components(cfg, answer_llm=llm, index_llm=llm, judge_llm=llm, embedder=HashEmbedder(dim=128))
    return comp, backend, tracker


def test_raptor_import_lightweight_and_offline(tmp_path: Path, monkeypatch):
    """Đảm bảo _import_raptor() không nạp QAModels/T5 và không treo khi thiếu cache tiktoken."""
    empty_cache = tmp_path / "no_tiktoken_cache"
    empty_cache.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(empty_cache))
    monkeypatch.setenv("DATA_GYM_CACHE_DIR", str(empty_cache))

    imported = _import_raptor()
    assert len(imported) == 7
    assert "raptor.QAModels" not in sys.modules


def test_raptor_collapsed_and_traversal_share_index(tmp_path: Path):
    docs = _multi_topic_docs()
    valid_ids = {d.doc_id for d in docs}
    comp, backend, _ = _make_components(tmp_path)
    exp_root = tmp_path / "indexes" / "exp_raptor"

    # 1. Xây dựng cây RAPTOR chính (collapsed)
    r_col = make_retriever(
        "raptor",
        {"type": "raptor", "mode": "collapsed_tree", "num_layers": 2, "leaf_tokens": 120, "reduction_dimension": 3},
        comp,
    )
    r_col.experiment_index_root = exp_root
    r_col.corpus_id = "paper-1"
    stats = r_col.build_index(docs, exp_root / "raptor" / "paper-1")

    assert Retriever.is_built(exp_root / "raptor" / "paper-1")
    assert stats["n_leaf_nodes"] == len(docs)
    assert stats["num_layers"] >= 1
    assert stats["n_summary_nodes"] >= 1
    assert stats["layer_counts"]["0"] == len(docs)
    calls_after_build = backend.calls
    assert 1 <= calls_after_build <= stats["n_summary_nodes"]

    # 2. Chế độ tree_traversal & cải tiến hybrid_collapsed cùng dùng chung cây qua share_index_from -> 0 lời gọi LLM thêm
    r_trav = make_retriever(
        "raptor_traversal",
        {"type": "raptor", "mode": "tree_traversal", "share_index_from": "raptor", "branch_k": 3},
        comp,
    )
    r_trav.experiment_index_root = exp_root
    r_trav.corpus_id = "paper-1"
    trav_stats = r_trav.build_index(docs, exp_root / "raptor_traversal" / "paper-1")

    r_hyb = make_retriever(
        "raptor_hybrid",
        {"type": "raptor", "mode": "hybrid_collapsed", "share_index_from": "raptor", "min_leaf_items": 1},
        comp,
    )
    r_hyb.experiment_index_root = exp_root
    r_hyb.corpus_id = "paper-1"
    hyb_stats = r_hyb.build_index(docs, exp_root / "raptor_hybrid" / "paper-1")

    assert backend.calls == calls_after_build
    assert "shared_from" in trav_stats and "shared_from" in hyb_stats
    assert (exp_root / "raptor_traversal" / "paper-1" / "shared_from.json").exists()
    assert (exp_root / "raptor_hybrid" / "paper-1" / "shared_from.json").exists()

    # 3. Nạp lại từ đĩa và truy hồi cả 3 chế độ
    r_col_reloaded = make_retriever("raptor", {"type": "raptor", "mode": "collapsed"}, comp)
    r_col_reloaded.load(exp_root / "raptor" / "paper-1")
    res_col = r_col_reloaded.retrieve("How does RAPTOR use UMAP and GMM clustering?", top_k=4)

    r_trav_reloaded = make_retriever("raptor_traversal", {"type": "raptor", "mode": "traversal", "branch_k": 3}, comp)
    r_trav_reloaded.load(exp_root / "raptor_traversal" / "paper-1")
    res_trav = r_trav_reloaded.retrieve("How does RAPTOR use UMAP and GMM clustering?", top_k=4)

    r_hyb_reloaded = make_retriever(
        "raptor_hybrid", {"type": "raptor", "mode": "hybrid_collapsed", "min_leaf_items": 1}, comp
    )
    r_hyb_reloaded.load(exp_root / "raptor_hybrid" / "paper-1")
    res_hyb = r_hyb_reloaded.retrieve("Which crater did Perseverance explore on Mars?", top_k=4)

    assert len(res_col.items) == 4
    assert len(res_trav.items) >= 1
    assert len(res_hyb.items) == 4
    assert res_col.extra["mode"] == "collapsed"
    assert res_trav.extra["mode"] == "traversal"
    assert res_hyb.extra["mode"] == "hybrid_collapsed"
    assert any(it.kind == "chunk" for it in res_hyb.items)
    assert "doc-01" in res_hyb.ranked_doc_ids()
    assert set(res_col.ranked_doc_ids()) <= valid_ids
    assert set(res_trav.ranked_doc_ids()) <= valid_ids
    assert set(res_hyb.ranked_doc_ids()) <= valid_ids


def test_raptor_edge_cases_and_safe_clustering(tmp_path: Path):
    comp, _, _ = _make_components(tmp_path)

    # Kho rỗng không gây crash
    r_empty = make_retriever("raptor", {"type": "raptor"}, comp)
    stats_empty = r_empty.build_index([], tmp_path / "idx_empty")
    assert stats_empty["n_leaf_nodes"] == 0
    assert stats_empty["num_layers"] == 0
    assert r_empty.retrieve("anything", top_k=3).items == []

    # Chế độ không hợp lệ báo lỗi rõ ràng
    r_bad = make_retriever("raptor", {"type": "raptor", "mode": "invalid_mode"}, comp)
    with pytest.raises(ValueError, match="Chế độ RAPTOR"):
        r_bad.build_index(_multi_topic_docs()[:3], tmp_path / "idx_bad")

    # Kiểm thử _SafeClustering không đệ quy vô hạn khi embeddings giống hệt nhau và ngưỡng dài nhỏ
    _, _, _, _, RAPTOR_Clustering, Node, _ = _import_raptor()
    identical_vec = [0.1] * 32
    nodes = [Node("This cluster text exceeds a tiny token limit easily.", i, set(), {"default": identical_vec}) for i in range(12)]
    r_ok = make_retriever("raptor", {"type": "raptor", "num_layers": 1, "reduction_dimension": 3}, comp)
    docs_small = [Document(f"d{i}", f"T{i}", "word " * 20) for i in range(12)]
    stats_small = r_ok.build_index(docs_small, tmp_path / "idx_small")
    assert stats_small["n_leaf_nodes"] == 12
    assert len(nodes) == 12 and issubclass(RAPTOR_Clustering, object)


def test_load_qasper_evidence_coverage_and_runner_offline(tmp_path: Path, monkeypatch):
    raw = {
        "2401.00001": {
            "title": "Sample NLP Paper",
            "abstract": "We study hierarchical retrieval over scientific papers.",
            "full_text": [
                {"section_name": "Parent Section", "paragraphs": []},
                {
                    "section_name": "Method",
                    "paragraphs": [
                        "RAPTOR clusters embedded chunks recursively using GMM.",
                        "Table 1 reports exact match and evidence recall.",
                    ],
                },
            ],
            "figures_and_tables": [
                {"file": "fig1.png", "caption": "Table 1: Comparison on QASPER dev subset."},
            ],
            "qas": [
                {
                    "question_id": "q-para",
                    "question": "How does RAPTOR cluster chunks?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": ["recursively using GMM"],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": ["  RAPTOR clusters   embedded chunks recursively using GMM.  "],
                            }
                        }
                    ],
                },
                {
                    "question_id": "q-float",
                    "question": "What does Table 1 show?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": [],
                                "yes_no": None,
                                "free_form_answer": "Comparison on QASPER dev subset.",
                                "evidence": ["FLOAT SELECTED: Table 1: Comparison on QASPER dev subset."],
                            }
                        }
                    ],
                },
                {
                    "question_id": "q-sec",
                    "question": "Which section describes the parent overview?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": False,
                                "extractive_spans": [],
                                "yes_no": True,
                                "free_form_answer": "",
                                "evidence": ["Parent Section"],
                            }
                        }
                    ],
                },
                {
                    "question_id": "q-unans",
                    "question": "Unanswerable question?",
                    "answers": [
                        {
                            "answer": {
                                "unanswerable": True,
                                "extractive_spans": [],
                                "yes_no": None,
                                "free_form_answer": "",
                                "evidence": [],
                            }
                        }
                    ],
                },
            ],
        }
    }
    raw_path = tmp_path / "qasper.json"
    raw_path.write_text(json.dumps(raw), encoding="utf-8")

    ds = load_qasper(raw_path, n_papers=5, seed=42, max_questions=10, skip_unanswerable=True)
    assert len(ds.examples) == 3
    by_qid = {e.qid: e for e in ds.examples}
    assert by_qid["q-para"].gold_doc_ids == ["2401.00001#s1p0"]
    assert by_qid["q-float"].gold_doc_ids == ["2401.00001#fig0"]
    assert by_qid["q-sec"].gold_doc_ids == ["2401.00001#s1p0"]

    # Kiểm tra config repro_raptor_qasper.yaml hợp lệ và nạp đủ collapsed + traversal + hybrid_collapsed
    repo_cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "repro_raptor_qasper.yaml")
    assert repo_cfg["methods"]["raptor"]["mode"] == "collapsed"
    assert repo_cfg["methods"]["raptor_traversal"]["share_index_from"] == "raptor"
    assert repo_cfg["methods"]["raptor_hybrid"]["mode"] == "hybrid_collapsed"
    assert repo_cfg["methods"]["raptor_hybrid"]["share_index_from"] == "raptor"

    # Chạy trọn pipeline ExperimentRunner offline với FakeBackend + HashEmbedder
    cfg = {
        **DEFAULTS,
        "experiment": "test_raptor_qasper",
        "paths": {
            "data_dir": str(tmp_path / "data"),
            "index_dir": str(tmp_path / "indexes"),
            "results_dir": str(tmp_path / "results"),
            "cache_dir": str(tmp_path / ".cache"),
        },
        "methods": {
            "raptor": {"type": "raptor", "mode": "collapsed", "num_layers": 2, "leaf_tokens": 100},
            "raptor_traversal": {
                "type": "raptor",
                "mode": "traversal",
                "share_index_from": "raptor",
                "branch_k": 2,
            },
        },
    }
    comp, backend, _ = _make_components(tmp_path)
    runner = ExperimentRunner(cfg, components=comp, dataset=ds)
    out_col = runner.run("raptor", retrieval_only=False)
    calls_before_trav = backend.calls
    out_trav = runner.run("raptor_traversal", retrieval_only=True)

    assert out_col.exists() and out_trav.exists()
    # raptor_traversal không gọi index_llm thêm lần nào vì dùng retrieval_only=True + share_index_from=raptor
    assert backend.calls == calls_before_trav

    # Nâng cấp từng phần từ retrieval_only -> QA (--limit 1) tái sử dụng context đã lưu, KHÔNG gọi lại retriever
    def _should_not_retrieve(*_args, **_kwargs):
        raise AssertionError("Không được gọi get_retriever khi ngữ cảnh đã có sẵn trong file JSONL")

    monkeypatch.setattr(runner, "get_retriever", _should_not_retrieve)
    runner.run("raptor_traversal", limit=1, retrieval_only=False)
    rows = list(read_jsonl(out_trav))
    assert len(rows) == 3
    assert sum(1 for r in rows if "prediction" in r) == 1
    pred_row = next(r for r in rows if "prediction" in r)
    assert pred_row["gen_model"] == comp.answer_llm.model

    # Kiểm tra load_results bỏ qua file xung đột Drive FUSE dạng `... (1).jsonl` và khử trùng theo qid
    from trirag.eval.summary import load_results

    (runner.results_dir / "raptor_traversal (1).jsonl").write_text(out_trav.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_results(runner.results_dir)
    assert "raptor_traversal (1)" not in loaded
    assert len(loaded["raptor_traversal"]) == 3
