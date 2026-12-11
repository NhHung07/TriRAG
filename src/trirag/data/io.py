"""Lưu / nạp bộ dữ liệu đã tiền xử lý và chọn loader theo cấu hình."""

from __future__ import annotations

from pathlib import Path
import hashlib

from ..utils import append_jsonl, read_json, read_jsonl, write_json
from .schema import Dataset, Document, QAExample


def _checksums(out_dir: Path, corpus_files: dict) -> dict[str, str]:
    names = ["examples.jsonl"] + [f"corpora/{name}" for name in corpus_files.values()]
    return {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in names}


def processed_dir(cfg: dict) -> Path:
    shared = cfg.get("dataset", {}).get("processed_path")
    if shared:
        from ..utils import PROJECT_ROOT
        path = Path(shared)
        return path if path.is_absolute() else PROJECT_ROOT / path
    return Path(cfg["paths"]["data_dir"]) / "processed" / cfg["experiment"]


def save_dataset(ds: Dataset, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    if (out_dir / "manifest.json").exists():
        previous = load_processed(out_dir)
        if previous != ds:
            raise ValueError("Dataset is frozen; choose a new experiment for changed data")
        return
    (out_dir / "corpora").mkdir(parents=True, exist_ok=True)
    ex_path = out_dir / "examples.jsonl"
    ex_path.unlink(missing_ok=True)
    append_jsonl(ex_path, (e.to_dict() for e in ds.examples))
    for cid, docs in ds.corpora.items():
        p = out_dir / "corpora" / f"{_safe(cid)}.jsonl"
        p.unlink(missing_ok=True)
        append_jsonl(p, (d.to_dict() for d in docs))
    corpus_files = {cid: f"{_safe(cid)}.jsonl" for cid in ds.corpora}
    write_json(out_dir / "meta.json", {**ds.stats(), "corpus_files": corpus_files, "source": ds.meta})
    write_json(out_dir / "manifest.json", {
        "schema_version": 2, "qids": [e.qid for e in ds.examples],
        "doc_ids": {cid: [d.doc_id for d in docs] for cid, docs in ds.corpora.items()},
        "checksums": _checksums(out_dir, corpus_files), "source": ds.meta,
    })


def load_processed(out_dir: str | Path) -> Dataset:
    out_dir = Path(out_dir)
    meta = read_json(out_dir / "meta.json")
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["checksums"] != _checksums(out_dir, meta["corpus_files"]):
            raise ValueError(f"Dataset checksum mismatch in {out_dir}")
    examples = [QAExample.from_dict(d) for d in read_jsonl(out_dir / "examples.jsonl")]
    corpora = {
        cid: [Document.from_dict(d) for d in read_jsonl(out_dir / "corpora" / fname)]
        for cid, fname in meta["corpus_files"].items()
    }
    return Dataset(meta["name"], examples, corpora, meta.get("source", {}))


def _safe(cid: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in cid)


def build_dataset(cfg: dict, llm=None) -> Dataset:
    """Tạo Dataset từ dữ liệu thô theo ``cfg['dataset']``."""
    from ..utils import PROJECT_ROOT

    d = dict(cfg["dataset"])
    name = d.pop("name")

    def path(key: str) -> Path:
        p = Path(d.pop(key))
        return p if p.is_absolute() else PROJECT_ROOT / p

    if name == "hotpotqa":
        from .hotpotqa import load_hotpotqa

        return load_hotpotqa(path("path"), d.get("n_questions", 300), cfg.get("seed", 42), d.get("stratify", "balanced"))
    if name == "qasper":
        from .qasper import load_qasper

        return load_qasper(path("path"), d.get("n_papers", 15), cfg.get("seed", 42), d.get("max_questions", 100))
    if name == "ultradomain":
        from .ultradomain import load_ultradomain

        return load_ultradomain(
            path("path"),
            d.get("max_tokens", 150_000),
            d.get("chunk_tokens", 1200),
            llm=llm,
            **d.get("questions", {}),
        )
    if name == "vi_docs":
        from .vi_docs import load_vi

        qp = path("questions_path") if d.get("questions_path") else None
        return load_vi(path("input_dir"), qp, d.get("max_tokens", 400), d.get("overlap_tokens", 50))
    if name == "erqa":
        from .erqa import load_erqa

        return load_erqa(path("path"), **d)
    raise ValueError(f"Bộ dữ liệu không hỗ trợ: {name}")
