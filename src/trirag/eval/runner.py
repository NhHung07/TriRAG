"""Bộ chạy thí nghiệm thống nhất: index → retrieve → pack context → generate → đo.

Kết quả mỗi phương pháp ghi vào ``results/<experiment>/<method>.jsonl`` (mỗi dòng một câu hỏi),
hỗ trợ chạy tiếp (resume) khi bị ngắt giữa chừng (VD hết quota) và tái sử dụng ngữ cảnh
đã truy hồi từ bước ``--retrieval-only`` mà không cần nạp lại retriever/GPU.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from ..data.io import _safe, load_processed, processed_dir
from ..data.schema import Dataset, Document
from ..generation import Generator, PackedContext, pack_context
from ..retrievers import Components, Retriever, make_retriever
from ..utils import PROJECT_ROOT, append_jsonl, read_jsonl, write_json
from .metrics import answer_metrics, retrieval_metrics
from .summary import dedup_records

log = logging.getLogger(__name__)


def run_meta(cfg: dict) -> dict:
    """Thu thập siêu dữ liệu môi trường chạy (git commit, Python, phần cứng GPU/CPU, config)."""
    def _git():
        """Lấy mã commit Git ngắn hiện tại (trả về ``None`` nếu ngoài repo Git)."""
        try:
            return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        except Exception:
            return None

    meta = {"git": _git(), "python": platform.python_version(), "platform": platform.platform(), "cpu_count": None}
    try:
        import os

        meta["cpu_count"] = os.cpu_count()
        import torch

        meta["torch"] = torch.__version__
        meta["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    meta["config"] = {k: v for k, v in cfg.items() if k not in ("paths",)}
    return meta


def _write_jsonl_in_place(path: Path, records) -> None:
    """Ghi đè trực tiếp tránh ``rename/replace`` gây file trùng ``(1)`` trên Google Drive FUSE."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_text(text, encoding="utf-8")


class ExperimentRunner:
    """Điều phối toàn bộ vòng đời thực nghiệm: nạp dữ liệu, lập chỉ mục, truy hồi và sinh câu trả lời."""

    def __init__(self, cfg: dict, components: Components | None = None, dataset: Dataset | None = None):
        """Khởi tạo runner từ cấu hình YAML, tự động nạp bộ dữ liệu đã tiền xử lý nếu chưa truyền."""
        self.cfg = cfg
        self.c = components or Components(cfg)
        self.dataset = dataset or load_processed(processed_dir(cfg))
        self.results_dir = Path(cfg["paths"]["results_dir"]) / cfg["experiment"]
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ---------- chỉ mục ----------
    def index_dir(self, method: str, corpus_id: str) -> Path:
        """Trả về đường dẫn lưu chỉ mục của ``method`` trên kho ``corpus_id``."""
        return Path(self.cfg["paths"]["index_dir"]) / self.cfg["experiment"] / method / _safe(corpus_id)

    def method_params(self, method: str) -> dict:
        """Lấy từ điển tham số của ``method`` từ ``cfg['methods']``."""
        methods = self.cfg.get("methods", {})
        if method not in methods:
            raise KeyError(f"Phương pháp '{method}' không có trong config. Có: {list(methods)}")
        return methods[method] or {}

    def get_retriever(self, method: str, corpus_id: str, docs: list[Document], rebuild: bool = False) -> Retriever:
        """Khởi tạo và nạp retriever (tự động dựng chỉ mục nếu chưa có ``DONE`` hoặc ``rebuild=True``)."""
        r = make_retriever(method, self.method_params(method), self.c)
        idx = self.index_dir(method, corpus_id)
        r.experiment_index_root = Path(self.cfg["paths"]["index_dir"]) / self.cfg["experiment"]  # cho sgrag_lite / share_index_from
        r.corpus_id = corpus_id
        if rebuild or not Retriever.is_built(idx):
            log.info("[%s] lập chỉ mục corpus=%s (%d tài liệu)", method, corpus_id, len(docs))
            stats = r.build_index(docs, idx)
            log.info("[%s] xong: %s", method, {k: stats[k] for k in ("index_seconds", "llm")})
        else:
            r.load(idx)
        return r

    def build(self, method: str, rebuild: bool = False) -> None:
        """Dựng chỉ mục cho toàn bộ kho tài liệu trong dataset theo phương pháp ``method``."""
        for cid, docs in self.dataset.corpora.items():
            self.get_retriever(method, cid, docs, rebuild=rebuild)

    # ---------- chạy đánh giá ----------
    def run(self, method: str, limit: int | None = None, retrieval_only: bool = False) -> Path:
        """Chạy đánh giá ``method`` trên tập câu hỏi, hỗ trợ resume và tái sử dụng ngữ cảnh.

        Args:
            method: Tên phương pháp trong cấu hình.
            limit: Giới hạn số câu hỏi đầu cần chạy (``None`` để chạy hết).
            retrieval_only: Chỉ chạy truy hồi + đóng gói ngữ cảnh, bỏ qua bước gọi LLM sinh đáp án.

        Returns:
            Đường dẫn tới file JSONL kết quả ``results/<experiment>/<method>.jsonl``.
        """
        out_path = self.results_dir / f"{method}.jsonl"
        # Giai đoạn 1: Nạp & khử trùng kết quả cũ để resume (ưu tiên bản ghi đã có `prediction`)
        existing = list(read_jsonl(out_path))
        merged: dict[str, dict] = {r["qid"]: r for r in dedup_records(existing)}
        if len(existing) != len(merged) and out_path.exists():
            log.info("[%s] dọn %d dòng trùng lặp trong %s", method, len(existing) - len(merged), out_path.name)
            _write_jsonl_in_place(out_path, merged.values())

        had_retrieval_only = not retrieval_only and any("prediction" not in r for r in merged.values())
        done = {qid for qid, r in merged.items() if retrieval_only or "prediction" in r}
        examples = self.dataset.examples[:limit] if limit else self.dataset.examples
        todo = [e for e in examples if e.qid not in done]
        log.info("[%s] %d câu hỏi (%d đã có)", method, len(todo), len(examples) - len(todo))
        write_json(self.results_dir / "run_meta.json", run_meta(self.cfg))
        if not todo:
            return out_path

        rcfg, gcfg = self.cfg["retrieval"], self.cfg["generation"]
        top_k, budget = rcfg["top_k"], rcfg["context_token_budget"]
        retrieve_k = max(top_k, rcfg.get("retrieve_k", 10))
        generator = None
        if not retrieval_only:
            generator = Generator(self.c.answer_llm, gcfg["prompt"], gcfg["max_tokens"], gcfg["temperature"])

        # Giai đoạn 2: Tách câu hỏi đã có ngữ cảnh (`reuse_todo`) vs câu hỏi cần truy hồi mới (`retrieve_todo`)
        reuse_todo = [e for e in todo if not retrieval_only and e.qid in merged and "context" in merged[e.qid]]
        reuse_qids = {e.qid for e in reuse_todo}
        retrieve_todo = [e for e in todo if e.qid not in reuse_qids]

        by_corpus: dict[str, list] = defaultdict(list)
        for e in retrieve_todo:
            by_corpus[e.corpus_id].append(e)

        updated = False
        try:
            # Giai đoạn 3: Sinh câu trả lời từ ngữ cảnh đã truy hồi trước đó mà không cần nạp retriever/GPU
            if reuse_todo and generator is not None:
                log.info("[%s] tái sử dụng ngữ cảnh đã truy hồi cho %d câu hỏi (không nạp retriever)", method, len(reuse_todo))
                for ex in tqdm(reuse_todo, desc=f"{method}:gen"[:40]):
                    prev = merged[ex.qid]
                    ctx = PackedContext(
                        prev["context"],
                        [],
                        int(prev.get("context_tokens") or 0),
                        list(prev.get("context_doc_ids") or []),
                    )
                    ans = generator.answer(ex.question, ctx)
                    rec = {
                        **prev,
                        "prediction": ans.text,
                        "generation_s": round(ans.latency_s, 4),
                        "gen_cached": ans.cached,
                        "gen_input_tokens": ans.input_tokens,
                        "gen_output_tokens": ans.output_tokens,
                        "gen_model": self.c.answer_llm.model,
                    }
                    if ex.answers:
                        rec["answer_metrics"] = answer_metrics(ans.text, ex.answers)
                    append_jsonl(out_path, [rec])
                    merged[ex.qid] = rec
                    updated = True

            # Giai đoạn 4: Truy hồi + đóng gói ngữ cảnh + sinh câu trả lời theo từng `corpus_id`
            for cid, exs in by_corpus.items():
                retriever = self.get_retriever(method, cid, self.dataset.corpora[cid])
                for ex in tqdm(exs, desc=f"{method}:{cid}"[:40]):
                    res = retriever.retrieve(ex.question, retrieve_k)
                    ctx_items = res.items[:top_k] if getattr(retriever, "chunk_ranked", True) else res.items
                    ctx = pack_context(ctx_items, budget)
                    ranked = res.ranked_doc_ids()
                    rec = {
                        "qid": ex.qid,
                        "method": method,
                        "question": ex.question,
                        "answers": ex.answers,
                        "gold_doc_ids": ex.gold_doc_ids,
                        "meta": ex.meta,
                        "ranked_doc_ids": ranked[:20],
                        "context_doc_ids": ctx.doc_ids,
                        "context_tokens": ctx.n_tokens,
                        "item_kinds": dict(Counter(it.kind for it in ctx.items)),
                        "context": ctx.text,
                        "retrieval_s": round(res.latency_s, 4),
                        "retrieval_extra": res.extra,
                    }
                    if ex.gold_doc_ids:
                        rec["retrieval_metrics"] = retrieval_metrics(ranked, ctx.doc_ids, ex.gold_doc_ids)
                    if generator is not None:
                        ans = generator.answer(ex.question, ctx)
                        rec.update(
                            prediction=ans.text,
                            generation_s=round(ans.latency_s, 4),
                            gen_cached=ans.cached,
                            gen_input_tokens=ans.input_tokens,
                            gen_output_tokens=ans.output_tokens,
                            gen_model=self.c.answer_llm.model,
                        )
                        if ex.answers:
                            rec["answer_metrics"] = answer_metrics(ans.text, ex.answers)
                    append_jsonl(out_path, [rec])
                    merged[ex.qid] = rec
                    updated = True
        finally:
            # Khi nâng cấp từ bản ghi `--retrieval-only` sang full-run, ghi đè lại file sạch không còn dòng cũ trùng lặp
            if had_retrieval_only and updated and out_path.exists():
                _write_jsonl_in_place(out_path, merged.values())
        return out_path
