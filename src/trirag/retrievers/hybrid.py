"""CẢI TIẾN CỦA NHÓM: Hybrid BM25 + Dense (Reciprocal Rank Fusion) + reranker cross-encoder.

1. Lấy ``candidates`` ứng viên từ mỗi nhánh BM25 và Dense.
2. Hợp nhất bằng RRF: score(d) = Σ_r w_r / (k + rank_r(d)).
3. (Tuỳ chọn) xếp hạng lại top ứng viên bằng cross-encoder (mặc định ``BAAI/bge-reranker-v2-m3``,
   đa ngữ, hỗ trợ tiếng Việt).
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path

import numpy as np

from ..data.schema import Document
from ..embeddings import resolve_device
from .base import RetrievalResult, Retriever
from .bm25 import BM25Retriever, _item
from .dense import DenseRetriever

log = logging.getLogger(__name__)

_RERANKERS: dict[str, object] = {}
_RR_LOCK = threading.Lock()
_MIN_RERANKER_FREE_VRAM_BYTES = 1_600_000_000


def _clear_cuda_cache() -> None:
    """Giải phóng bộ nhớ đệm VRAM CUDA (nếu GPU khả dụng)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def clear_rerankers() -> None:
    """Chuyển các Cross-Encoder đang giữ khỏi GPU và dọn sạch cache để tránh tràn VRAM."""
    with _RR_LOCK:
        for rr in _RERANKERS.values():
            model_obj = getattr(rr, "model", None)
            if model_obj is not None and hasattr(model_obj, "to"):
                try:
                    model_obj.to("cpu")
                except Exception:
                    pass
        _RERANKERS.clear()
    _clear_cuda_cache()


def _free_cuda_vram_bytes() -> int:
    """Kiểm tra dung lượng VRAM còn trống (byte) trên GPU đang dùng."""
    try:
        import torch

        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            return int(free_bytes)
    except Exception:
        pass
    return 0


def get_reranker(model: str, device: str = "auto"):
    """Nạp và giữ singleton mô hình Cross-Encoder reranker, tự hạ về CPU nếu thiếu VRAM."""
    with _RR_LOCK:
        if model not in _RERANKERS:
            from sentence_transformers import CrossEncoder

            resolved = resolve_device(device)
            if resolved == "cuda":
                if _free_cuda_vram_bytes() < _MIN_RERANKER_FREE_VRAM_BYTES:
                    _clear_cuda_cache()
                if _free_cuda_vram_bytes() < _MIN_RERANKER_FREE_VRAM_BYTES:
                    log.warning("VRAM trống không đủ cho reranker %s -> chuyển sang CPU", model)
                    resolved = "cpu"

            kwargs = {"model_kwargs": {"torch_dtype": "float16"}} if resolved == "cuda" else {}
            log.info("Nạp reranker %s trên %s", model, resolved)
            try:
                _RERANKERS[model] = CrossEncoder(model, device=resolved, max_length=512, **kwargs)
            except RuntimeError as exc:
                if resolved == "cuda" and "out of memory" in str(exc).lower():
                    log.warning("GPU OOM khi nạp reranker %s -> fallback sang CPU", model)
                    _clear_cuda_cache()
                    _RERANKERS[model] = CrossEncoder(model, device="cpu", max_length=512)
                else:
                    raise
        return _RERANKERS[model]


def rrf_fuse(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Hợp nhất nhiều danh sách xếp hạng theo Reciprocal Rank Fusion: ``Σ w_r / (k + rank + 1)``."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class HybridRetriever(Retriever):
    """Bộ truy hồi kết hợp BM25 + Dense qua RRF và tuỳ chọn Cross-Encoder reranker."""

    type_name = "hybrid"

    def __init__(self, name, params, components):
        """Khởi tạo hai bộ truy hồi thành phần ``bm25`` và ``dense``."""
        super().__init__(name, params, components)
        self.bm25 = BM25Retriever(f"{name}/bm25", params.get("bm25", {}), components)
        self.dense = DenseRetriever(f"{name}/dense", {}, components)

    def _build(self, docs: list[Document], index_dir: Path):
        """Dựng đồng thời chỉ mục BM25 và Dense trong hai thư mục con."""
        self.bm25.build_index(docs, index_dir / "bm25")
        self.dense.build_index(docs, index_dir / "dense")
        self.docs = docs
        return {"embedding_model": self.c.embedder.name}

    def _load(self, index_dir: Path):
        """Nạp cả hai chỉ mục BM25 và Dense đã dựng sẵn."""
        self.bm25.load(index_dir / "bm25")
        self.dense.load(index_dir / "dense")
        self.docs = self.dense.docs

    def _retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Truy hồi theo 3 pha: lấy ứng viên từ BM25 & Dense -> hợp nhất RRF -> rerank (nếu bật)."""
        # Pha 1: Lấy top-`candidates` ứng viên từ mỗi nhánh BM25 và Dense
        n = self.params.get("candidates", 30)
        r_bm25 = list(np.argsort(-self.bm25.scores(query))[:n])
        r_dense = list(np.argsort(-self.dense.scores(query))[:n])
        # Pha 2: Hợp nhất thứ hạng bằng Reciprocal Rank Fusion
        fused = rrf_fuse(
            [r_bm25, r_dense], k=self.params.get("rrf_k", 60), weights=self.params.get("weights", [1.0, 1.0])
        )
        # Pha 3 (tuỳ chọn): Chấm điểm lại nhóm ứng viên đầu bằng Cross-Encoder
        if self.params.get("rerank", False):
            pool = [i for i, _ in fused[: self.params.get("rerank_pool", 20)]]
            if not pool:
                return RetrievalResult([])
            model_name = self.params.get("reranker_model", "BAAI/bge-reranker-v2-m3")
            device_cfg = self.params.get("device", "auto")
            pairs = [(query, self.docs[i].full_text) for i in pool]
            reranker = get_reranker(model_name, device_cfg)
            try:
                ce = np.asarray(reranker.predict(pairs, batch_size=8, show_progress_bar=False)).reshape(-1)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                log.warning("GPU OOM khi chạy reranker %s -> dọn VRAM và chạy lại trên CPU", model_name)
                clear_rerankers()
                reranker = get_reranker(model_name, "cpu")
                _RERANKERS[model_name] = reranker
                ce = np.asarray(reranker.predict(pairs, batch_size=8, show_progress_bar=False)).reshape(-1)
            ranked = sorted(zip(pool, ce), key=lambda x: -x[1])
        else:
            ranked = fused
        return RetrievalResult([_item(self.docs[i], float(s)) for i, s in ranked[:top_k]])
