"""Embedding chạy local (không tốn quota API), dùng CHUNG cho mọi phương pháp.

* :class:`SentenceTransformerEmbedder` — model HuggingFace (mặc định ``BAAI/bge-m3``, đa ngữ,
  hỗ trợ tiếng Việt), có cache vector trên đĩa (SQLite) để không phải mã hoá lại.
* :class:`HashEmbedder` — embedding băm túi-từ, chỉ dùng cho test.
"""

from __future__ import annotations

import gc
import logging
import re
import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .utils import sha256

log = logging.getLogger(__name__)
_CPU_FALLBACK_ENABLED = True


class Embedder(ABC):
    """Giao diện trừu tượng cho mọi mô hình sinh vector biểu diễn văn bản."""

    name: str
    dim: int

    @abstractmethod
    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Trả về ma trận float32 (n, dim), đã chuẩn hoá L2."""


def resolve_device(device: str = "auto") -> str:
    """Chọn thiết bị thực thi: tự động ưu tiên ``cuda`` nếu khả dụng khi ``device == 'auto'``."""
    if device == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _normalize(x: np.ndarray) -> np.ndarray:
    """Chuẩn hoá L2 theo từng hàng của ma trận vector, giữ an toàn khi chuẩn bằng 0."""
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return x / norms


class _VectorCache:
    """Cache vector embedding bền vững trên SQLite (chế độ WAL, an toàn đa luồng)."""

    def __init__(self, path: Path):
        """Mở kết nối SQLite và khởi tạo bảng ``vec`` nếu chưa có."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS vec (key TEXT PRIMARY KEY, v BLOB)")
        self._conn.commit()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        """Truy xuất hàng loạt vector đã cache theo danh sách khoá SHA-256."""
        out: dict[str, np.ndarray] = {}
        with self._lock:
            # Chia nhỏ tối đa 500 tham số/truy vấn để không chạm giới hạn biến bind của SQLite
            for i in range(0, len(keys), 500):
                part = keys[i : i + 500]
                q = f"SELECT key, v FROM vec WHERE key IN ({','.join('?' * len(part))})"
                for k, v in self._conn.execute(q, part):
                    out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        """Lưu hàng loạt vector dạng ``float32`` vào bảng SQLite."""
        with self._lock:
            self._conn.executemany(
                "INSERT OR REPLACE INTO vec VALUES (?, ?)",
                [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
            )
            self._conn.commit()


class SentenceTransformerEmbedder(Embedder):
    """Embedder dùng ``sentence-transformers`` chạy local kèm cache vector SQLite."""

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        device: str = "auto",
        batch_size: int = 16,
        query_prefix: str = "",
        doc_prefix: str = "",
        max_seq_length: int | None = 512,
        cache_dir: str | Path | None = None,
    ):
        """Khởi tạo cấu hình embedder (chưa nạp trọng số model cho tới lần dùng đầu tiên).

        Args:
            model: Tên hoặc đường dẫn model HuggingFace.
            device: Thiết bị chạy (``auto``, ``cuda``, ``cpu``).
            batch_size: Kích thước lô ban đầu khi mã hoá.
            query_prefix: Tiền tố ghép trước câu truy vấn (nếu model yêu cầu).
            doc_prefix: Tiền tố ghép trước đoạn văn bản.
            max_seq_length: Độ dài token tối đa cắt vào model.
            cache_dir: Thư mục lưu file cache SQLite (``None`` để tắt cache).
        """
        self.name = model
        self.device = device
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.max_seq_length = max_seq_length
        self._model = None
        self._lock = threading.Lock()
        self._dim: int | None = None
        self._cache = (
            _VectorCache(Path(cache_dir) / f"emb_{re.sub(r'[^A-Za-z0-9]+', '_', model)}.sqlite")
            if cache_dir
            else None
        )

    def _load(self):
        """Nạp lười model ``SentenceTransformer`` lên thiết bị đích và xác định số chiều."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = resolve_device(self.device)
            log.info("Nạp embedding model %s trên %s", self.name, device)
            kwargs = {}
            if device == "cuda":
                # Dùng float16 trên GPU để giảm gần một nửa VRAM và tăng tốc suy luận
                kwargs["model_kwargs"] = {"torch_dtype": "float16"}
            self._model = SentenceTransformer(self.name, device=device, **kwargs)
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length
            self._dim = self._model.get_sentence_embedding_dimension()
        return self._model

    @property
    def dim(self) -> int:  # type: ignore[override]
        """Số chiều vector đầu ra của model."""
        if self._dim is None:
            self._load()
        return self._dim  # type: ignore[return-value]

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Mã hoá danh sách văn bản thành ma trận vector chuẩn hoá L2, ưu tiên đọc từ cache.

        Args:
            texts: Danh sách chuỗi cần biểu diễn.
            is_query: ``True`` nếu đầu vào là câu truy vấn để ghép ``query_prefix``.

        Returns:
            Ma trận numpy ``float32`` kích thước ``(len(texts), dim)``.
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = self.query_prefix if is_query else self.doc_prefix
        inputs = [prefix + t for t in texts]
        keys = [sha256(f"{self.name}\x1f{s}") for s in inputs]
        cached = self._cache.get_many(keys) if self._cache else {}
        missing = [i for i, k in enumerate(keys) if k not in cached]
        if missing:
            with self._lock:  # tuần tự hoá lời gọi encode vì model trên GPU không thread-safe
                model = self._load()
                bs = self.batch_size
                pending = [inputs[i] for i in missing]
                while True:
                    try:
                        vecs = model.encode(
                            pending,
                            batch_size=bs,
                            normalize_embeddings=True,
                            show_progress_bar=len(missing) > 256,
                            convert_to_numpy=True,
                        )
                        break
                    except RuntimeError as e:
                        # Nếu tràn VRAM trên GPU: giảm batch_size, nếu tới 1 vẫn OOM thì chuyển model sang CPU
                        if "out of memory" in str(e).lower():
                            gc.collect()
                            try:
                                import torch

                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            except Exception:
                                pass
                            if bs > 1:
                                bs = max(1, bs // 2)
                                log.warning("GPU OOM khi encode -> giảm batch_size xuống %d", bs)
                                continue
                            if getattr(model, "device", None) and getattr(model.device, "type", "") == "cuda":
                                log.warning("GPU OOM ở batch_size=1 khi encode %s -> chuyển sang CPU", self.name)
                                model = model.to("cpu").float()
                                self._model = model
                                self.device = "cpu"
                                continue
                        raise
            new = {keys[i]: v for i, v in zip(missing, vecs)}
            if self._cache:
                self._cache.put_many(new)
            cached.update(new)
        return _normalize(np.stack([cached[k] for k in keys]))


class HashEmbedder(Embedder):
    """Embedding băm túi-từ (deterministic, không cần model) — CHỈ dùng cho test."""

    def __init__(self, dim: int = 256):
        """Khởi tạo embedder băm với số chiều cố định."""
        self.name = f"hash-{dim}"
        self.dim = dim

    def encode(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        """Ánh xạ từng token vào chỉ số vector bằng SHA-256 và chuẩn hoá L2."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                out[i, int(sha256(tok)[:8], 16) % self.dim] += 1.0
        return _normalize(out)


def make_embedder(spec: dict, cache_dir: str | Path | None = None) -> Embedder:
    """Khởi tạo :class:`Embedder` phù hợp từ mục ``embedding`` trong cấu hình."""
    if spec.get("model", "").startswith("hash"):
        return HashEmbedder(int(spec.get("dim", 256)))
    return SentenceTransformerEmbedder(
        model=spec.get("model", "BAAI/bge-m3"),
        device=spec.get("device", "auto"),
        batch_size=spec.get("batch_size", 16),
        query_prefix=spec.get("query_prefix", ""),
        doc_prefix=spec.get("doc_prefix", ""),
        max_seq_length=spec.get("max_seq_length", 512),
        cache_dir=cache_dir,
    )
