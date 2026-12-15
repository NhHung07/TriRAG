"""Baseline Dense RAG: embedding local + tìm kiếm cosine (brute-force numpy).

Với kho vài nghìn – vài chục nghìn chunk, brute-force nhanh hơn và đơn giản hơn FAISS.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..data.schema import Document
from ..utils import append_jsonl, read_jsonl
from .base import RetrievalResult, Retriever
from .bm25 import _item


class DenseRetriever(Retriever):
    """Bộ truy hồi ngữ nghĩa dùng embedding chuẩn hoá L2 và tích vô hướng (cosine similarity)."""

    type_name = "dense"

    def _build(self, docs: list[Document], index_dir: Path):
        """Mã hoá toàn bộ tài liệu thành ma trận ``embeddings.npy`` và lưu ``docs.jsonl``."""
        self.docs = docs
        self.emb = self.c.embedder.encode([d.full_text for d in docs])
        np.save(index_dir / "embeddings.npy", self.emb)
        (index_dir / "docs.jsonl").unlink(missing_ok=True)
        append_jsonl(index_dir / "docs.jsonl", (d.to_dict() for d in docs))
        return {"embedding_model": self.c.embedder.name, "dim": int(self.emb.shape[1])}

    def _load(self, index_dir: Path):
        """Nạp danh sách tài liệu và ma trận vector embedding từ đĩa."""
        self.docs = [Document.from_dict(d) for d in read_jsonl(index_dir / "docs.jsonl")]
        self.emb = np.load(index_dir / "embeddings.npy")

    def scores(self, query: str) -> np.ndarray:
        """Tính độ tương đồng cosine giữa ``query`` và toàn bộ tài liệu qua tích vô hướng."""
        q = self.c.embedder.encode([query], is_query=True)[0]
        # Vì vector câu hỏi và tài liệu đều đã chuẩn hoá L2 nên `emb @ q` chính là cosine similarity
        return self.emb @ q

    def _retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Trả về top-k tài liệu gần nhất theo điểm cosine."""
        s = self.scores(query)
        order = np.argsort(-s)[:top_k]
        return RetrievalResult([_item(self.docs[i], float(s[i])) for i in order])
