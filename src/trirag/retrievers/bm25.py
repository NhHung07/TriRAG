"""Baseline BM25 (Okapi) trên đơn vị tài liệu."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np

from ..data.schema import Document
from .base import RetrievalResult, RetrievedItem, Retriever

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tách từ Unicode theo ``\\w+`` và chuyển về chữ thường cho BM25."""
    return _TOKEN.findall(text.lower())


class BM25Retriever(Retriever):
    """Bộ truy hồi từ khoá truyền thống dùng thuật toán BM25Okapi."""

    type_name = "bm25"

    def _build(self, docs: list[Document], index_dir: Path):
        """Xây dựng chỉ mục BM25Okapi từ ``full_text`` và lưu ra ``bm25.pkl``."""
        from rank_bm25 import BM25Okapi

        self.docs = docs
        self.bm25 = BM25Okapi(
            [tokenize(d.full_text) for d in docs], k1=self.params.get("k1", 1.5), b=self.params.get("b", 0.75)
        )
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump({"docs": [d.to_dict() for d in docs], "bm25": self.bm25}, f)

    def _load(self, index_dir: Path):
        """Nạp danh sách tài liệu và chỉ mục BM25 đã lưu từ ``bm25.pkl``."""
        with (index_dir / "bm25.pkl").open("rb") as f:
            obj = pickle.load(f)
        self.docs = [Document.from_dict(d) for d in obj["docs"]]
        self.bm25 = obj["bm25"]

    def scores(self, query: str) -> np.ndarray:
        """Tính mảng điểm BM25 cho toàn bộ tài liệu ứng với ``query``."""
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def _retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Trả về top-k tài liệu có điểm BM25 cao nhất."""
        s = self.scores(query)
        order = np.argsort(-s)[:top_k]
        return RetrievalResult([_item(self.docs[i], float(s[i])) for i in order])


def _item(doc: Document, score: float) -> RetrievedItem:
    """Chuyển đổi :class:`Document` sang :class:`RetrievedItem`, giữ ``source_doc_id`` gốc."""
    src = doc.meta.get("source_doc_id", doc.doc_id)
    return RetrievedItem(text=doc.text, source_doc_ids=[src], score=score, kind="chunk", title=doc.title, meta=doc.meta)
