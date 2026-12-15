"""Kiểu dữ liệu chung cho mọi bộ dữ liệu."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    """Một đơn vị truy hồi (đoạn văn / chunk) có id nguồn để truy vết trích dẫn.

    Attributes:
        doc_id: Định danh duy nhất của đoạn văn / chunk.
        title: Tiêu đề tài liệu hoặc đề mục chứa đoạn văn.
        text: Nội dung văn bản thuần của đoạn.
        meta: Siêu dữ liệu bổ sung (VD ``source_doc_id``, ``pages``, ``triples``).
    """

    doc_id: str
    title: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Ghép tiêu đề và nội dung để phục vụ lập chỉ mục / xếp hạng."""
        return f"{self.title}\n{self.text}" if self.title else self.text

    def to_dict(self) -> dict:
        """Chuyển tài liệu thành dictionary để lưu JSONL."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        """Khôi phục :class:`Document` từ dictionary JSON."""
        return cls(d["doc_id"], d.get("title", ""), d["text"], d.get("meta", {}))


@dataclass
class QAExample:
    """Một mẫu câu hỏi hỏi-đáp kèm đáp án chuẩn và tài liệu bằng chứng vàng.

    Attributes:
        qid: Định danh câu hỏi.
        question: Nội dung câu hỏi.
        answers: Danh sách đáp án chuẩn (có thể rỗng nếu chấm bằng LLM judge).
        gold_doc_ids: Danh sách ``doc_id`` nguồn chứa bằng chứng trả lời.
        corpus_id: Kho tài liệu đích mà câu hỏi thuộc về (mặc định ``"all"``).
        meta: Siêu dữ liệu bổ sung (VD ``type`` = ``bridge``/``comparison``).
    """

    qid: str
    question: str
    answers: list[str]  # có thể rỗng (VD câu hỏi UltraDomain chấm bằng judge)
    gold_doc_ids: list[str] = field(default_factory=list)
    corpus_id: str = "all"  # câu hỏi được trả lời trên kho tài liệu nào
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Chuyển mẫu QA thành dictionary để tuần tự hoá JSONL."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "QAExample":
        """Khôi phục :class:`QAExample` từ dictionary JSON."""
        return cls(
            d["qid"],
            d["question"],
            list(d.get("answers", [])),
            list(d.get("gold_doc_ids", [])),
            d.get("corpus_id", "all"),
            d.get("meta", {}),
        )


@dataclass
class Dataset:
    """Bộ dữ liệu hoàn chỉnh gồm danh sách câu hỏi và các kho tài liệu đi kèm.

    Attributes:
        name: Tên benchmark (``hotpotqa``, ``qasper``, ``ultradomain``, ``erqa``, ``vi_docs``).
        examples: Danh sách câu hỏi đánh giá.
        corpora: Ánh xạ ``corpus_id -> list[Document]``.
    """

    name: str
    examples: list[QAExample]
    corpora: dict[str, list[Document]]  # corpus_id -> tài liệu

    def stats(self) -> dict:
        """Trả về thống kê nhanh số câu hỏi, số kho và tổng số tài liệu."""
        return {
            "name": self.name,
            "n_examples": len(self.examples),
            "n_corpora": len(self.corpora),
            "n_docs": sum(len(v) for v in self.corpora.values()),
        }
