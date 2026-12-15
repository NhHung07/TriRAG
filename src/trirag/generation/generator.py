"""Bộ sinh câu trả lời dùng chung: đóng gói ngữ cảnh theo ngân sách token rồi gọi LLM."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..retrievers.base import RetrievedItem
from ..utils import count_tokens, truncate_tokens
from .prompts import PROMPTS

KIND_LABEL = {"chunk": "", "summary": "summary", "entity": "entity", "relation": "relation", "path": "graph path"}


@dataclass
class PackedContext:
    """Ngữ cảnh đã đóng gói theo ngân sách token để đưa vào LLM sinh câu trả lời.

    Attributes:
        text: Chuỗi ngữ cảnh hoàn chỉnh đã đánh số ``[1]``, ``[2]``...
        items: Danh sách :class:`RetrievedItem` thực sự nằm trong ngữ cảnh.
        n_tokens: Tổng số token ước tính của ``text``.
        doc_ids: Danh sách ``source_doc_id`` duy nhất có trong ngữ cảnh.
    """

    text: str
    items: list[RetrievedItem]  # các item thực sự nằm trong ngữ cảnh (theo thứ tự)
    n_tokens: int
    doc_ids: list[str] = field(default_factory=list)


def format_item(i: int, it: RetrievedItem) -> str:
    """Định dạng một mục truy hồi kèm chỉ số trích dẫn ``[i]``, tiêu đề và loại dữ liệu."""
    label = KIND_LABEL.get(it.kind, it.kind)
    head = f"[{i}]"
    if it.title:
        head += f" {it.title}"
    if label:
        head += f" ({label})"
    return f"{head}\n{it.text.strip()}"


def pack_context(items: list[RetrievedItem], budget_tokens: int) -> PackedContext:
    """Thêm item theo thứ tự đến khi hết ngân sách; item cuối bị cắt bớt nếu còn >= 50 token.

    Args:
        items: Danh sách kết quả truy hồi đã xếp hạng.
        budget_tokens: Ngân sách token tối đa cho phần ngữ cảnh.

    Returns:
        :class:`PackedContext` kèm danh sách ``doc_ids`` khử trùng để tính ``evidence_recall``.
    """
    parts: list[str] = []
    used: list[RetrievedItem] = []
    total = 0
    for it in items:
        block = format_item(len(used) + 1, it)
        # Cộng thêm 2 token dự phòng cho dấu xuống dòng ngăn cách giữa các mục
        n = count_tokens(block) + 2
        if total + n > budget_tokens:
            remaining = budget_tokens - total
            # Chỉ cắt ngắn và chèn mục cuối nếu phần ngân sách còn lại đủ dài (>= 50 token) để giữ ngữ nghĩa
            if remaining >= 50:
                parts.append(truncate_tokens(block, remaining - 2))
                used.append(it)
                total = budget_tokens
            break
        parts.append(block)
        used.append(it)
        total += n
    # Khử trùng doc_ids nhưng giữ nguyên thứ tự xuất hiện để phục vụ đối chiếu trích dẫn
    doc_ids = list(dict.fromkeys(d for it in used for d in it.source_doc_ids))
    return PackedContext("\n\n".join(parts), used, total, doc_ids)


@dataclass
class Answer:
    """Câu trả lời đầu ra kèm thông số độ trễ và lượng token tiêu thụ."""

    text: str
    latency_s: float
    cached: bool
    input_tokens: int
    output_tokens: int


class Generator:
    """Bộ sinh câu trả lời dùng chung cho tất cả phương pháp truy hồi."""

    def __init__(self, llm, prompt: str = "qa_short", max_tokens: int = 64, temperature: float = 0.0):
        """Khởi tạo generator với mẫu prompt, ``max_tokens`` và ``temperature`` cố định."""
        if prompt not in PROMPTS:
            raise ValueError(f"Prompt không tồn tại: {prompt}. Có: {list(PROMPTS)}")
        self.llm = llm
        self.system, self.user = PROMPTS[prompt]
        self.max_tokens = max_tokens
        self.temperature = temperature

    def answer(self, question: str, context: PackedContext) -> Answer:
        """Sinh câu trả lời cho ``question`` chỉ dựa trên ``context`` đã đóng gói."""
        prompt = self.user.format(context=context.text or "(empty)", question=question)
        t0 = time.perf_counter()
        resp, cached = self.llm.generate_full(
            prompt, system=self.system, temperature=self.temperature, max_tokens=self.max_tokens, tag="answer"
        )
        return Answer(resp.text.strip(), time.perf_counter() - t0, cached, resp.input_tokens, resp.output_tokens)
