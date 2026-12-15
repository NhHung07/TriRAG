"""Interface truy hồi chung + bộ chứa thành phần dùng chung (LLM, embedding).

Nguyên tắc công bằng: mọi phương pháp chỉ trả về NGỮ CẢNH (danh sách :class:`RetrievedItem`
có id tài liệu nguồn). Việc sinh câu trả lời do ``trirag.generation.Generator`` đảm nhận,
dùng chung LLM + prompt + ngân sách token cho tất cả phương pháp.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from ..data.schema import Document
from ..utils import write_json

log = logging.getLogger(__name__)


@dataclass
class RetrievedItem:
    """Một đơn vị kết quả truy hồi (chunk, tóm tắt, thực thể, quan hệ hoặc đường đi đồ thị).

    Attributes:
        text: Nội dung văn bản sẽ được đóng gói vào ngữ cảnh cho LLM.
        source_doc_ids: Danh sách ``doc_id`` nguồn để tính độ đo truy hồi và trích dẫn.
        score: Điểm xếp hạng của đơn vị truy hồi.
        kind: Phân loại đơn vị (``chunk`` | ``summary`` | ``entity`` | ``relation`` | ``path``).
        title: Tiêu đề hiển thị kèm đoạn văn.
        meta: Siêu dữ liệu bổ sung (VD số trang PDF, tầng cây RAPTOR).
    """

    text: str
    source_doc_ids: list[str]
    score: float = 0.0
    kind: str = "chunk"  # chunk | summary | entity | relation | path
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Kết quả trả về của một lượt truy hồi gồm danh sách mục xếp hạng và độ trễ."""

    items: list[RetrievedItem]
    latency_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def ranked_doc_ids(self) -> list[str]:
        """Danh sách id tài liệu nguồn theo thứ tự xuất hiện (khử trùng)."""
        seen: dict[str, None] = {}
        for it in self.items:
            for d in it.source_doc_ids:
                seen.setdefault(d, None)
        return list(seen)


class Components:
    """Khởi tạo lười (lazy) LLM / embedding để BM25 chạy được mà không cần API key hay torch."""

    def __init__(self, cfg: dict, *, answer_llm=None, index_llm=None, judge_llm=None, embedder=None):
        """Khởi tạo bộ chứa thành phần từ config, cho phép tiêm mock/fake trong test."""
        self.cfg = cfg
        self.cache_dir = Path(cfg["paths"]["cache_dir"])
        if answer_llm is not None:
            self.__dict__["answer_llm"] = answer_llm
        if index_llm is not None:
            self.__dict__["index_llm"] = index_llm
        if judge_llm is not None:
            self.__dict__["judge_llm"] = judge_llm
        if embedder is not None:
            self.__dict__["embedder"] = embedder

    @cached_property
    def answer_llm(self):
        """LLM dùng chung cho bước sinh câu trả lời."""
        from ..llm import make_llm

        return make_llm(self.cfg["llm"], self.cache_dir, "answer")

    @cached_property
    def index_llm(self):
        """LLM dùng trong quá trình lập chỉ mục (tóm tắt / trích xuất đồ thị)."""
        from ..llm import make_llm

        return make_llm(self.cfg["index_llm"], self.cache_dir, "index")

    @cached_property
    def judge_llm(self):
        """LLM chấm cặp câu trả lời (LLM-as-a-judge)."""
        from ..llm import make_llm

        if not self.cfg.get("judge"):
            raise RuntimeError("Chưa cấu hình `judge` trong config.")
        return make_llm(self.cfg["judge"], self.cache_dir, "judge")

    @cached_property
    def embedder(self):
        """Mô hình embedding dùng chung cho mọi phương pháp vector."""
        from ..embeddings import make_embedder

        return make_embedder(self.cfg["embedding"], self.cache_dir)


class Retriever(ABC):
    """Lớp cơ sở. Lớp con cài ``_build``, ``_load``, ``_retrieve``."""

    type_name: str = "base"

    def __init__(self, name: str, params: dict, components: Components):
        """Khởi tạo retriever với tên phương pháp, tham số và bộ thành phần dùng chung."""
        self.name = name
        self.params = params
        self.c = components
        self.index_dir: Path | None = None

    # ---- vòng đời chỉ mục ----
    @staticmethod
    def is_built(index_dir: str | Path) -> bool:
        """Kiểm tra chỉ mục tại ``index_dir`` đã dựng hoàn tất qua file cờ ``DONE``."""
        return (Path(index_dir) / "DONE").exists()

    @property
    def llm_tag(self) -> str:
        """Nhãn gắn cho :class:`UsageTracker` để đo chi phí LLM lúc lập chỉ mục."""
        return f"index:{self.name}"

    def _shared_dir(self, required_file: str | None = None) -> Path | None:
        """Tìm thư mục chỉ mục gốc đã dựng xong nếu cấu hình khai báo ``share_index_from``."""
        share = self.params.get("share_index_from")
        root = getattr(self, "experiment_index_root", None)
        cid = getattr(self, "corpus_id", "all")
        if share and root:
            from ..data.io import _safe

            target = Path(root) / share / _safe(cid)
            if Retriever.is_built(target) and (not required_file or (target / required_file).exists()):
                return target
        return None

    def build_index(self, docs: list[Document], index_dir: str | Path) -> dict:
        """Dựng chỉ mục cho ``docs``, đo chi phí thời gian/LLM/dung lượng và đánh dấu ``DONE``."""
        index_dir = Path(index_dir)
        index_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir = index_dir
        from ..llm import TRACKER

        # Chụp trạng thái tracker trước và sau `_build` để chỉ tính chi phí phát sinh cho lượt index này
        before = TRACKER.snapshot(self.llm_tag)
        t0 = time.perf_counter()
        extra = self._build(docs, index_dir) or {}
        seconds = time.perf_counter() - t0
        after = TRACKER.snapshot(self.llm_tag)
        llm = {k: after[k] - before.get(k, 0) for k in after}
        stats = {
            "method": self.name,
            "type": self.type_name,
            "n_docs": len(docs),
            "index_seconds": round(seconds, 2),
            "llm": llm,
            "index_size_mb": round(_dir_size(index_dir) / 1e6, 2),
            "params": self.params,
            **extra,
        }
        write_json(index_dir / "index_stats.json", stats)
        # Chỉ ghi file DONE sau khi lưu xong mọi artifact để tránh coi index dở dang là hoàn chỉnh
        (index_dir / "DONE").write_text("ok")
        return stats

    def load(self, index_dir: str | Path) -> None:
        """Nạp chỉ mục đã dựng sẵn từ ``index_dir``."""
        self.index_dir = Path(index_dir)
        self._load(self.index_dir)

    def retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Truy hồi top-k mục liên quan nhất và đo độ trễ thực tế (giây)."""
        t0 = time.perf_counter()
        res = self._retrieve(query, top_k)
        res.latency_s = time.perf_counter() - t0
        return res

    # ---- cài đặt trong lớp con ----
    @abstractmethod
    def _build(self, docs: list[Document], index_dir: Path) -> dict | None:
        """Xây dựng và lưu chỉ mục xuống ``index_dir``."""

    @abstractmethod
    def _load(self, index_dir: Path) -> None:
        """Nạp dữ liệu chỉ mục từ ``index_dir`` vào bộ nhớ."""

    @abstractmethod
    def _retrieve(self, query: str, top_k: int) -> RetrievalResult:
        """Thực thi truy hồi theo thuật toán riêng của từng phương pháp."""


def _dir_size(path: Path) -> int:
    """Tính tổng dung lượng (byte) của toàn bộ tệp trong thư mục chỉ mục."""
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
