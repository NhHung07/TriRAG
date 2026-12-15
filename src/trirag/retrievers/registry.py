"""Đăng ký phương pháp truy hồi: tên trong config → lớp cài đặt.

Trong config, mỗi mục ``methods.<tên>`` có thể khai báo ``type`` để tạo nhiều biến thể
của cùng phương pháp (VD ``lightrag_local: {type: lightrag, mode: local}``).
"""

from __future__ import annotations

from .base import Components, Retriever


def _registry() -> dict[str, type[Retriever]]:
    """Xây dựng bảng ánh xạ tên loại retriever sang lớp cài đặt (lazy-import các adapter nặng)."""
    from .bm25 import BM25Retriever
    from .dense import DenseRetriever
    from .hybrid import HybridRetriever
    from .ircot import IRCoTRetriever

    reg: dict[str, type[Retriever]] = {
        "bm25": BM25Retriever,
        "dense": DenseRetriever,
        "hybrid": HybridRetriever,
        "ircot": IRCoTRetriever,
    }
    # Adapter nặng: import khi cần
    try:
        from .raptor_adapter import RaptorRetriever

        reg["raptor"] = RaptorRetriever
    except ImportError:
        pass
    try:
        from .lightrag_adapter import LightRAGRetriever

        reg["lightrag"] = LightRAGRetriever
    except ImportError:
        pass
    from .sgrag_lite import SGRAGLiteRetriever, SGRAGRetriever

    reg["sgrag_lite"] = SGRAGLiteRetriever
    reg["sgrag"] = SGRAGRetriever
    return reg


def make_retriever(name: str, params: dict | None, components: Components) -> Retriever:
    """Khởi tạo thực thể :class:`Retriever` từ tên cấu hình và tham số phương pháp.

    Args:
        name: Tên phương pháp trong mục ``methods`` của file YAML.
        params: Tham số cấu hình; nếu chứa ``type`` sẽ dùng ``type`` để tra lớp cài đặt.
        components: Bộ chứa ``embedder`` và các LLM dùng chung.

    Returns:
        Thực thể lớp con của :class:`Retriever`.
    """
    params = dict(params or {})
    # Tách trường `type` khỏi `params` để truyền phần tham số thuần xuống retriever
    type_name = params.pop("type", name)
    reg = _registry()
    if type_name not in reg:
        raise ValueError(f"Phương pháp '{type_name}' không có hoặc thiếu thư viện. Có: {sorted(reg)}")
    return reg[type_name](name, params, components)
