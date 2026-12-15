"""Đọc cấu hình thí nghiệm (YAML) và hợp nhất với giá trị mặc định."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .utils import PROJECT_ROOT

# Giá trị cấu hình mặc định cho mọi thí nghiệm; các file YAML sẽ ghi đè đệ quy lên cấu trúc này
DEFAULTS: dict[str, Any] = {
    "experiment": "default",
    "seed": 42,
    # Đường dẫn dữ liệu, chỉ mục, kết quả và cache cục bộ
    "paths": {
        "data_dir": "data",
        "index_dir": "indexes",
        "results_dir": "results",
        "cache_dir": ".cache",
    },
    # LLM sinh câu trả lời (dùng CHUNG cho mọi phương pháp)
    "llm": {"provider": "gemini", "model": "gemini-3.1-flash-lite", "rpm": 10, "thinking_level": "minimal"},
    # LLM dùng khi lập chỉ mục (RAPTOR tóm tắt, LightRAG trích thực thể, SG-RAG tách câu hỏi)
    "index_llm": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "rpm": 12, "thinking_budget": 0},
    # LLM chấm điểm — nên khác model sinh
    "judge": None,
    # Cấu hình mô hình embedding local
    "embedding": {
        "model": "BAAI/bge-m3",
        "device": "auto",
        "batch_size": 16,
        "query_prefix": "",
        "doc_prefix": "",
        "max_seq_length": 512,
    },
    # Tham số truy hồi & đóng gói ngữ cảnh dùng chung
    "retrieval": {"top_k": 5, "context_token_budget": 2000},
    # Tham số sinh câu trả lời dùng chung
    "generation": {"prompt": "qa_short", "max_tokens": 64, "temperature": 0.0},
    "methods": {},
}


def _deep_merge(base: dict, override: dict) -> dict:
    """Hợp nhất đệ quy hai dictionary mà không làm biến đổi dữ liệu gốc.

    Args:
        base: Dictionary nền chứa các giá trị mặc định.
        override: Dictionary ghi đè các khoá tương ứng ở mọi cấp lồng nhau.

    Returns:
        Bản sao dictionary mới sau khi hợp nhất.
    """
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict[str, Any]:
    """Đọc file cấu hình YAML, hợp nhất với ``DEFAULTS`` và chuẩn hoá các đường dẫn.

    Args:
        path: Đường dẫn tới file YAML cấu hình thí nghiệm.
        overrides: Dictionary tuỳ chọn để ghi đè bổ sung sau khi đọc YAML.

    Returns:
        Dictionary cấu hình hoàn chỉnh với mọi đường dẫn trong ``paths`` đã chuyển
        về đường dẫn tuyệt đối theo ``PROJECT_ROOT``.
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = _deep_merge(DEFAULTS, raw)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    # Quy đổi mọi đường dẫn tương đối trong `paths` theo thư mục gốc dự án để chạy ổn định từ mọi cwd
    for key, val in cfg["paths"].items():
        p = Path(val)
        cfg["paths"][key] = str(p if p.is_absolute() else PROJECT_ROOT / p)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_cli_config(config_path: str = "", exp: str = "") -> dict[str, Any]:
    """Nạp cấu hình từ đường dẫn YAML ``--config`` hoặc dựng cấu hình mặc định theo tên ``--exp``."""
    if config_path:
        return load_config(config_path)
    if exp:
        cfg = _deep_merge(DEFAULTS, {"experiment": exp})
        cfg["paths"] = {k: str(PROJECT_ROOT / v) for k, v in DEFAULTS["paths"].items()}
        return cfg
    raise ValueError("Cần truyền --config hoặc --exp")
