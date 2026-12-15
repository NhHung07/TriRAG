"""Tiện ích dùng chung: đếm token, hash, đọc/ghi JSONL, nạp biến môi trường."""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_SYNC_PATTERN = re.compile(r"^(?:GEMINI_API_KEY.*|GOOGLE_API_KEY.*|GOOGLE_GENAI_.*|JUDGE_.*)$")


def load_env(override: bool = False) -> None:
    """Nạp .env ở gốc dự án (nếu có) và đặt thư mục cache mặc định.

    Args:
        override: Nếu ``True``, ghi đè biến môi trường hiện có bằng giá trị trong ``.env``.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env", override=override)
    except ImportError:  # pragma: no cover
        pass
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "tiktoken"))
    os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
    for key in ("TIKTOKEN_CACHE_DIR", "HF_HOME"):
        path = Path(os.environ[key])
        if not path.is_absolute():
            os.environ[key] = str(PROJECT_ROOT / path)


def sync_dotenv_keys() -> None:
    """Đồng bộ nóng các biến khoá API từ file ``.env`` vào ``os.environ`` cho tiến trình chạy dài (Streamlit)."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import dotenv_values
    except ImportError:  # pragma: no cover
        return

    parsed = dotenv_values(env_path)
    keep: dict[str, str] = {}
    for k, v in parsed.items():
        if _ENV_SYNC_PATTERN.match(k) and v is not None and v.strip():
            keep[k] = v.strip()

    # Xoá các biến API cũ đã bị xoá/để trống trong .env và ghi đè giá trị mới nhất từ .env
    for k in list(os.environ):
        if _ENV_SYNC_PATTERN.match(k) and k not in keep:
            os.environ.pop(k, None)
    os.environ.update(keep)


def sha256(text: str) -> str:
    """Tính chuỗi băm SHA-256 dạng thập lục phân cho văn bản UTF-8."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _encoder():
    """Khởi tạo và cache bộ mã hoá ``cl100k_base`` của ``tiktoken`` (trả về ``None`` nếu offline)."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # không có mạng / chưa cache BPE → dùng ước lượng theo độ dài ký tự
        return None


def count_tokens(text: str) -> int:
    """Đếm số token của chuỗi văn bản, fallback sang ước lượng ``len(text) // 4`` khi thiếu tokenizer."""
    enc = _encoder()
    if enc is None:
        return max(1, len(text) // 4)
    return len(enc.encode(text, disallowed_special=()))


def truncate_tokens(text: str, max_tokens: int) -> str:
    """Cắt ngắn văn bản sao cho không vượt quá ``max_tokens`` token.

    Args:
        text: Văn bản đầu vào.
        max_tokens: Số token tối đa được giữ lại.

    Returns:
        Văn bản đã cắt ngắn (hoặc chuỗi rỗng nếu ``max_tokens <= 0``).
    """
    if max_tokens <= 0:
        return ""
    enc = _encoder()
    if enc is None:
        return text[: max_tokens * 4]
    ids = enc.encode(text, disallowed_special=())
    if len(ids) <= max_tokens:
        return text
    return enc.decode(ids[:max_tokens])


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Đọc tuần tự từng bản ghi JSON từ file ``.jsonl`` (bỏ qua nếu file chưa tồn tại)."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    """Ghi nối tiếp các bản ghi dạng JSONL vào cuối file, tự tạo thư mục cha nếu cần."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: str | Path, obj: Any) -> None:
    """Tuần tự hoá đối tượng ra file JSON với định dạng thụt lề dễ đọc."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    """Đọc và giải mã toàn bộ nội dung một file JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
