"""Lớp LLM dùng chung: cache SQLite, giới hạn tốc độ, retry, thống kê token.

Mọi lời gọi LLM trong dự án (sinh câu trả lời, tóm tắt RAPTOR, trích xuất LightRAG,
tách câu hỏi SG-RAG, chấm điểm) đều đi qua :class:`CachedLLM` để:

* chạy lại thí nghiệm không tốn quota và cho kết quả giống hệt (temperature=0 + cache);
* tôn trọng giới hạn RPM của API (token bucket);
* đếm số lời gọi / token để báo cáo chi phí lập chỉ mục.
"""

from __future__ import annotations

import logging
import random
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..utils import sha256

log = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Kết quả trả về chuẩn hoá từ một lượt gọi LLM.

    Attributes:
        text: Nội dung văn bản mô hình sinh ra.
        input_tokens: Số token đầu vào (prompt + system).
        output_tokens: Số token đầu ra mô hình sinh ra.
    """

    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class RetryableError(Exception):
    """Lỗi tạm thời (429, 5xx, timeout) — nên thử lại."""


class LLMBackend(ABC):
    """Một nhà cung cấp LLM cụ thể (Gemini, OpenAI-compatible, giả lập...)."""

    model: str

    @abstractmethod
    def complete(
        self, prompt: str, *, system: str | None, temperature: float, max_tokens: int
    ) -> LLMResponse:
        """Gọi API suy luận đồng bộ và trả về :class:`LLMResponse`."""


class SQLiteCache:
    """Cache phản hồi LLM trên SQLite (chế độ WAL) để tái lập kết quả và tiết kiệm quota."""

    def __init__(self, path: str | Path):
        """Mở kết nối SQLite và tạo bảng ``llm_cache`` nếu chưa tồn tại."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, model TEXT, "
            "response TEXT, input_tokens INT, output_tokens INT, created REAL)"
        )
        self._conn.commit()

    def get(self, key: str) -> LLMResponse | None:
        """Tra cứu phản hồi đã lưu theo khoá SHA-256 (trả về ``None`` nếu chưa có)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT response, input_tokens, output_tokens FROM llm_cache WHERE key=?", (key,)
            ).fetchone()
        return LLMResponse(row[0], row[1], row[2]) if row else None

    def put(self, key: str, model: str, resp: LLMResponse) -> None:
        """Lưu hoặc ghi đè phản hồi LLM vào bảng cache."""
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?,?,?)",
                (key, model, resp.text, resp.input_tokens, resp.output_tokens, time.time()),
            )
            self._conn.commit()


class RateLimiter:
    """Giới hạn số request/phút (RPM) và tuỳ chọn token/phút (TPM) theo cửa sổ trượt."""

    def __init__(self, rpm: float | None, tpm: int | None = None):
        """Khởi tạo bộ điều tiết tốc độ theo RPM và TPM."""
        self.interval = 60.0 / rpm if rpm else 0.0
        self.tpm = int(tpm) if tpm else None
        self._lock = threading.Lock()
        self._next = 0.0
        self._tok_window: deque[tuple[float, int]] = deque()
        self._tok_sum = 0

    def _compute_wait_locked(self, now: float, est_tokens: int) -> float:
        """Tính số giây tối thiểu phải chờ ở thời điểm ``now`` (caller phải giữ ``_lock``)."""
        sleep_for = 0.0
        if self.tpm:
            # Dùng cửa sổ 60.5s để bù sai số đồng hồ và độ trễ mạng nhẹ ở biên phút
            cutoff = now - 60.5
            while self._tok_window and self._tok_window[0][0] <= cutoff:
                _, old_tok = self._tok_window.popleft()
                self._tok_sum -= old_tok
            if self._tok_window and self._tok_sum + est_tokens > self.tpm:
                sleep_for = max(sleep_for, self._tok_window[0][0] + 60.5 - now)
        if self.interval and self._next > now:
            sleep_for = max(sleep_for, self._next - now)
        return max(0.0, sleep_for)

    def ready_in(self, est_tokens: int = 0) -> float:
        """Số giây cần chờ trước khi request tiếp theo có thể đi (0.0 nếu sẵn sàng ngay)."""
        if not self.interval and not self.tpm:
            return 0.0
        est_tokens = max(0, int(est_tokens))
        with self._lock:
            return self._compute_wait_locked(time.monotonic(), est_tokens)

    def wait(self, est_tokens: int = 0) -> None:
        """Chờ cho đến khi đủ quota RPM/TPM rồi đăng ký mức tiêu thụ cho request hiện tại."""
        if not self.interval and not self.tpm:
            return
        est_tokens = max(0, int(est_tokens))
        while True:
            with self._lock:
                now = time.monotonic()
                sleep_for = self._compute_wait_locked(now, est_tokens)
                if sleep_for <= 0.0:
                    if self.interval:
                        self._next = now + self.interval
                    if self.tpm and est_tokens > 0:
                        self._tok_window.append((now, est_tokens))
                        self._tok_sum += est_tokens
                    return
            # Ngủ từng nhịp tối đa 5s để các luồng khác có thể thức dậy sớm khi cửa sổ token trượt qua
            time.sleep(min(sleep_for, 5.0) if sleep_for > 0 else 0.05)


@dataclass
class UsageStats:
    """Thống kê số lần gọi, cache hit, lượng token và thời gian gọi API."""

    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    api_seconds: float = 0.0

    def as_dict(self) -> dict:
        """Chuyển thống kê thành dictionary thuần."""
        return dict(self.__dict__)


@dataclass
class UsageTracker:
    """Thống kê theo nhãn (tag), VD 'index:lightrag', 'answer', 'judge'."""

    by_tag: dict[str, UsageStats] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, tag: str, resp: LLMResponse, cached: bool, seconds: float) -> None:
        """Ghi nhận một lượt gọi (hoặc cache hit) vào bộ đếm theo ``tag``."""
        with self._lock:
            s = self.by_tag.setdefault(tag, UsageStats())
            if cached:
                s.cache_hits += 1
            else:
                s.calls += 1
                s.input_tokens += resp.input_tokens
                s.output_tokens += resp.output_tokens
                s.api_seconds += seconds

    def snapshot(self, tag: str) -> dict:
        """Chụp bản sao thống kê hiện tại của ``tag`` (dùng để đo chênh lệch trước/sau index)."""
        with self._lock:
            return self.by_tag.get(tag, UsageStats()).as_dict()


class CachedLLM:
    """Bọc một :class:`LLMBackend` với cache + rate limit + retry + thống kê."""

    def __init__(
        self,
        backend: LLMBackend,
        cache: SQLiteCache | None,
        rpm: float | None = None,
        max_retries: int = 8,
        tracker: UsageTracker | None = None,
        default_tag: str = "default",
        tpm: int | None = None,
    ):
        """Khởi tạo lớp bọc CachedLLM.

        Args:
            backend: Backend LLM thực tế.
            cache: Bộ nhớ đệm SQLite (``None`` để tắt cache).
            rpm: Giới hạn số request/phút ở tầng wrapper.
            max_retries: Số lần thử lại tối đa khi gặp ``RetryableError``.
            tracker: Bộ theo dõi chi phí token/lời gọi.
            default_tag: Nhãn mặc định khi caller không truyền ``tag``.
            tpm: Giới hạn token/phút ở tầng wrapper.
        """
        self.backend = backend
        self.cache = cache
        self.limiter = RateLimiter(rpm, tpm=tpm)
        self.max_retries = max_retries
        self.tracker = tracker or UsageTracker()
        self.default_tag = default_tag

    @property
    def model(self) -> str:
        """Tên model của backend bên dưới."""
        return self.backend.model

    def cache_key(self, prompt: str, system: str | None, temperature: float, max_tokens: int) -> str:
        """Tạo khoá SHA-256 duy nhất từ model, system prompt, user prompt và tham số sinh."""
        return sha256(f"{self.backend.model}\x1f{system or ''}\x1f{prompt}\x1f{temperature}\x1f{max_tokens}")

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tag: str | None = None,
        use_cache: bool = True,
    ) -> str:
        """Gọi sinh văn bản và trả về trực tiếp chuỗi kết quả."""
        return self.generate_full(
            prompt, system=system, temperature=temperature, max_tokens=max_tokens, tag=tag, use_cache=use_cache
        )[0].text

    def generate_full(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tag: str | None = None,
        use_cache: bool = True,
    ) -> tuple[LLMResponse, bool]:
        """Gọi LLM kèm cache, rate limit và retry exponential backoff.

        Args:
            prompt: Nội dung prompt người dùng.
            system: System instruction tuỳ chọn.
            temperature: Nhiệt độ lấy mẫu (mặc định ``0.0`` để tái lập).
            max_tokens: Giới hạn số token đầu ra.
            tag: Nhãn thống kê chi phí (VD ``answer``, ``index:raptor``).
            use_cache: Bật/tắt đọc và ghi cache SQLite.

        Returns:
            Bộ ``(response, cached)`` gồm :class:`LLMResponse` và cờ báo trúng cache.

        Raises:
            RetryableError: Nếu hết ``max_retries`` lần thử lại mà vẫn gặp lỗi tạm thời.
        """
        tag = tag or self.default_tag
        key = self.cache_key(prompt, system, temperature, max_tokens)
        if use_cache and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.tracker.record(tag, hit, cached=True, seconds=0.0)
                return hit, True

        # Ước lượng sơ bộ token (~4 ký tự/token) phục vụ giới hạn TPM trước khi gọi API
        est_tokens = max(1, (len(prompt) + len(system or "")) // 4) + max(1, max_tokens // 4)
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            self.limiter.wait(est_tokens)
            t0 = time.perf_counter()
            try:
                resp = self.backend.complete(
                    prompt, system=system, temperature=temperature, max_tokens=max_tokens
                )
                break
            except RetryableError as e:
                if attempt == self.max_retries:
                    raise
                # Exponential backoff giới hạn trần 120s + jitter 0-25% tránh dồn request đồng thời
                sleep = min(delay * (2**attempt), 120) * (1 + random.random() * 0.25)
                log.warning("LLM lỗi tạm thời (%s) — thử lại sau %.1fs", e, sleep)
                time.sleep(sleep)
        seconds = time.perf_counter() - t0
        if use_cache and self.cache is not None:
            self.cache.put(key, self.backend.model, resp)
        self.tracker.record(tag, resp, cached=False, seconds=seconds)
        return resp, False
