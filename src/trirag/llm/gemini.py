"""Backend Gemini (SDK ``google-genai``) hỗ trợ xoay vòng nhiều API key, rate-limit theo từng khoá và tự thích ứng tham số."""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from .base import LLMBackend, LLMResponse, RateLimiter, RetryableError

log = logging.getLogger(__name__)


class QuotaExhaustedError(RuntimeError):
    """Tất cả API key Gemini khả dụng đều đã hết hạn mức ngày (RPD) hoặc bị từ chối."""


def _split_keys(raw: str) -> list[str]:
    """Tách chuỗi chứa một hoặc nhiều API key phân tách bởi khoảng trắng, dấu phẩy hoặc chấm phẩy."""
    return [tok.strip() for tok in re.split(r"[\s,;]+", raw.strip()) if tok.strip()]


def collect_gemini_keys(api_key: str | list[str] | None = None) -> list[str]:
    """Thu thập và khử trùng danh sách Gemini API key theo thứ tự ưu tiên.

    Thứ tự tìm kiếm khi ``api_key`` là ``None``:
    ``GEMINI_API_KEYS`` / ``GEMINI_API_KEY`` -> ``GEMINI_API_KEY_<N>`` (theo số tăng dần)
    -> ``GOOGLE_API_KEYS`` / ``GOOGLE_API_KEY``.

    Args:
        api_key: Key truyền trực tiếp (chuỗi đơn, chuỗi gộp hoặc danh sách).

    Returns:
        Danh sách API key duy nhất giữ nguyên thứ tự ưu tiên.

    Raises:
        RuntimeError: Nếu không tìm thấy API key nào hợp lệ.
    """
    raw_items: list[str] = []
    if api_key is not None:
        if isinstance(api_key, (list, tuple, set)):
            for item in api_key:
                raw_items.extend(_split_keys(str(item)))
        else:
            raw_items.extend(_split_keys(str(api_key)))
    else:
        for env_name in ("GEMINI_API_KEYS", "GEMINI_API_KEY"):
            val = os.environ.get(env_name, "")
            if val.strip():
                raw_items.extend(_split_keys(val))

        numbered: list[tuple[int, str]] = []
        for env_name, val in os.environ.items():
            m = re.fullmatch(r"GEMINI_API_KEY_(\d+)", env_name)
            if m and val and val.strip():
                numbered.append((int(m.group(1)), val))
        for _, val in sorted(numbered, key=lambda x: x[0]):
            raw_items.extend(_split_keys(val))

        for env_name in ("GOOGLE_API_KEYS", "GOOGLE_API_KEY"):
            val = os.environ.get(env_name, "")
            if val.strip():
                raw_items.extend(_split_keys(val))

    keys = list(dict.fromkeys(raw_items))
    if not keys:
        raise RuntimeError("Thiếu GEMINI_API_KEY / GEMINI_API_KEYS (đặt trong file .env hoặc Colab Secrets).")
    return keys


def _mask_key(key: str) -> str:
    """Che bớt ký tự ở giữa của API key để ghi log an toàn."""
    if len(key) <= 10:
        return f"{key[:2]}***"
    return f"{key[:6]}...{key[-4:]}"


def _is_vertex_express_key(key: str) -> bool:
    """Kiểm tra môi trường có bật chế độ Vertex AI / Enterprise hay không."""
    _ = key
    return any(
        os.environ.get(flag, "").strip().lower() in ("1", "true", "yes")
        for flag in ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE")
    )


def _is_invalid_api_key_error(err: Exception) -> bool:
    """Nhận diện lỗi HTTP 400 do API key không hợp lệ/hết hạn thay vì lỗi tham số model."""
    msg = str(err).lower()
    return any(tok in msg for tok in ("api_key_invalid", "api key not valid", "api key expired"))


def _vertex_fallback_models(model: str) -> list[str]:
    """Sinh danh sách model dự phòng trên Vertex AI Express Mode nếu tên gốc gặp HTTP 404."""
    raw = [
        f"{model}-preview" if not model.endswith("-preview") else "",
        "gemini-3.1-flash-lite-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
    ]
    out: list[str] = []
    for candidate in raw:
        if candidate and candidate != model and candidate not in out:
            out.append(candidate)
    return out


@dataclass
class _KeySlot:
    """Trạng thái runtime của một Gemini API key trong pool xoay vòng."""

    index: int
    masked: str
    client: Any
    limiter: RateLimiter
    vertexai: bool = False
    cooldown_until: float = 0.0
    dead: bool = False
    dead_reason: str | None = None
    consecutive_429: int = 0


class GeminiBackend(LLMBackend):
    """Backend gọi Google Gemini qua ``google-genai`` hỗ trợ pool nhiều key và tự hạ cấp tham số."""

    def __init__(
        self,
        model: str,
        api_key: str | list[str] | None = None,
        thinking_budget: int | None = 0,
        thinking_level: str | None = None,
        rpm: float | None = None,
        tpm: int | None = None,
        cooldown_429: float = 62.0,
        rpd_strikes: int = 6,
        timeout_ms: int = 60_000,
    ):
        """Khởi tạo pool client Gemini tương ứng với danh sách API key hiện có.

        Args:
            model: Tên model Gemini (VD ``gemini-3.1-flash-lite``).
            api_key: Key truyền trực tiếp (nếu ``None`` sẽ đọc từ biến môi trường).
            thinking_budget: Ngân sách token suy luận cho dòng Gemini 2.5.
            thinking_level: Mức độ suy luận cho dòng Gemini 3.x+/4.x (``minimal``, ``low``, ...).
            rpm: Giới hạn request/phút cho MỖI API key.
            tpm: Giới hạn token/phút cho MỖI API key.
            cooldown_429: Thời gian nghỉ (giây) của một key khi gặp lỗi 429 tạm thời.
            rpd_strikes: Số lần 429 liên tiếp trước khi coi key đã hết hạn mức ngày (dead).
            timeout_ms: Timeout HTTP cho mỗi lời gọi API (mili-giây).
        """
        from google import genai
        from google.genai import types

        keys = collect_gemini_keys(api_key)
        self.model = model
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level
        # `thinking_budget` dành cho họ Gemini 2.5; Gemini 3.x+/4.x dùng `thinking_level`
        self._use_thinking_level = thinking_level is not None and "2.5" not in model
        self._allow_thinking = self._use_thinking_level or (thinking_budget is not None and "2.5" in model)
        self._allow_system = True
        self._allow_temperature = True
        self.manages_rate_limit = bool(rpm or tpm)
        self.cooldown_429 = max(0.0, float(cooldown_429))
        self.rpd_strikes = max(1, int(rpd_strikes))
        self._lock = threading.Lock()
        self._cursor = 0
        self._vertex_model: str | None = None

        def _make_client(key: str, use_vertex: bool):
            """Khởi tạo ``genai.Client`` cho AI Studio hoặc Vertex AI Express Mode kèm ``timeout_ms``."""
            if use_vertex:
                try:
                    return genai.Client(api_key=key, vertexai=True, http_options=types.HttpOptions(timeout=timeout_ms))
                except TypeError:
                    try:
                        return genai.Client(api_key=key, vertexai=True)
                    except TypeError:
                        return genai.Client(api_key=key)
            try:
                return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=timeout_ms))
            except TypeError:
                return genai.Client(api_key=key)

        self._slots = [
            _KeySlot(
                index=i,
                masked=_mask_key(k),
                client=_make_client(k, use_vertex := _is_vertex_express_key(k)),
                limiter=RateLimiter(rpm, tpm=tpm),
                vertexai=use_vertex,
            )
            for i, k in enumerate(keys, start=1)
        ]

    def _pick_slot(self, est_tokens: int, exclude: set[int]) -> tuple[_KeySlot | None, float, list[_KeySlot]]:
        """Chọn API key tốt nhất còn sống: xoay vòng round-robin và tối thiểu hoá tổng thời gian chờ."""
        with self._lock:
            alive = [s for s in self._slots if not s.dead]
            if not alive:
                return None, 0.0, []
            n = len(self._slots)
            # Duyệt từ `_cursor` để chia đều tải khi nhiều key cùng sẵn sàng (tổng wait = 0)
            ordered = [self._slots[(self._cursor + off) % n] for off in range(n)]
            candidates = [s for s in ordered if not s.dead and s.index not in exclude]
            if not candidates:
                return None, 0.0, alive
            now = time.monotonic()
            best = min(
                candidates,
                key=lambda s: max(0.0, s.cooldown_until - now) + s.limiter.ready_in(est_tokens),
            )
            self._cursor = best.index % n
            cooldown_wait = max(0.0, best.cooldown_until - now)
            return best, cooldown_wait, alive

    def _call_slot(
        self,
        slot: _KeySlot,
        prompt: str,
        *,
        system: str | None,
        temperature: float,
        max_tokens: int,
    ):
        """Gọi API trên một slot, tự động hạ cấp tham số cấu hình (HTTP 400) hoặc tên model Vertex (HTTP 404)."""
        from google.genai import errors, types

        active_model = self._vertex_model if (slot.vertexai and self._vertex_model) else self.model
        fallback_queue = _vertex_fallback_models(self.model) if slot.vertexai else []

        for _ in range(8):
            # Các model thinking 3.x+/4.x (ở mức low/medium/high) tính thought tokens vào chung `max_output_tokens`.
            # Cấp đủ headroom (>= 512) khi bật thinking_level khác `minimal` để không bị cắt cụt câu trả lời ngắn.
            needs_headroom = (
                self._allow_thinking
                and self._use_thinking_level
                and str(self.thinking_level or "").lower() != "minimal"
            )
            effective_max_tokens = max(max_tokens, 512) if needs_headroom else max_tokens
            cfg: dict = {"max_output_tokens": effective_max_tokens}
            contents = prompt
            if self._allow_temperature:
                cfg["temperature"] = temperature
            if system:
                if self._allow_system:
                    cfg["system_instruction"] = system
                else:
                    contents = f"{system}\n\n{prompt}"
            if self._allow_thinking:
                if self._use_thinking_level and self.thinking_level is not None:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
                elif self.thinking_budget is not None:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
            try:
                resp = slot.client.models.generate_content(
                    model=active_model, contents=contents, config=types.GenerateContentConfig(**cfg)
                )
                if slot.vertexai and active_model != self.model and self._vertex_model != active_model:
                    with self._lock:
                        self._vertex_model = active_model
                    log.info("[%s] tự chuyển sang model Vertex AI %s", self.model, active_model)
                return resp
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                if code == 400:
                    # Không hạ cấp config nếu lỗi 400 xuất phát từ API key không hợp lệ/hết hạn
                    if _is_invalid_api_key_error(e):
                        raise
                    msg = str(e).lower()
                    if self._allow_thinking and ("thinking" in msg or "invalid argument" in msg):
                        log.info("[%s] tắt thinking_config do model không hỗ trợ", active_model)
                        self._allow_thinking = False
                        continue
                    if system and self._allow_system and (
                        "system" in msg or "developer instruction" in msg or "invalid argument" in msg
                    ):
                        log.info("[%s] gộp system_instruction vào prompt do model không hỗ trợ", active_model)
                        self._allow_system = False
                        continue
                    if self._allow_temperature and ("temperature" in msg or "invalid argument" in msg):
                        log.info("[%s] bỏ temperature tuỳ chỉnh do model không hỗ trợ", active_model)
                        self._allow_temperature = False
                        continue
                if code == 404 and slot.vertexai and fallback_queue:
                    next_model = fallback_queue.pop(0)
                    log.info("[%s] model không sẵn có trên Vertex AI (404), thử %s", active_model, next_model)
                    active_model = next_model
                    continue
                raise
        raise RuntimeError(f"[{self.model}] Không thể thích ứng tham số cho GenerateContentConfig")

    def complete(self, prompt, *, system, temperature, max_tokens) -> LLMResponse:
        """Thực thi request qua pool API key với cơ chế xoay vòng và phân loại lỗi chi tiết.

        Raises:
            QuotaExhaustedError: Nếu mọi API key đều hết hạn mức ngày hoặc bị vô hiệu hoá.
            RetryableError: Nếu mọi key khả dụng cùng gặp lỗi tạm thời trong lượt gọi này.
        """
        from google.genai import errors

        net_errors: list[type[BaseException]] = [TimeoutError, ConnectionError]
        try:
            import httpx

            net_errors.append(httpx.HTTPError)
        except Exception:
            pass
        try:
            import httpcore

            net_errors.extend([httpcore.TimeoutException, httpcore.NetworkError, httpcore.ProtocolError])
        except Exception:
            pass
        net_error_types = tuple(net_errors)

        est_tokens = max(1, (len(prompt) + len(system or "")) // 4) + max(1, max_tokens // 4)
        tried: set[int] = set()
        last_err: Exception | None = None
        last_retryable: str | None = None

        while True:
            slot, cooldown_wait, alive = self._pick_slot(est_tokens, tried)
            if not alive:
                if len(self._slots) == 1 and last_err is not None and not (
                    isinstance(last_err, errors.ClientError) and getattr(last_err, "code", None) == 429
                ):
                    raise last_err
                summary = "; ".join(f"Key#{s.index}({s.masked}): {s.dead_reason or 'dead'}" for s in self._slots)
                raise QuotaExhaustedError(
                    f"Tất cả {len(self._slots)} API key Gemini đều đã hết hạn mức hoặc bị từ chối ({summary}). "
                    "Hãy thêm GEMINI_API_KEY_<N> mới rồi chạy lại để tiếp tục (resume)."
                )
            if slot is None:
                raise RetryableError(last_retryable or "Tất cả API key khả dụng đều gặp lỗi tạm thời")

            tried.add(slot.index)
            if cooldown_wait > 0.0:
                if cooldown_wait > 95.0:
                    raise RetryableError(f"Key#{slot.index}({slot.masked}) đang cooldown {cooldown_wait:.1f}s")
                time.sleep(cooldown_wait)

            slot.limiter.wait(est_tokens)
            try:
                resp = self._call_slot(
                    slot, prompt, system=system, temperature=temperature, max_tokens=max_tokens
                )
                with self._lock:
                    slot.consecutive_429 = 0
                break
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                if code in (401, 403, 404) or (code == 400 and _is_invalid_api_key_error(e)):
                    # Key không hợp lệ / bị khoá / sai model -> ngưng dùng slot này và xoay sang key kế tiếp
                    with self._lock:
                        slot.dead = True
                        slot.dead_reason = f"HTTP {code} (API key không hợp lệ)" if code == 400 else f"HTTP {code}"
                    last_err = e
                    log.warning(
                        "[Key#%d %s] lỗi HTTP %s (%s) — ngưng dùng khoá này",
                        slot.index,
                        slot.masked,
                        code,
                        str(e)[:160],
                    )
                    if len(self._slots) == 1:
                        raise
                    continue
                if code == 429:  # Đọc `retry in Xs` nếu có; chạm `rpd_strikes` liên tiếp thì đánh dấu hết RPD
                    msg = str(e).lower()
                    retry_m = re.search(r"retry in ([0-9.]+)s", msg)
                    parsed_delay = float(retry_m.group(1)) if retry_m else 0.0
                    with self._lock:
                        slot.consecutive_429 += 1
                        strikes = slot.consecutive_429
                        if strikes >= self.rpd_strikes:
                            slot.dead = True
                            slot.dead_reason = f"429 liên tiếp {strikes} lần (hết RPD)"
                            cooldown = 0.0
                        else:
                            cooldown = max(self.cooldown_429, parsed_delay + 2.0) if self.cooldown_429 > 0 else 0.0
                            slot.cooldown_until = time.monotonic() + cooldown if cooldown > 0 else 0.0
                    last_err = e
                    last_retryable = str(e)[:200]
                    if slot.dead:
                        log.warning(
                            "[Key#%d %s] %s — chuyển sang khoá khác: %s",
                            slot.index,
                            slot.masked,
                            slot.dead_reason,
                            str(e)[:160],
                        )
                    else:
                        log.warning(
                            "[Key#%d %s] 429 tạm thời (lần %d/%d) — cooldown %.0fs rồi xoay sang khoá khác: %s",
                            slot.index,
                            slot.masked,
                            strikes,
                            self.rpd_strikes,
                            cooldown,
                            str(e)[:160],
                        )
                    continue
                if code == 408:  # Timeout phía API -> cooldown ngắn 5s rồi xoay sang key khác
                    with self._lock:
                        slot.cooldown_until = max(slot.cooldown_until, time.monotonic() + 5.0)
                    last_retryable = str(e)[:200]
                    log.warning("[Key#%d %s] lỗi HTTP 408 — chuyển khoá/thử lại", slot.index, slot.masked)
                    continue
                raise
            except errors.ServerError as e:  # Lỗi 5xx từ phía Google -> cooldown ngắn 5s và thử key kế tiếp
                with self._lock:
                    slot.cooldown_until = max(slot.cooldown_until, time.monotonic() + 5.0)
                last_retryable = str(e)[:200]
                log.warning("[Key#%d %s] lỗi server (%s) — chuyển khoá/thử lại", slot.index, slot.masked, str(e)[:120])
                continue
            except net_error_types as e:  # Lỗi kết nối / socket -> cooldown ngắn 5s và xoay key
                with self._lock:
                    slot.cooldown_until = max(slot.cooldown_until, time.monotonic() + 5.0)
                last_retryable = f"{type(e).__name__}: {str(e)[:160]}"
                log.warning(
                    "[Key#%d %s] lỗi mạng/timeout (%s: %s) — chuyển khoá/thử lại",
                    slot.index,
                    slot.masked,
                    type(e).__name__,
                    str(e)[:120],
                )
                continue

        usage = getattr(resp, "usage_metadata", None)
        try:
            text = resp.text or ""
        except ValueError:
            text = ""
        return LLMResponse(
            text=text,
            input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
        )
