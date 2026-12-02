"""Backend Gemini (SDK ``google-genai``) với tự thích ứng khi model không hỗ trợ một số tham số."""

from __future__ import annotations

import logging
import os

from .base import LLMBackend, LLMResponse, RetryableError

log = logging.getLogger(__name__)


class GeminiBackend(LLMBackend):
    def __init__(self, model: str, api_key: str | None = None, thinking_budget: int | None = 0):
        from google import genai

        api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Thiếu GEMINI_API_KEY (đặt trong file .env hoặc Colab Secrets).")
        self.model = model
        self.thinking_budget = thinking_budget
        # `thinking_budget` chỉ dành cho họ Gemini 2.5; Gemini 3.x+ dùng `thinking_level` hoặc mặc định
        self._allow_thinking = thinking_budget is not None and "2.5" in model
        self._allow_system = True
        self._allow_temperature = True
        self._client = genai.Client(api_key=api_key)

    def complete(self, prompt, *, system, temperature, max_tokens) -> LLMResponse:
        from google.genai import errors, types

        resp = None
        for _ in range(4):
            cfg: dict = {"max_output_tokens": max_tokens}
            contents = prompt
            if self._allow_temperature:
                cfg["temperature"] = temperature
            if system:
                if self._allow_system:
                    cfg["system_instruction"] = system
                else:
                    contents = f"{system}\n\n{prompt}"
            if self._allow_thinking and self.thinking_budget is not None:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
            try:
                resp = self._client.models.generate_content(
                    model=self.model, contents=contents, config=types.GenerateContentConfig(**cfg)
                )
                break
            except errors.ClientError as e:  # 4xx
                code = getattr(e, "code", None)
                if code in (408, 429):
                    raise RetryableError(str(e)[:200]) from e
                msg = str(e).lower()
                if code == 400:
                    if self._allow_thinking and ("thinking" in msg or "invalid argument" in msg):
                        log.info("[%s] tắt thinking_config do model không hỗ trợ", self.model)
                        self._allow_thinking = False
                        continue
                    if system and self._allow_system and (
                        "system" in msg or "developer instruction" in msg or "invalid argument" in msg
                    ):
                        log.info("[%s] gộp system_instruction vào prompt do model không hỗ trợ", self.model)
                        self._allow_system = False
                        continue
                    if self._allow_temperature and ("temperature" in msg or "invalid argument" in msg):
                        log.info("[%s] bỏ temperature tuỳ chỉnh do model không hỗ trợ", self.model)
                        self._allow_temperature = False
                        continue
                raise
            except errors.ServerError as e:  # 5xx
                raise RetryableError(str(e)[:200]) from e
            except (TimeoutError, ConnectionError) as e:
                raise RetryableError(str(e)) from e

        assert resp is not None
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
