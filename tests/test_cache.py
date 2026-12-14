"""Kiểm thử cache SQLite và bộ đếm token của CachedLLM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from trirag.llm.base import CachedLLM, RateLimiter, SQLiteCache, UsageTracker
from trirag.llm.fake import FakeBackend
from trirag.llm.gemini import GeminiBackend, QuotaExhaustedError, collect_gemini_keys


def test_sqlite_cache_deduplicates_calls(tmp_path: Path):
    db_path = tmp_path / "llm_cache.sqlite"
    backend = FakeBackend(responder=lambda prompt, sys: f"ans:{prompt}", model="fake-v1")
    tracker = UsageTracker()
    llm = CachedLLM(backend, SQLiteCache(db_path), rpm=None, tracker=tracker, default_tag="test")

    out1 = llm.generate("What is RAG?", system="sys", temperature=0.0, max_tokens=32)
    out2 = llm.generate("What is RAG?", system="sys", temperature=0.0, max_tokens=32)
    assert out1 == out2 == "ans:What is RAG?"
    assert backend.calls == 1

    snap = tracker.snapshot("test")
    assert snap["calls"] == 1
    assert snap["cache_hits"] == 1

    # Khởi tạo lại trên cùng file SQLite -> vẫn trúng cache, không gọi backend thêm lần nào
    llm_reloaded = CachedLLM(backend, SQLiteCache(db_path), rpm=None, tracker=tracker, default_tag="test")
    out3 = llm_reloaded.generate("What is RAG?", system="sys", temperature=0.0, max_tokens=32)
    assert out3 == out1
    assert backend.calls == 1


def test_rate_limiter_tracks_tpm_window():
    limiter = RateLimiter(rpm=None, tpm=100)
    limiter.wait(40)
    limiter.wait(40)
    assert limiter._tok_sum == 80


def _make_mock_gemini_backend(monkeypatch, model: str, fake_models):
    import google.genai as genai

    monkeypatch.setattr(genai, "Client", lambda api_key: SimpleNamespace(models=fake_models))
    return GeminiBackend(model, api_key="fake-test-key", thinking_budget=0)


def test_gemini_backend_downgrades_unsupported_400_params(monkeypatch):
    from google.genai import errors

    calls: list[dict] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            cfg_dict = config.model_dump(exclude_none=True)
            calls.append({"model": model, "contents": contents, "cfg": cfg_dict})
            if "thinking_config" in cfg_dict:
                raise errors.ClientError(400, {"error": {"message": "thinking_budget is not supported"}})
            if "system_instruction" in cfg_dict:
                raise errors.ClientError(400, {"error": {"message": "developer instruction is not enabled"}})
            return SimpleNamespace(
                text="OK",
                usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=1),
            )

    backend = _make_mock_gemini_backend(monkeypatch, "gemini-2.5-flash", _FakeModels())
    resp = backend.complete("Hello", system="Be concise", temperature=0.0, max_tokens=16)
    assert resp.text == "OK"
    assert len(calls) == 3
    assert "Be concise" in calls[-1]["contents"]
    assert not backend._allow_thinking and not backend._allow_system


def test_gemini_backend_skips_thinking_budget_on_gemini3_and_handles_generic_400(monkeypatch):
    from google.genai import errors

    calls: list[dict] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            cfg_dict = config.model_dump(exclude_none=True)
            calls.append(cfg_dict)
            if "system_instruction" in cfg_dict:
                raise errors.ClientError(400, {"error": {"message": "Request contains an invalid argument."}})
            return SimpleNamespace(text="OK", usage_metadata=None)

    b = _make_mock_gemini_backend(monkeypatch, "gemini-3.5-flash-lite", _FakeModels())
    assert not b._allow_thinking
    resp = b.complete("Hi", system="sys", temperature=0.0, max_tokens=16)
    assert resp.text == "OK"
    assert len(calls) == 2
    assert "thinking_config" not in calls[0]


def test_collect_gemini_keys_dedup_and_order(monkeypatch):
    for var in ("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY_1", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_10"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GEMINI_API_KEYS", "key-a, key-b; key-a")
    monkeypatch.setenv("GEMINI_API_KEY", "key-main")
    monkeypatch.setenv("GEMINI_API_KEY_10", "key-10")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-2")
    monkeypatch.setenv("GEMINI_API_KEY_1", "key-b")
    keys = collect_gemini_keys()
    assert keys == ["key-a", "key-b", "key-main", "key-2", "key-10"]


def test_gemini_backend_rotates_3_keys_and_stops_on_all_rpd_exhausted(monkeypatch, tmp_path: Path):
    import google.genai as genai
    from google.genai import errors

    call_log: list[str] = []

    def _fake_client(api_key: str):
        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                call_log.append(api_key)
                if api_key == "key-1":
                    raise errors.ClientError(404, {"error": {"message": "This model is no longer available to new users"}})
                if api_key == "key-2":
                    raise errors.ClientError(429, {"error": {"message": "Quota exceeded for Requests per day (PerDay)"}})
                return SimpleNamespace(
                    text="OK",
                    usage_metadata=SimpleNamespace(prompt_token_count=4, candidates_token_count=1),
                )

        return SimpleNamespace(models=_FakeModels())

    monkeypatch.setattr(genai, "Client", _fake_client)
    backend = GeminiBackend(
        "gemini-3.5-flash-lite",
        api_key=["key-1", "key-2", "key-3"],
        rpm=60,
        cooldown_429=0.0,
        rpd_strikes=1,
    )
    resp = backend.complete("Hello", system="Be concise", temperature=0.0, max_tokens=16)
    assert resp.text == "OK"
    assert call_log == ["key-1", "key-2", "key-3"]
    assert backend._slots[0].dead and backend._slots[0].dead_reason == "HTTP 404"
    assert backend._slots[1].dead and "RPD" in (backend._slots[1].dead_reason or "")
    assert not backend._slots[2].dead

    # Khi rpd_strikes=3: lần 429 đầu tiên chỉ đặt cooldown chứ KHÔNG khai tử oan key (chạm RPM phút)
    def _rpm_then_ok_client(api_key: str):
        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                call_log.append(f"rpm:{api_key}")
                if api_key == "key-rpm":
                    raise errors.ClientError(
                        429,
                        {"error": {"message": "Quota exceeded for metric PerDay/PerMinute, please retry in 12s"}},
                    )
                return SimpleNamespace(
                    text="OK2",
                    usage_metadata=SimpleNamespace(prompt_token_count=3, candidates_token_count=1),
                )

        return SimpleNamespace(models=_FakeModels())

    monkeypatch.setattr(genai, "Client", _rpm_then_ok_client)
    rpm_backend = GeminiBackend(
        "gemini-3.5-flash-lite",
        api_key=["key-rpm", "key-ok"],
        cooldown_429=62.0,
        rpd_strikes=3,
    )
    assert rpm_backend.complete("Hi", system=None, temperature=0.0, max_tokens=16).text == "OK2"
    assert not rpm_backend._slots[0].dead
    assert rpm_backend._slots[0].consecutive_429 == 1
    assert rpm_backend._slots[0].cooldown_until > 0.0

    # Khi key chạm 429 liên tiếp đủ rpd_strikes=3 lần mới bị đánh dấu dead, và tất cả dead -> QuotaExhaustedError
    def _all_rpd_client(api_key: str):
        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                call_log.append(f"exhaust:{api_key}")
                raise errors.ClientError(429, {"error": {"message": "GenerateRequestsPerDayPerProjectPerModel PerDay"}})

        return SimpleNamespace(models=_FakeModels())

    monkeypatch.setattr(genai, "Client", _all_rpd_client)
    exhausted_backend = GeminiBackend(
        "gemini-3.5-flash-lite",
        api_key=["key-a", "key-b", "key-c"],
        cooldown_429=0.0,
        rpd_strikes=3,
    )
    cached_llm = CachedLLM(exhausted_backend, SQLiteCache(tmp_path / "llm.sqlite"), max_retries=5)
    with pytest.raises(QuotaExhaustedError):
        cached_llm.generate("Trigger", system=None, temperature=0.0, max_tokens=16)
    assert all(s.dead for s in exhausted_backend._slots)
    assert call_log.count("exhaust:key-a") == 3
    assert call_log.count("exhaust:key-b") == 3
    assert call_log.count("exhaust:key-c") == 3


def test_gemini_backend_uses_thinking_level_and_headroom_on_3_8_flash(monkeypatch):
    import google.genai as genai

    captured: list[dict] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            captured.append({"model": model, "cfg": config.model_dump(exclude_none=True)})
            return SimpleNamespace(
                text="Paris",
                usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=1),
            )

    monkeypatch.setattr(genai, "Client", lambda api_key: SimpleNamespace(models=_FakeModels()))
    backend = GeminiBackend("gemini-3.8-flash", api_key="fake-key", thinking_level="low")
    resp = backend.complete("Capital of France?", system="Short phrase.", temperature=0.0, max_tokens=64)
    assert resp.text == "Paris"
    assert len(captured) == 1
    assert captured[0]["model"] == "gemini-3.8-flash"
    assert captured[0]["cfg"]["max_output_tokens"] >= 512
    level = captured[0]["cfg"]["thinking_config"]["thinking_level"]
    assert getattr(level, "value", str(level)).lower() == "low"

    # Với thinking_level="minimal" (như gemini-3.1-flash-lite), giữ nguyên max_output_tokens=64
    captured.clear()
    backend_lite = GeminiBackend("gemini-3.1-flash-lite", api_key="fake-key", thinking_level="minimal")
    resp_lite = backend_lite.complete("Capital of France?", system="Short phrase.", temperature=0.0, max_tokens=64)
    assert resp_lite.text == "Paris"
    assert captured[0]["model"] == "gemini-3.1-flash-lite"
    assert captured[0]["cfg"]["max_output_tokens"] == 64
    level_lite = captured[0]["cfg"]["thinking_config"]["thinking_level"]
    assert getattr(level_lite, "value", str(level_lite)).lower() == "minimal"


def test_gemini_backend_retries_on_httpx_read_timeout(monkeypatch):
    import google.genai as genai
    import httpx

    seen: list[str] = []

    def _fake_client(api_key: str):
        class _FakeModels:
            def generate_content(self, *, model, contents, config):
                seen.append(api_key)
                if api_key == "key-timeout":
                    raise httpx.ReadTimeout("The read operation timed out")
                return SimpleNamespace(
                    text="Recovered",
                    usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=1),
                )

        return SimpleNamespace(models=_FakeModels())

    monkeypatch.setattr(genai, "Client", _fake_client)
    backend = GeminiBackend("gemini-3.1-flash-lite", api_key=["key-timeout", "key-ok"], thinking_level="minimal")
    resp = backend.complete("Hello", system=None, temperature=0.0, max_tokens=64)
    assert resp.text == "Recovered"
    assert seen == ["key-timeout", "key-ok"]
    assert not backend._slots[0].dead
