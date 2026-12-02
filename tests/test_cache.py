"""Kiểm thử cache SQLite và bộ đếm token của CachedLLM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from trirag.llm.base import CachedLLM, RateLimiter, SQLiteCache, UsageTracker
from trirag.llm.fake import FakeBackend
from trirag.llm.gemini import GeminiBackend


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
