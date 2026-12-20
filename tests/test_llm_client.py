"""Unit tests (and optional live test) for src/llm_client.py."""

import os
from types import SimpleNamespace

from google.genai import errors
import pytest

from src.llm_client import (
    GeminiClient,
    LLMConfigurationError,
    LLMGenerationError,
    load_gemini_config,
)


def test_missing_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("src.llm_client.PROJECT_ROOT", tmp_path)

    with pytest.raises(LLMConfigurationError):
        load_gemini_config()


def test_placeholder_api_key_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "your_gemini_api_key_here")
    monkeypatch.setattr("src.llm_client.PROJECT_ROOT", tmp_path)

    with pytest.raises(LLMConfigurationError):
        load_gemini_config()


def test_streamlit_secrets_fallback_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr("src.llm_client.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        "src.llm_client._read_streamlit_secret",
        lambda key: "secret-test-key" if key == "GEMINI_API_KEY" else "gemini-3.5-flash-lite",
    )

    api_key, model_name = load_gemini_config()
    assert api_key == "secret-test-key"
    assert model_name == "gemini-3.5-flash-lite"


def test_gemini_client_handles_successful_mock_response() -> None:
    class _FakeModels:
        def generate_content(self, model: str, contents: str, config: object):
            return SimpleNamespace(text="Supervised learning uses labeled training data. [S1]")

    fake_sdk = SimpleNamespace(models=_FakeModels())
    client = GeminiClient(model_name="gemini-2.5-flash", sdk_client=fake_sdk)
    res = client.generate("System prompt", "Question: What is supervised learning?")

    assert res["text"] == "Supervised learning uses labeled training data. [S1]"
    assert res["model_name"] == "gemini-2.5-flash"
    assert res["latency_seconds"] >= 0.0


def test_gemini_client_handles_api_error_and_rate_limit() -> None:
    class _RateLimitModels:
        def generate_content(self, model: str, contents: str, config: object):
            raise errors.APIError(429, {"error": {"message": "Quota exceeded"}})

    client = GeminiClient(
        model_name="gemini-2.5-flash",
        sdk_client=SimpleNamespace(models=_RateLimitModels()),
        max_retries=0,
    )
    with pytest.raises(LLMGenerationError, match="429"):
        client.generate("Sys", "User prompt")


def test_gemini_client_handles_timeout_error() -> None:
    class _TimeoutModels:
        def generate_content(self, model: str, contents: str, config: object):
            raise TimeoutError("Request timed out")

    client = GeminiClient(
        model_name="gemini-2.5-flash",
        sdk_client=SimpleNamespace(models=_TimeoutModels()),
        max_retries=0,
    )
    with pytest.raises(LLMGenerationError, match="timed out"):
        client.generate("Sys", "User prompt")


def test_gemini_client_rejects_empty_prompt() -> None:
    client = GeminiClient(
        model_name="gemini-2.5-flash",
        sdk_client=SimpleNamespace(models=SimpleNamespace()),
    )
    with pytest.raises(ValueError):
        client.generate("Sys", "   ")


def test_live_gemini_api_optional() -> None:
    from dotenv import load_dotenv
    from src.config import PROJECT_ROOT

    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        pytest.skip("GEMINI_API_KEY not configured for live integration test")

    client = GeminiClient()
    res = client.generate(
        "Answer in one short sentence.",
        "What is 2 + 2?",
    )
    assert "4" in res["text"]
