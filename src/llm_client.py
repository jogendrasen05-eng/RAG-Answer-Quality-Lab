"""Phase 6: Configurable Gemini API client using the official Google Gen AI SDK."""

import os
import time
from typing import Any

from dotenv import load_dotenv

from src.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    PROJECT_ROOT,
)


class LLMConfigurationError(RuntimeError):
    """Raised when required LLM configuration (such as GEMINI_API_KEY) is missing."""


class LLMGenerationError(RuntimeError):
    """Raised when an LLM API call fails due to network, rate-limit, or API errors."""


def _read_streamlit_secret(key: str) -> str:
    """Safely read a secret from ``st.secrets`` when running inside Streamlit."""
    try:
        import streamlit as st

        value = st.secrets.get(key, "")
        return str(value).strip() if value is not None else ""
    except Exception:
        return ""


def load_gemini_config(model_name: str | None = None) -> tuple[str, str]:
    """Load GEMINI_API_KEY and model name from .env, env vars, or Streamlit secrets.

    Never hardcodes or logs secret API keys.
    """
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        secret_key = _read_streamlit_secret("GEMINI_API_KEY")
        if secret_key:
            api_key = secret_key

    if not api_key or api_key == "your_gemini_api_key_here":
        raise LLMConfigurationError(
            "GEMINI_API_KEY is not configured. Set it in Streamlit Secrets, a local "
            "'.env' file, or environment variables before calling Gemini."
        )

    env_or_secret_model = (
        os.getenv("GEMINI_MODEL", "").strip() or _read_streamlit_secret("GEMINI_MODEL")
    )
    resolved_model = (model_name or env_or_secret_model).strip() or DEFAULT_GEMINI_MODEL
    return api_key, resolved_model


class GeminiClient:
    """Thin, configurable wrapper around the official ``google-genai`` SDK."""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
        timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
        max_retries: int = 2,
        sdk_client: Any | None = None,
    ) -> None:
        """Initialize the Gemini client.

        Args:
            model_name: Gemini model identifier (defaults to GEMINI_MODEL env or config).
            api_key: Optional explicit API key (otherwise loaded from GEMINI_API_KEY).
            temperature: Sampling temperature for grounded generation.
            timeout_seconds: Request timeout in seconds.
            max_retries: Number of retries on transient rate-limit/server errors.
            sdk_client: Optional pre-built or mocked ``genai.Client`` for testing.
        """
        if sdk_client is not None:
            self.model_name = (model_name or DEFAULT_GEMINI_MODEL).strip()
            self._client = sdk_client
        else:
            if api_key is not None:
                clean_key = api_key.strip()
                if not clean_key:
                    raise LLMConfigurationError("Provided GEMINI_API_KEY is empty.")
                resolved_model = (
                    (model_name or os.getenv("GEMINI_MODEL", "")).strip()
                    or DEFAULT_GEMINI_MODEL
                )
            else:
                clean_key, resolved_model = load_gemini_config(model_name=model_name)

            from google import genai
            from google.genai import types

            self.model_name = resolved_model
            timeout_ms = max(1000, int(timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=clean_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)

    def generate(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Generate a response from Gemini with error, timeout, and rate-limit handling.

        Returns:
            Dictionary containing ``text``, ``model_name``, and ``latency_seconds``.
        """
        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("user_prompt must be a non-empty string.")

        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=self.temperature,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                elapsed = time.perf_counter() - start
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise LLMGenerationError(
                        "Gemini returned an empty response body."
                    )
                return {
                    "text": text,
                    "model_name": self.model_name,
                    "latency_seconds": round(elapsed, 4),
                }
            except errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                is_retryable = status_code in {429, 500, 502, 503, 504}
                if is_retryable and attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt, 4.0))
                    continue
                if status_code == 429:
                    raise LLMGenerationError(
                        f"Gemini rate limit exceeded (HTTP 429): {exc}"
                    ) from exc
                raise LLMGenerationError(
                    f"Gemini API error (code={status_code}): {exc}"
                ) from exc
            except TimeoutError as exc:
                raise LLMGenerationError(
                    f"Gemini request timed out after {self.timeout_seconds}s: {exc}"
                ) from exc
            except Exception as exc:
                if isinstance(exc, LLMGenerationError):
                    raise
                raise LLMGenerationError(
                    f"Unexpected error calling Gemini ({type(exc).__name__}): {exc}"
                ) from exc

        raise LLMGenerationError(f"Gemini request failed after retries: {last_exc}")
