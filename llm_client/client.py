from __future__ import annotations

import json
import os
from typing import Optional

from config import llm_config


class LLMError(RuntimeError):
    """Raised when the configured LLM provider cannot complete a request."""


def _extract_response_text(response: object) -> str:
    """Pull assistant text out of an OpenAI-compatible chat completion response."""
    try:
        content = response.choices[0].message.content  # type: ignore[index,attr-defined]
    except (AttributeError, IndexError, TypeError):
        return ""
    return content or ""


def _coerce_json_object(text: str) -> str:
    """Return the most JSON-object-like substring of a model response.

    Models occasionally wrap JSON in prose or code fences; slicing from the
    first '{' to the last '}' recovers the payload in those cases.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        stripped = cleaned.strip("`")
        # Drop a leading language tag such as ```json
        if stripped.lower().startswith("json"):
            stripped = stripped[4:]
        cleaned = stripped.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def parse_llm_json(text: str) -> dict:
    """Parse a model response into a dict, raising LLMError on failure."""
    try:
        data = json.loads(_coerce_json_object(text))
    except json.JSONDecodeError as exc:
        raise LLMError(f"LLM returned invalid JSON: {text[:200]}") from exc
    if not isinstance(data, dict):
        raise LLMError("LLM returned JSON that is not an object.")
    return data


class LLMClient:
    """
    Provider-agnostic chat client. Supports:

    - "groq":   hosted Groq cloud inference (GROQ_API_KEY required)
    - "ollama": local OpenAI-compatible server (OLLAMA_BASE_URL)
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        provider: Optional[str] = None,
    ) -> None:
        self.provider = (provider or llm_config.provider).lower()
        self.model = model or llm_config.model
        self.temperature = temperature if temperature is not None else llm_config.temperature
        self.timeout = llm_config.timeout

        if self.provider == "groq":
            self._backend = self._init_groq()
        elif self.provider == "ollama":
            self._backend = self._init_ollama()
        else:
            raise LLMError(
                f"Unsupported LLM provider '{self.provider}'. Use 'groq' or 'ollama'."
            )

    def _init_groq(self):
        from groq import Groq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Configure it in the environment or .env file."
            )
        return Groq(api_key=api_key, timeout=self.timeout)

    def _init_ollama(self):
        from openai import OpenAI

        base_url = llm_config.ollama_base_url.rstrip("/") + "/v1"
        return OpenAI(base_url=base_url, api_key="ollama", timeout=self.timeout)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> str:
        """Perform a chat completion request and return the response text."""
        try:
            response = self._backend.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"LLM request failed ({self.provider}): {exc}") from exc
        return _extract_response_text(response)


def _default_provider() -> str:
    return llm_config.provider


def _create_default_client() -> LLMClient:
    """Build the shared client, tolerating misconfiguration at import time.

    An import should never crash the whole API: a missing key surfaces as a
    clear LLMError on first use instead. Tests monkeypatch `chat` directly.
    """
    try:
        return LLMClient()
    except LLMError as exc:
        import logging

        # Capture the message now: the exception variable is unbound after
        # the except block, so a closure must not reference `exc` directly.
        config_error = str(exc)
        logging.getLogger(__name__).warning("LLM client not configured: %s", config_error)

        class _UnavailableClient:
            def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
                raise LLMError(config_error)

        return _UnavailableClient()  # type: ignore[return-value]


# Shared default client
llm_client = _create_default_client()
