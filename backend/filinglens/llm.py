"""Minimal LLM clients over plain HTTP, so the provider is a config value, not a dependency.

- AnthropicLLM: the Anthropic Messages API.
- OpenAICompatibleLLM: any /chat/completions endpoint: OpenAI, Groq, Gemini's OpenAI-compatible
  endpoint, or a local Ollama server (free, no key) at http://localhost:11434/v1.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    model: str

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion: ...


def _post_json(session: Any, url: str, headers: dict[str, str], body: dict[str, Any], timeout: int, retries: int = 2) -> dict[str, Any]:
    """POST with retries on rate limits and transient server errors."""
    delay = 1.0
    for attempt in range(retries + 1):
        try:
            response = session.post(url, headers=headers, json=body, timeout=timeout)
        except Exception as exc:  # network errors
            if attempt == retries:
                raise LLMError(f"request to {url} failed: {exc}") from exc
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code not in (429, 500, 502, 503, 529) or attempt == retries:
                raise LLMError(f"{url} returned {response.status_code}: {response.text[:300]}")
        time.sleep(delay)
        delay *= 2
    raise LLMError("unreachable")  # pragma: no cover


def _default_session() -> Any:
    import requests

    return requests.Session()


class AnthropicLLM:
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.anthropic.com", timeout: int = 60, session: Any = None):
        if not api_key:
            raise ValueError("LLM_PROVIDER=anthropic needs LLM_API_KEY or ANTHROPIC_API_KEY")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or _default_session()

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion:
        data = _post_json(
            self.session,
            f"{self.base_url}/v1/messages",
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            },
            self.timeout,
        )
        text = "".join(block.get("text", "") for block in data.get("content", []) if block.get("type") == "text")
        usage = data.get("usage", {})
        return Completion(text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0)), data.get("model", self.model))


class OpenAICompatibleLLM:
    def __init__(self, api_key: str, model: str, base_url: str = "https://api.openai.com/v1", timeout: int = 60, session: Any = None):
        if not model:
            raise ValueError("LLM_PROVIDER=openai needs LLM_MODEL (the model name your endpoint serves)")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or _default_session()

    def complete(self, system: str, prompt: str, max_tokens: int) -> Completion:
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        data = _post_json(
            self.session,
            f"{self.base_url}/chat/completions",
            headers,
            {
                "model": self.model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            },
            self.timeout,
        )
        choices = data.get("choices") or [{}]
        text = (choices[0].get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        return Completion(text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), data.get("model", self.model))


DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"


def make_llm(provider: str, *, api_key: str, model: str, base_url: str, timeout: int) -> LLM:
    if provider == "anthropic":
        return AnthropicLLM(api_key, model or DEFAULT_ANTHROPIC_MODEL, base_url or "https://api.anthropic.com", timeout)
    if provider == "openai":
        return OpenAICompatibleLLM(api_key, model, base_url or "https://api.openai.com/v1", timeout)
    raise ValueError(f"Unknown LLM_PROVIDER {provider!r}; expected 'extractive', 'anthropic' or 'openai'")
