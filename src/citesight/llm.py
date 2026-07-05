"""Pluggable LLM provider layer (model routing).

Default provider is Gemini (free tier via Google AI Studio: https://aistudio.google.com/apikey).
Anthropic is kept as an alternative. With no key configured, a StubClient keeps the whole
pipeline runnable offline. Provider SDKs are imported lazily so the base install stays light.
"""

from __future__ import annotations

from typing import Protocol

from citesight.config import Settings, get_settings


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str: ...


class StubClient:
    """No key required — echoes a marker so the graph runs offline."""

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        return "(stub answer — set CITESIGHT_GOOGLE_API_KEY for real Gemini synthesis) " + user[:300]


class GeminiClient:
    def __init__(self, api_key: str, model: str) -> None:
        from google import genai  # lazy
        from google.genai import types

        self._types = types
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=user,
            config=self._types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=max_tokens,
                temperature=0.0,
            ),
        )
        return response.text or ""


class AnthropicClient:
    def __init__(self, api_key: str, model: str) -> None:
        import anthropic  # lazy

        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> str:
        message = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in message.content if block.type == "text")


def get_llm_client(settings: Settings | None = None, model: str | None = None) -> LLMClient:
    settings = settings or get_settings()
    provider = settings.active_provider
    if provider == "gemini":
        return GeminiClient(settings.google_api_key, model or settings.synth_model)
    if provider == "anthropic":
        return AnthropicClient(settings.anthropic_api_key, model or settings.synth_model)
    return StubClient()
