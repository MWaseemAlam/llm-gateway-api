from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator

from app.config import get_settings
from app.llm.anthropic_provider import AnthropicProvider
from app.llm.base import LLMProvider, ProviderError, ProviderResult
from app.llm.grok_provider import GrokProvider
from app.llm.mock_provider import MockProvider
from app.llm.openai_provider import OpenAIProvider
from app.models.schemas import ChatMessage

logger = logging.getLogger("llm_gateway")


class LLMGateway:
    """
    Single entrypoint for all LLM calls in the app.

    Routes to providers in priority order and automatically falls back to the
    next provider if one fails (auth error, rate limit, timeout, outage).
    Mirrors a provider-factory pattern used for any pluggable external
    integration - the caller never knows or cares which backend served it.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._registry: dict[str, LLMProvider] = {
            "anthropic": AnthropicProvider(),
            "openai": OpenAIProvider(),
            "grok": GrokProvider(),
            "mock": MockProvider(),
        }
        self._priority = settings.provider_priority

    def _ordered_providers(self, preferred: str | None) -> list[LLMProvider]:
        order = self._priority if not preferred else [preferred, *self._priority]
        seen, providers = set(), []
        for name in order:
            if name in seen or name not in self._registry:
                continue
            seen.add(name)
            providers.append(self._registry[name])
        return providers

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        preferred_provider: str | None = None,
    ) -> tuple[ProviderResult, str, int]:
        """Returns (result, provider_name_used, latency_ms). Falls back on failure."""
        last_error: Exception | None = None

        for provider in self._ordered_providers(preferred_provider):
            start = time.perf_counter()
            try:
                result = await provider.complete(messages, model, max_tokens, temperature)
                latency_ms = int((time.perf_counter() - start) * 1000)
                return result, provider.name, latency_ms
            except ProviderError as exc:
                logger.warning("Provider %s failed, trying next: %s", provider.name, exc)
                last_error = exc
                continue

        raise ProviderError(f"All providers failed. Last error: {last_error}")

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        preferred_provider: str | None = None,
    ) -> AsyncIterator[tuple[str, str]]:
        """
        Streams (chunk, provider_name) tuples. Falls back to the next provider
        only if the FIRST chunk fails (avoids splicing two different partial
        responses together mid-stream once tokens have already reached the client).
        """
        last_error: Exception | None = None

        for provider in self._ordered_providers(preferred_provider):
            try:
                agen = provider.stream(messages, model, max_tokens, temperature)
                first_chunk = await agen.__anext__()
                yield first_chunk, provider.name
                async for chunk in agen:
                    yield chunk, provider.name
                return
            except StopAsyncIteration:
                return
            except ProviderError as exc:
                logger.warning("Provider %s failed before first token: %s", provider.name, exc)
                last_error = exc
                continue

        raise ProviderError(f"All providers failed to stream. Last error: {last_error}")

    def get_provider(self, name: str) -> LLMProvider:
        return self._registry[name]


_gateway_instance: LLMGateway | None = None


def get_gateway() -> LLMGateway:
    global _gateway_instance
    if _gateway_instance is None:
        _gateway_instance = LLMGateway()
    return _gateway_instance
