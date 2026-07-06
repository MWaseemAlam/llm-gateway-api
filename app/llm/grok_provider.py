from __future__ import annotations

from collections.abc import AsyncIterator

import openai

from app.config import get_settings
from app.llm.base import LLMProvider, ProviderError, ProviderResult
from app.models.schemas import ChatMessage


class GrokProvider(LLMProvider):
    """
    xAI's Grok API is OpenAI-compatible, so this reuses the `openai` SDK
    pointed at xAI's base URL instead of a separate xAI SDK. This is a good
    example of why the LLMProvider interface pays off: two very different
    companies' APIs, same adapter shape, zero changes needed upstream.
    """

    name = "grok"
    default_model = "grok-4"
    cost_per_1k_input = 0.003
    cost_per_1k_output = 0.015

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.grok_api_key:
            self._client = None
        else:
            self._client = openai.AsyncOpenAI(
                api_key=settings.grok_api_key,
                base_url="https://api.x.ai/v1",
            )

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> ProviderResult:
        if self._client is None:
            raise ProviderError("Grok API key not configured")

        try:
            response = await self._client.chat.completions.create(
                model=model or self.default_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": m.role.value, "content": m.content} for m in messages],
            )
        except openai.APIError as exc:
            raise ProviderError(f"Grok request failed: {exc}") from exc

        choice = response.choices[0]
        return ProviderResult(
            content=choice.message.content or "",
            model_used=response.model,
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        if self._client is None:
            raise ProviderError("Grok API key not configured")

        try:
            stream = await self._client.chat.completions.create(
                model=model or self.default_model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": m.role.value, "content": m.content} for m in messages],
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except openai.APIError as exc:
            raise ProviderError(f"Grok streaming failed: {exc}") from exc
