from __future__ import annotations

from collections.abc import AsyncIterator

import anthropic

from app.config import get_settings
from app.llm.base import LLMProvider, ProviderError, ProviderResult
from app.models.schemas import ChatMessage, Role


class AnthropicProvider(LLMProvider):
    name = "anthropic"
    default_model = "claude-sonnet-4-6"
    cost_per_1k_input = 0.003
    cost_per_1k_output = 0.015

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.anthropic_api_key:
            self._client = None
        else:
            self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    def _split_system(self, messages: list[ChatMessage]) -> tuple[str | None, list[dict]]:
        system = None
        converted = []
        for m in messages:
            if m.role == Role.system:
                system = m.content
            else:
                converted.append({"role": m.role.value, "content": m.content})
        return system, converted

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> ProviderResult:
        if self._client is None:
            raise ProviderError("Anthropic API key not configured")

        system, converted = self._split_system(messages)
        try:
            response = await self._client.messages.create(
                model=model or self.default_model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=converted,
            )
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic request failed: {exc}") from exc

        text = "".join(block.text for block in response.content if block.type == "text")
        return ProviderResult(
            content=text,
            model_used=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        if self._client is None:
            raise ProviderError("Anthropic API key not configured")

        system, converted = self._split_system(messages)
        try:
            async with self._client.messages.stream(
                model=model or self.default_model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=converted,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except anthropic.APIError as exc:
            raise ProviderError(f"Anthropic streaming failed: {exc}") from exc
