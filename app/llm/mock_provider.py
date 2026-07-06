from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from app.llm.base import LLMProvider, ProviderResult
from app.models.schemas import ChatMessage


class MockProvider(LLMProvider):
    """
    Deterministic fake provider. Always succeeds.
    Used as the last fallback so the gateway never fully fails,
    and lets you run/demo/test the whole system with zero API keys.
    """

    name = "mock"
    default_model = "mock-echo-v1"
    cost_per_1k_input = 0.0
    cost_per_1k_output = 0.0

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> ProviderResult:
        last_user = next((m.content for m in reversed(messages) if m.role.value == "user"), "")
        reply = f"[mock response] You said: {last_user[:200]}"
        return ProviderResult(
            content=reply,
            model_used=self.default_model,
            input_tokens=len(last_user.split()),
            output_tokens=len(reply.split()),
        )

    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]:
        result = await self.complete(messages, model, max_tokens, temperature)
        for word in result.content.split(" "):
            yield word + " "
            await asyncio.sleep(0.03)  # simulate token-by-token latency
