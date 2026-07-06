from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass

from app.models.schemas import ChatMessage


@dataclass
class ProviderResult:
    content: str
    model_used: str
    input_tokens: int
    output_tokens: int


class ProviderError(Exception):
    """Raised when a provider fails and the gateway should try the next one."""


class LLMProvider(ABC):
    """
    Every concrete provider (Anthropic, OpenAI, local Ollama, mock) implements
    this same interface. This is the same shape as a payment/shipping provider
    adapter - swap the backend, keep the contract identical.
    """

    name: str = "base"
    default_model: str = ""

    # rough $ per 1K tokens, used for cost metering middleware
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> ProviderResult: ...

    @abstractmethod
    async def stream(
        self,
        messages: list[ChatMessage],
        model: str | None,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[str]: ...

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return round(
            (input_tokens / 1000) * self.cost_per_1k_input
            + (output_tokens / 1000) * self.cost_per_1k_output,
            6,
        )
