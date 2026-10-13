"""LLM provider interface + generation result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(slots=True)
class LLMMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(slots=True)
class LLMUsage:
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    estimated_cost_usd: float


@dataclass(slots=True)
class LLMResult:
    text: str
    usage: LLMUsage
    finish_reason: str = "stop"
    raw: dict = field(default_factory=dict)


class LLMProvider(ABC):
    """All generation backends implement this. Application code never imports
    the OpenAI SDK — providers are swapped via configuration."""

    model_name: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float | None = None,
    ) -> LLMResult: ...

    @abstractmethod
    async def health_check(self) -> bool: ...
