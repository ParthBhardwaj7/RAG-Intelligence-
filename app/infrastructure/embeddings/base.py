"""Embedding provider interface + shared usage record."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(slots=True)
class EmbeddingUsage:
    model: str
    input_tokens: int
    latency_ms: float
    estimated_cost_usd: float


@dataclass(slots=True)
class EmbeddingResult:
    vectors: list[list[float]]
    usage: EmbeddingUsage


class EmbeddingProvider(ABC):
    """All embedding backends implement this. Retrieval code never touches the
    OpenAI SDK directly."""

    model_name: str = "unknown"
    dimensions: int = 0

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> EmbeddingResult:
        """Embed a batch of document chunks (may internally re-batch)."""

    @abstractmethod
    async def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single query string."""

    @abstractmethod
    async def health_check(self) -> bool: ...
