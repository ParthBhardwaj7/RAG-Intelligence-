"""Reranker interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from app.domain.retrieval.base import RetrievedChunk


class Reranker(ABC):
    """Reorders retrieved candidates by query relevance, trimming to the final
    context size. Implementations must never invent new chunks."""

    name: str = "base"

    @abstractmethod
    async def rerank(self, query: str, chunks: list[RetrievedChunk], *, top_n: int) -> list[RetrievedChunk]:
        """Return at most `top_n` chunks, best-first."""
