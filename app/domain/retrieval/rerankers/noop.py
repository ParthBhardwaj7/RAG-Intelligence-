"""Truncating no-op reranker (fallback when reranking is disabled)."""

from __future__ import annotations

from app.domain.retrieval.base import RetrievedChunk
from app.domain.retrieval.rerankers.base import Reranker


class NoopReranker(Reranker):
    name = "noop"

    async def rerank(self, query: str, chunks: list[RetrievedChunk], *, top_n: int) -> list[RetrievedChunk]:
        return chunks[:top_n]
