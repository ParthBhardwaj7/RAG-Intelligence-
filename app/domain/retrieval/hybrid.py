"""Hybrid retrieval: dense + keyword candidates fused with weighted Reciprocal
Rank Fusion, then (optionally) reranked upstream.

RRF is robust to incomparable score scales (cosine similarity vs BM25 scores):
each retriever contributes rank-based votes `weight / (rrf_k + rank)`.
"""

from __future__ import annotations

import asyncio

import structlog

from app.core.config import RetrievalSettings
from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever

logger = structlog.stdlib.get_logger("retrieval.hybrid")


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    *,
    k: int = 60,
    weights: list[float] | None = None,
) -> list[RetrievedChunk]:
    """Fuse ranked lists into one ranking. Ties keep the first-seen order.

    Chunks are keyed by (document_id, chunk_id) so the same chunk found by both
    retrievers accumulates votes.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    votes: dict[tuple[str, str], tuple[float, RetrievedChunk]] = {}
    for ranking, weight in zip(rankings, weights, strict=False):
        for rank, chunk in enumerate(ranking):
            key = (chunk.document_id, chunk.chunk_id)
            rrf_score = weight / (k + rank + 1)
            if key in votes:
                existing_score, existing_chunk = votes[key]
                votes[key] = (existing_score + rrf_score, existing_chunk)
            else:
                votes[key] = (rrf_score, chunk)
    fused = sorted(votes.values(), key=lambda pair: pair[0], reverse=True)
    results: list[RetrievedChunk] = []
    for score, chunk in fused:
        merged = RetrievedChunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            score=score,
            metadata={**chunk.metadata, "fused_score": round(score, 6)},
        )
        results.append(merged)
    return results


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(self, dense: Retriever, keyword: Retriever, settings: RetrievalSettings) -> None:
        self.dense = dense
        self.keyword = keyword
        self.settings = settings

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        fused, _stages = await self.collect(request)
        return fused

    async def collect(self, request: RetrievalRequest) -> tuple[list[RetrievedChunk], dict[str, list[RetrievedChunk]]]:
        """Same fusion as `retrieve`, plus the dense, keyword, and fused lists."""
        leg_top_k = max(request.top_k, self.settings.rerank_candidate_count)
        dense_task = self.dense.retrieve(
            RetrievalRequest(
                namespace=request.namespace,
                query=request.query,
                top_k=leg_top_k,
                document_ids=request.document_ids,
                min_similarity=request.min_similarity,
                embedding_model=getattr(request, "embedding_model", None),
            )
        )
        keyword_task = self.keyword.retrieve(
            RetrievalRequest(
                namespace=request.namespace,
                query=request.query,
                top_k=leg_top_k,
                document_ids=request.document_ids,
            )
        )
        dense_hits, keyword_hits = await asyncio.gather(dense_task, keyword_task, return_exceptions=True)
        if isinstance(dense_hits, BaseException):
            logger.error("hybrid_dense_leg_failed", error=dense_hits.__class__.__name__)
            dense_hits = []
        if isinstance(keyword_hits, BaseException):
            # Keyword failure degrades gracefully to dense-only.
            logger.warning("hybrid_keyword_leg_failed", error=keyword_hits.__class__.__name__)
            keyword_hits = []

        fused = reciprocal_rank_fusion(
            [dense_hits, keyword_hits],
            k=self.settings.rrf_k,
            weights=[self.settings.dense_weight, self.settings.keyword_weight],
        )
        limited = fused[: request.top_k]
        return limited, {"dense": dense_hits, "keyword": keyword_hits, "fused": limited}
