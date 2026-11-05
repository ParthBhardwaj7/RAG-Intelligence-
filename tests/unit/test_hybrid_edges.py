"""Hybrid retrieval edges that the happy-path tests do not cover."""

from __future__ import annotations

from app.core.config import RetrievalSettings
from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.domain.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from app.domain.retrieval.keyword import KeywordRetriever


def _chunk(chunk_id: str, content: str = "revenue was 4.2 billion") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="doc_a",
        page_number=1,
        chunk_index=0,
        content=content,
    )


def test_rrf_keeps_the_only_non_empty_side():
    solo = _chunk("chk_keyword")
    fused = reciprocal_rank_fusion([[], [solo]], weights=[1.0, 1.0])
    assert [item.chunk_id for item in fused] == ["chk_keyword"]
    assert fused[0].metadata["fused_score"] > 0


class _BoomRetriever(Retriever):
    name = "dense"

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        del request
        raise RuntimeError("chroma down")


class _KeywordStandIn(Retriever):
    name = "keyword"

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        del request
        return [_chunk("chk_keyword")]


async def test_dense_failure_degrades_to_keyword_results():
    hybrid = HybridRetriever(_BoomRetriever(), _KeywordStandIn(), RetrievalSettings())
    hits = await hybrid.retrieve(RetrievalRequest(namespace="tenant", query="revenue", top_k=5, document_ids=["doc_a"]))
    assert [hit.chunk_id for hit in hits] == ["chk_keyword"]


async def test_keyword_retriever_on_zero_chunks_returns_empty():
    async def _empty(document_ids: list[str]) -> list:
        del document_ids
        return []

    retriever = KeywordRetriever(_empty)
    hits = await retriever.retrieve(RetrievalRequest(namespace="tenant", query="revenue", document_ids=["doc_a"]))
    assert hits == []
