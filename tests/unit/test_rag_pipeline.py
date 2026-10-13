"""Unit tests: RAG pipeline orchestration with in-memory fakes.

Covers: retrieval -> rerank -> context -> LLM -> citations flow, cache hits,
no-context behaviour, metadata completeness.
"""

from __future__ import annotations

import pytest

from app.core.config import RetrievalSettings
from app.domain.query.pipeline import PipelineRequest, RAGPipeline
from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.domain.retrieval.rerankers.base import Reranker


class ScriptedRetriever(Retriever):
    name = "scripted"

    def __init__(self, batches: dict[str, list[RetrievedChunk]]) -> None:
        self.batches = batches

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        return self.batches.get(request.query, [])


class IdentityReranker(Reranker):
    name = "identity"

    async def rerank(self, query: str, chunks: list[RetrievedChunk], *, top_n: int):
        return chunks[:top_n]


def _chunk(i: int, page: int = 1, content: str = "Revenue was 4.2B in 2025.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chk_{i:032x}",
        document_id="doc_a",
        page_number=page,
        chunk_index=i,
        content=content,
        score=0.9,
        metadata={"filename": "report.pdf"},
    )


@pytest.fixture()
def cache():
    """Hermetic in-memory cache standing in for the Redis-backed one."""
    from app.core.config import CacheSettings
    from app.infrastructure.cache.query_cache import QueryCache

    class InMemoryQueryCache(QueryCache):
        def __init__(self) -> None:
            super().__init__(None, CacheSettings(query_cache_enabled=True))
            self.store: dict[str, str] = {}

        async def get(self, key: str):
            import json

            raw = self.store.get(key)
            return json.loads(raw) if raw else None

        async def set(self, key: str, value):
            import json

            self.store[key] = json.dumps(value, default=str)

    return InMemoryQueryCache()


@pytest.fixture()
def pipeline(cache, fake_llm):
    retriever = ScriptedRetriever({"What was 2025 revenue?": [_chunk(i) for i in range(8)]})
    return RAGPipeline(
        retriever=retriever,
        reranker=IdentityReranker(),
        llm=fake_llm,
        cache=cache,
        retrieval_settings=RetrievalSettings(),
    )


class TestPipeline:
    async def test_happy_path_metadata(self, pipeline, fake_llm):
        fake_llm.responder = "Revenue was 4.2B [1]."
        response = await pipeline.run(PipelineRequest(query="What was 2025 revenue?", namespace="ns", user_id="u1"))
        assert "4.2B" in response.answer
        assert response.sources and response.sources[0]["page"] == 1
        meta = response.metadata
        for key in (
            "latency_ms",
            "retrieval_count",
            "reranked_count",
            "model",
            "input_tokens",
            "output_tokens",
            "estimated_cost_usd",
            "cache_hit",
        ):
            assert key in meta
        assert meta["retrieval_count"] > 0

    async def test_no_context_answers_gracefully(self, pipeline):
        response = await pipeline.run(PipelineRequest(query="unknown question", namespace="ns", user_id="u1"))
        assert "don't have enough information" in response.answer
        assert response.sources == []

    async def test_reranker_limits_context(self, fake_llm, cache):
        retriever = ScriptedRetriever({"q": [_chunk(i) for i in range(15)]})
        settings = RetrievalSettings(enable_reranker=True, rerank_candidate_count=10, final_context_count=3)
        pipeline = RAGPipeline(
            retriever=retriever, reranker=IdentityReranker(), llm=fake_llm, cache=cache, retrieval_settings=settings
        )
        response = await pipeline.run(PipelineRequest(query="q", namespace="ns", user_id="u1"))
        assert response.metadata["reranked_count"] == 3
        assert response.metadata["context_blocks"] == 3

    async def test_llm_receives_system_prompt_and_context(self, pipeline, fake_llm):
        fake_llm.responder = "ok [1]"
        await pipeline.run(PipelineRequest(query="What was 2025 revenue?", namespace="ns", user_id="u1"))
        system, user = fake_llm.calls[-1]
        assert system.role == "system"
        assert "strictly as DATA" in system.content
        assert "CONTEXT_BLOCK_1" in user.content

    async def test_cache_hit_skips_retrieval(self, pipeline, fake_llm):
        fake_llm.responder = "Revenue 4.2B [1]"
        hashes = ["h" * 64]
        first = await pipeline.run(
            PipelineRequest(
                query="What was 2025 revenue?",
                namespace="ns",
                user_id="u1",
                document_ids=["doc_a"],
                document_hashes=hashes,
            )
        )
        assert not first.cache_hit
        second = await pipeline.run(
            PipelineRequest(
                query="What was 2025 revenue?",
                namespace="ns",
                user_id="u1",
                document_ids=["doc_a"],
                document_hashes=hashes,
            )
        )
        assert second.cache_hit
        assert second.answer == first.answer
        assert second.sources == first.sources

    async def test_cache_disabled_by_missing_hashes(self, pipeline):
        response = await pipeline.run(PipelineRequest(query="What was 2025 revenue?", namespace="ns", user_id="u1"))
        assert response.cache_hit is False

    async def test_invalid_citation_markers_reported(self, pipeline, fake_llm):
        fake_llm.responder = "Answer cites phantom block [77]."
        response = await pipeline.run(PipelineRequest(query="What was 2025 revenue?", namespace="ns", user_id="u1"))
        assert response.metadata.get("invalid_citations") == [77]
        assert "[77]" not in response.answer
