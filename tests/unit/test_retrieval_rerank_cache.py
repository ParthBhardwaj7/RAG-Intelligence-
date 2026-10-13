"""Unit tests: retrieval fusion, reranker parsing/degradation, deterministic
embeddings, cache keys, rate limiter fallback."""

from __future__ import annotations

from app.core.config import CacheSettings, RateLimitSettings, RetrievalSettings
from app.domain.retrieval.base import RetrievedChunk
from app.domain.retrieval.hybrid import reciprocal_rank_fusion
from app.domain.retrieval.rerankers.llm_reranker import LLMReranker
from app.domain.retrieval.rerankers.noop import NoopReranker


def _chunk(i: int, doc: str = "doc_a", content: str = "text") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chk_{i}", document_id=doc, page_number=1, chunk_index=i, content=content, score=0.5
    )


class TestRRF:
    def test_overlapping_chunks_rank_first(self):
        a = [_chunk(1), _chunk(2), _chunk(3)]
        b = [_chunk(2), _chunk(1), _chunk(4)]
        fused = reciprocal_rank_fusion([a, b], k=60)
        top_two = {c.chunk_id for c in fused[:2]}
        assert top_two == {"chk_1", "chk_2"}

    def test_weights(self):
        a = [_chunk(1), _chunk(2)]
        b = [_chunk(3)]
        fused = reciprocal_rank_fusion([a, b], k=60, weights=[1.0, 10.0])
        assert fused[0].chunk_id == "chk_3"

    def test_fusion_preserves_metadata(self):
        c = _chunk(1, content="hello")
        c.metadata["filename"] = "f.pdf"
        fused = reciprocal_rank_fusion([[c]], k=60)
        assert fused[0].metadata["filename"] == "f.pdf"
        assert "fused_score" in fused[0].metadata

    def test_empty_lists(self):
        assert reciprocal_rank_fusion([], k=60) == []
        assert reciprocal_rank_fusion([[], []], k=60) == []


class TestNoopReranker:
    async def test_truncates(self):
        chunks = [_chunk(i) for i in range(10)]
        result = await NoopReranker().rerank("q", chunks, top_n=3)
        assert len(result) == 3
        assert result == chunks[:3]


class TestLLMReranker:
    def _reranker_with(self, reply: str):
        from app.infrastructure.llm.fake_provider import FakeLLMProvider

        return LLMReranker(FakeLLMProvider(responder=reply))

    async def test_reorders_by_llm_scores(self):
        reranker = self._reranker_with("[2, 9, 5]")
        chunks = [_chunk(1), _chunk(2), _chunk(3)]
        result = await reranker.rerank("q", chunks, top_n=2)
        assert [c.chunk_id for c in result] == ["chk_2", "chk_3"]

    async def test_malformed_reply_degrades_to_input_order(self):
        reranker = self._reranker_with("I cannot answer that in JSON")
        chunks = [_chunk(1), _chunk(2), _chunk(3)]
        result = await reranker.rerank("q", chunks, top_n=2)
        assert [c.chunk_id for c in result] == ["chk_1", "chk_2"]

    async def test_wrong_length_reply_degrades(self):
        reranker = self._reranker_with("[1, 2]")
        chunks = [_chunk(1), _chunk(2), _chunk(3)]
        result = await reranker.rerank("q", chunks, top_n=3)
        assert len(result) == 3  # neutral ordering kept, nothing lost

    async def test_scores_clamped(self):
        reranker = self._reranker_with("[99, -5, 5]")
        chunks = [_chunk(1), _chunk(2), _chunk(3)]
        result = await reranker.rerank("q", chunks, top_n=3)
        assert result[0].chunk_id == "chk_1"  # 99 clamps to 10, still top

    async def test_empty_input(self):
        reranker = self._reranker_with("[]")
        assert await reranker.rerank("q", [], top_n=5) == []


class TestDeterministicEmbeddings:
    async def test_deterministic_and_normalised(self):
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )

        provider = DeterministicEmbeddingProvider(dimensions=256)
        r1 = await provider.embed_query("the eiffel tower is in paris")
        r2 = await provider.embed_query("the eiffel tower is in paris")
        assert r1.vectors[0] == r2.vectors[0]
        norm = sum(v * v for v in r1.vectors[0]) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    async def test_lexical_overlap_ranks_higher(self):
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )

        provider = DeterministicEmbeddingProvider(dimensions=256)
        query = await provider.embed_query("photosynthesis converts sunlight into glucose")
        related = await provider.embed_documents(
            ["Photosynthesis converts sunlight, water and CO2 into glucose and oxygen."]
        )
        unrelated = await provider.embed_documents(
            ["Quarterly revenue grew across all business segments this fiscal year."]
        )

        def dot(a, b):
            return sum(x * y for x, y in zip(a, b, strict=False))

        assert dot(query.vectors[0], related.vectors[0]) > dot(query.vectors[0], unrelated.vectors[0])

    async def test_usage_recorded(self):
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )

        provider = DeterministicEmbeddingProvider()
        result = await provider.embed_documents(["hello world " * 100])
        assert result.usage.input_tokens > 0
        assert result.usage.estimated_cost_usd == 0.0


class TestCacheKey:
    def test_key_changes_with_document_state(self):
        from app.infrastructure.cache.query_cache import QueryCache

        cache = QueryCache(None, CacheSettings())
        base = {
            "user_id": "u1",
            "query": "What was revenue?",
            "document_ids": ["doc_a"],
            "document_hashes": ["h1"],
            "retrieval": RetrievalSettings(),
            "model": "gpt-4o-mini",
        }
        k1 = cache.build_key(**base)
        k2 = cache.build_key(**{**base, "document_hashes": ["h2"]})
        k3 = cache.build_key(**{**base, "query": "Different question"})
        k4 = cache.build_key(**{**base, "model": "gpt-4o"})
        k5 = cache.build_key(**{**base, "user_id": "u2"})
        assert len({k1, k2, k3, k4, k5}) == 5

    def test_version_bump_invalidates(self):
        from app.infrastructure.cache.query_cache import QueryCache

        cache = QueryCache(None, CacheSettings(cache_version="v1"))
        cache2 = QueryCache(None, CacheSettings(cache_version="v2"))
        args = {
            "user_id": "u1",
            "query": "q",
            "document_ids": [],
            "document_hashes": [],
            "retrieval": RetrievalSettings(),
            "model": "m",
        }
        assert cache.build_key(**args) != cache2.build_key(**args)


class TestRateLimiterMemory:
    async def test_blocks_after_limit(self):
        from app.infrastructure.ratelimit import RateLimiter

        limiter = RateLimiter(None, RateLimitSettings(enabled=True, burst_multiplier=1))
        results = [await limiter.check(key="k", limit_per_minute=2) for _ in range(4)]
        assert [r[0] for r in results] == [True, True, False, False]

    async def test_disabled_always_allows(self):
        from app.infrastructure.ratelimit import RateLimiter

        limiter = RateLimiter(None, RateLimitSettings(enabled=False))
        for _ in range(10):
            allowed, _, _ = await limiter.check(key="k", limit_per_minute=1)
            assert allowed


class TestRetrievalSettingsDefaults:
    def test_pipeline_configuration_sane(self):
        s = RetrievalSettings()
        assert s.rerank_candidate_count > s.final_context_count
        assert 0 < s.dense_weight < 1 and 0 < s.keyword_weight < 1
