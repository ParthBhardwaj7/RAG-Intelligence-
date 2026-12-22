"""Unit tests for Advanced Retrieval Capabilities (Part C):
- Cross-encoder reranking
- Query rewriting
- Multi-query expansion & RRF fusion
- Context compression
- Metadata filtering
"""

from __future__ import annotations

import pytest

from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.domain.retrieval.compressor import ContextCompressor
from app.domain.retrieval.query_transform import MultiQueryRetriever, QueryRewriter
from app.domain.retrieval.rerankers.cross_encoder import CrossEncoderReranker


class MockSimpleRetriever(Retriever):
    name = "mock"

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        # Filter by document_ids if provided
        filtered = self.chunks
        if request.document_ids:
            filtered = [c for c in filtered if c.document_id in request.document_ids]
        if request.section:
            filtered = [c for c in filtered if c.metadata.get("section") == request.section]
        return filtered[: request.top_k]


@pytest.fixture
def sample_chunks() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="chk_001",
            document_id="doc_fin",
            page_number=3,
            chunk_index=0,
            content="The company reported revenue of 4.2 billion dollars in fiscal 2025.",
            score=0.75,
            metadata={"section": "Financial Highlights", "category": "finance"},
        ),
        RetrievedChunk(
            chunk_id="chk_002",
            document_id="doc_fin",
            page_number=4,
            chunk_index=1,
            content="Cloud services generated 2.4 billion dollars, up 20 percent year-over-year.",
            score=0.82,
            metadata={"section": "Segment Analysis", "category": "finance"},
        ),
        RetrievedChunk(
            chunk_id="chk_003",
            document_id="doc_hr",
            page_number=1,
            chunk_index=0,
            content="The organization maintains an employee headcount of 4,500 people worldwide.",
            score=0.60,
            metadata={"section": "People and Culture", "category": "hr"},
        ),
    ]


class TestCrossEncoderReranker:
    async def test_cross_encoder_prioritizes_exact_match(self, sample_chunks):
        reranker = CrossEncoderReranker()
        query = "How much revenue did Cloud services generate?"
        # Original order has chk_001 first if we swap or sort
        reranked = await reranker.rerank(query, sample_chunks, top_n=2)
        assert len(reranked) == 2
        # Cloud chunk (chk_002) should be ranked first because of exact semantic overlap
        assert reranked[0].chunk_id == "chk_002"
        assert reranked[0].score > reranked[1].score


class TestQueryRewriter:
    async def test_rule_based_rewrite_strips_preamble(self):
        rewriter = QueryRewriter()
        q = "Can you tell me what the total revenue for 2025 was?"
        rewritten = await rewriter.rewrite(q)
        assert "can you tell me" not in rewritten.lower()
        assert "revenue" in rewritten.lower()


class TestMultiQueryRetriever:
    async def test_multi_query_expands_and_fuses_rrf(self, sample_chunks):
        base_retriever = MockSimpleRetriever(sample_chunks)
        multi = MultiQueryRetriever(base_retriever, query_count=3)
        request = RetrievalRequest(namespace="tenant_1", query="Total revenue and employee headcount", top_k=2)
        fused = await multi.retrieve(request)
        assert len(fused) <= 2
        assert all("fused_rrf_score" in c.metadata for c in fused)


class TestContextCompressor:
    def test_compresses_chunk_to_salient_sentences(self):
        long_content = (
            "The morning was bright and sunny. "
            "The company's net income for fiscal 2025 was 540 million dollars. "
            "Birds were singing outside the conference room window. "
            "Overall management was satisfied with the team's operational discipline."
        )
        chunk = RetrievedChunk(
            chunk_id="chk_long",
            document_id="doc_fin",
            page_number=6,
            chunk_index=2,
            content=long_content,
            score=0.9,
            metadata={},
        )
        compressor = ContextCompressor(min_sentence_overlap=0.1)
        compressed = compressor.compress_chunk("What was the net income in 2025?", chunk)
        # Should keep the net income sentence and drop irrelevant filler sentences
        assert "540 million dollars" in compressed.content
        assert "Birds were singing" not in compressed.content
        assert compressed.page_number == 6
        assert compressed.chunk_id == "chk_long"


class TestMetadataFiltering:
    async def test_filters_by_section(self, sample_chunks):
        retriever = MockSimpleRetriever(sample_chunks)
        req = RetrievalRequest(
            namespace="tenant_1",
            query="financial information",
            section="Segment Analysis",
            top_k=5,
        )
        results = await retriever.retrieve(req)
        assert len(results) == 1
        assert results[0].chunk_id == "chk_002"


class TestLLMBackedQueryTransforms:
    """LLMResult exposes `.text`; reading `.content` raised AttributeError that
    was swallowed, so the LLM rewrite/expansion paths silently never ran."""

    async def test_rewriter_returns_llm_output(self):
        from app.infrastructure.llm.fake_provider import FakeLLMProvider

        rewriter = QueryRewriter(FakeLLMProvider(responder='"aurora dynamics fiscal 2025 total revenue"'))
        rewritten = await rewriter.rewrite("so what did they make last year overall?")
        assert rewritten == "aurora dynamics fiscal 2025 total revenue"

    async def test_multi_query_uses_llm_variants(self, sample_chunks):
        from app.infrastructure.llm.fake_provider import FakeLLMProvider

        llm = FakeLLMProvider(responder="cloud segment revenue 2025\nheadcount employees total")
        multi = MultiQueryRetriever(MockSimpleRetriever(sample_chunks), llm=llm, query_count=3)
        queries = await multi.generate_queries("Total revenue and employee headcount")
        assert queries == [
            "Total revenue and employee headcount",
            "cloud segment revenue 2025",
            "headcount employees total",
        ]
