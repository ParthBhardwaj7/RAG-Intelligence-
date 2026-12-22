"""Query rewriting and multi-query retrieval expansion.

1. QueryRewriter: resolves ambiguities, relative dates, and coreferences into
   standalone keyword-dense queries.
2. MultiQueryGenerator: generates alternative perspectives/formulations of a query
   to maximize recall for complex questions, fusing results with Reciprocal Rank Fusion.
"""

from __future__ import annotations

import re

import structlog

from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.infrastructure.llm.base import LLMMessage, LLMProvider

logger = structlog.stdlib.get_logger("retrieval.query_transform")

_WORD_RE = re.compile(r"\w+")


class QueryRewriter:
    """Rewrites conversational or ambiguous queries into search-focused queries."""

    def __init__(self, llm: LLMProvider | None = None) -> None:
        self.llm = llm

    async def rewrite(self, query: str, context: str | None = None) -> str:
        """Rewrite input query into a self-contained search query."""
        cleaned = query.strip()
        if not cleaned or len(cleaned.split()) <= 2:
            return cleaned

        if self.llm is None or getattr(self.llm, "model_name", "") == "deterministic":
            # Fast rule-based heuristics when no external LLM is configured
            # Strip conversational preamble
            preambles = [
                "can you tell me",
                "could you please explain",
                "i would like to know",
                "what can you tell me about",
                "please find information regarding",
                "tell me about",
            ]
            lower = cleaned.lower()
            for p in preambles:
                if lower.startswith(p):
                    cleaned = cleaned[len(p) :].strip(" ?:.,")
                    break
            return cleaned

        prompt = (
            "You are a search query optimizer. Given the user query, produce a concise, "
            "keyword-rich search query that will maximize retrieval recall. "
            "Return ONLY the rewritten query without quotes, explanations, or formatting.\n\n"
            f"User query: {query}"
        )
        try:
            resp = await self.llm.generate([LLMMessage(role="user", content=prompt)], max_tokens=60, temperature=0.0)
            rewritten = resp.text.strip().strip('"').strip("'")
            if rewritten:
                return rewritten
        except Exception as exc:
            logger.warning("query_rewrite_failed", error=str(exc))

        return cleaned


class MultiQueryRetriever(Retriever):
    """Generates multiple search queries and fuses their retrieved chunks with RRF."""

    name = "multi_query"

    def __init__(
        self,
        base_retriever: Retriever,
        llm: LLMProvider | None = None,
        query_count: int = 3,
        rrf_k: int = 60,
    ) -> None:
        self.base_retriever = base_retriever
        self.llm = llm
        self.query_count = query_count
        self.rrf_k = rrf_k

    async def generate_queries(self, original_query: str) -> list[str]:
        """Generate alternative formulations for the query."""
        queries = [original_query]

        if self.llm is not None and getattr(self.llm, "model_name", "") != "deterministic":
            prompt = (
                f"Generate {self.query_count - 1} diverse alternative search queries for retrieving relevant "
                f"documents to answer this question: '{original_query}'.\n"
                "Provide one query per line, without numbering or bullets."
            )
            try:
                resp = await self.llm.generate(
                    [LLMMessage(role="user", content=prompt)], max_tokens=150, temperature=0.3
                )
                lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
                queries.extend(lines[: self.query_count - 1])
            except Exception as exc:
                logger.warning("multi_query_generation_failed", error=str(exc))

        if len(queries) < self.query_count:
            # Fallback deterministic query variations
            words = _WORD_RE.findall(original_query)
            if len(words) > 3:
                # Variant 1: key content words
                keywords = [w for w in words if len(w) > 3]
                if keywords:
                    queries.append(" ".join(keywords))
                # Variant 2: question topic phrase
                queries.append(f"{original_query} details and facts")

        return list(dict.fromkeys(queries))[: self.query_count]

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        sub_queries = await self.generate_queries(request.query)

        # Retrieve candidates for each query variant
        all_rankings: list[list[RetrievedChunk]] = []
        for q in sub_queries:
            sub_request = RetrievalRequest(
                namespace=request.namespace,
                query=q,
                top_k=request.top_k,
                document_ids=request.document_ids,
                min_similarity=request.min_similarity,
            )
            candidates = await self.base_retriever.retrieve(sub_request)
            all_rankings.append(candidates)

        # Reciprocal Rank Fusion (RRF) across all query runs
        rrf_scores: dict[str, float] = {}
        chunk_map: dict[str, RetrievedChunk] = {}

        for ranking in all_rankings:
            for rank, chunk in enumerate(ranking, start=1):
                chunk_map[chunk.chunk_id] = chunk
                rrf_scores[chunk.chunk_id] = rrf_scores.get(chunk.chunk_id, 0.0) + (1.0 / (self.rrf_k + rank))

        # Sort by fused RRF score
        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        results: list[RetrievedChunk] = []
        for cid in sorted_chunk_ids[: request.top_k]:
            orig = chunk_map[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=orig.chunk_id,
                    document_id=orig.document_id,
                    page_number=orig.page_number,
                    chunk_index=orig.chunk_index,
                    content=orig.content,
                    score=round(rrf_scores[cid], 5),
                    metadata={**orig.metadata, "fused_rrf_score": rrf_scores[cid]},
                )
            )

        return results
