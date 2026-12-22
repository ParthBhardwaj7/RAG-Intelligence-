"""The RAG pipeline: query -> cache -> embed -> retrieve -> rerank -> context ->
prompt -> LLM -> citation validation -> response.

Domain-level orchestration. It depends only on interfaces (retriever, reranker,
LLM provider, cache, tracer) — never on FastAPI, SQLAlchemy, or vendor SDKs.
Latency, token usage, and cost are captured here and surfaced in metadata.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import structlog

from app.core.config import RetrievalSettings
from app.domain.query.citations import CitationResult, extract_citations, strip_unresolved_markers
from app.domain.query.prompts import build_context, system_prompt
from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.domain.retrieval.rerankers.base import Reranker
from app.infrastructure.cache.query_cache import QueryCache
from app.infrastructure.llm.base import LLMMessage, LLMProvider
from app.infrastructure.observability.metrics import (
    CACHE_HITS,
    CACHE_MISSES,
    RERANK_LATENCY,
    RETRIEVAL_LATENCY,
)
from app.infrastructure.observability.tracing import LangfuseTrace, _NoopTrace

logger = structlog.stdlib.get_logger("rag.pipeline")


@dataclass(slots=True)
class PipelineRequest:
    query: str
    namespace: str  # tenant (user uuid hex)
    user_id: str  # public user id for cache namespacing
    top_k: int = 10
    document_ids: list[str] | None = None
    document_hashes: list[str] | None = None  # for cache versioning
    min_similarity: float = 0.0
    strategy: str | None = None
    rerank: bool | None = None
    embedding_model: str = ""
    include_debug: bool = False
    collection_override: str | None = None
    llm_model: str | None = None


@dataclass(slots=True)
class PipelineResponse:
    answer: str
    sources: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)
    citations: CitationResult | None = None
    cache_hit: bool = False
    trace_id: str | None = None
    stages: dict[str, list[dict[str, Any]]] | None = None
    debug: dict[str, Any] | None = None


class RAGPipeline:
    def __init__(
        self,
        *,
        retriever: Retriever,
        reranker: Reranker,
        llm: LLMProvider,
        cache: QueryCache,
        retrieval_settings: RetrievalSettings,
        max_context_chars: int = 12000,
        retrievers: dict[str, Retriever] | None = None,
        embedding_model: str = "",
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.cache = cache
        self.settings = retrieval_settings
        self.max_context_chars = max_context_chars
        self.retrievers = retrievers or {}
        self.embedding_model = embedding_model

    async def run(
        self, request: PipelineRequest, *, trace: LangfuseTrace | _NoopTrace | None = None
    ) -> PipelineResponse:
        started = time.perf_counter()
        top_k = min(request.top_k, self.settings.max_top_k) if request.top_k else self.settings.default_top_k
        strategy = request.strategy or self.settings.strategy
        enable_rerank = self.settings.enable_reranker if request.rerank is None else request.rerank
        effective = self.settings.model_copy(update={"strategy": strategy, "enable_reranker": enable_rerank})
        retriever = self.retrievers.get(strategy, self.retriever)
        effective_llm = self.llm
        if request.llm_model in ("offline", "fake"):
            from app.infrastructure.llm.fake_provider import FakeLLMProvider

            effective_llm = FakeLLMProvider()

        # ---- 1. Cache lookup -------------------------------------------------
        cache_key = None
        eval_hooks_on = os.getenv("EVAL_HOOKS_ENABLED", "").lower() in ("true", "1")
        is_eval_request = eval_hooks_on and bool(
            getattr(request, "collection_override", None)
            or getattr(request, "llm_model", None)
            or getattr(request, "include_debug", False)
            or getattr(request, "embedding_model", None)
            or getattr(request, "chunk_strategy", None)
            or getattr(request, "prompt_version", None)
        )
        if request.document_hashes is not None and not is_eval_request:
            cache_key = self.cache.build_key(
                user_id=request.user_id,
                query=request.query,
                document_ids=request.document_ids or [],
                document_hashes=request.document_hashes,
                retrieval=effective,
                model=effective_llm.model_name,
                embedding_model=request.embedding_model or self.embedding_model,
            )
            cached = await self.cache.get(cache_key)
            if cached is not None:
                CACHE_HITS.inc()
                total_ms = (time.perf_counter() - started) * 1000
                cached.setdefault("metadata", {})
                cached["metadata"]["cache_hit"] = True
                cached["metadata"]["latency_ms"] = round(total_ms, 2)
                if trace:
                    trace.observation("cache_check").update(output="hit").end()
                    trace.finish(metadata={"cache_hit": True}, output=cached.get("answer"))
                return PipelineResponse(
                    answer=cached.get("answer", ""),
                    sources=cached.get("sources", []),
                    metadata=cached["metadata"],
                    cache_hit=True,
                    trace_id=trace.trace_id if trace else None,
                )
        CACHE_MISSES.inc()
        if trace:
            with trace.observation("cache_check") as span:
                span.update(output="miss")

        # ---- 2. Retrieval ----------------------------------------------------
        retrieval_started = time.perf_counter()
        eval_hooks_on = os.getenv("EVAL_HOOKS_ENABLED", "").lower() in ("true", "1")
        target_namespace = (request.collection_override if eval_hooks_on else None) or request.namespace
        retrieval_request = RetrievalRequest(
            namespace=target_namespace,
            query=request.query,
            top_k=self.settings.candidate_multiplier * top_k if enable_rerank else top_k,
            document_ids=request.document_ids,
            min_similarity=request.min_similarity or self.settings.min_similarity,
            embedding_model=request.embedding_model or "",
        )
        stages = await self._retrieve(retriever, retrieval_request)
        candidates = stages.pop("_selected")
        eval_hooks_on = os.getenv("EVAL_HOOKS_ENABLED", "").lower() in ("true", "1")
        full_debug = eval_hooks_on and getattr(request, "include_debug", False)
        stages["candidates"] = [_chunk_view(c, full_snippet=full_debug) for c in candidates]
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000
        RETRIEVAL_LATENCY.labels(strategy=getattr(retriever, "name", strategy)).observe(retrieval_ms / 1000)
        if trace:
            with trace.observation("retrieval") as span:
                span.update(
                    metadata={
                        "strategy": getattr(retriever, "name", strategy),
                        "candidate_count": len(candidates),
                        "latency_ms": round(retrieval_ms, 2),
                        "document_ids": request.document_ids,
                        "scores": [round(c.score, 4) for c in candidates[:20]],
                    }
                )

        # ---- 3. Reranking ----------------------------------------------------
        reranked: list[RetrievedChunk] = candidates
        rerank_ms = 0.0
        if enable_rerank and candidates:
            rerank_started = time.perf_counter()
            reranked = await self.reranker.rerank(
                request.query,
                candidates[: self.settings.rerank_candidate_count],
                top_n=self.settings.final_context_count,
            )
            rerank_ms = (time.perf_counter() - rerank_started) * 1000
            RERANK_LATENCY.observe(rerank_ms / 1000)
            if trace:
                with trace.observation("reranking") as span:
                    span.update(
                        metadata={
                            "reranker": self.reranker.name,
                            "candidate_count": min(len(candidates), self.settings.rerank_candidate_count),
                            "final_count": len(reranked),
                            "latency_ms": round(rerank_ms, 2),
                        }
                    )

        # ---- 4. Context + prompt construction --------------------------------
        if not reranked:
            no_context_answer = "I don't have enough information in the provided documents to answer this."
            total_ms = (time.perf_counter() - started) * 1000
            return PipelineResponse(
                answer=no_context_answer,
                sources=[],
                metadata=self._metadata(
                    total_ms,
                    retrieval_ms,
                    rerank_ms,
                    0,
                    0,
                    self.llm.model_name,
                    input_tokens=0,
                    output_tokens=0,
                    cost=0.0,
                    cache_hit=False,
                ),
                trace_id=trace.trace_id if trace else None,
            )

        built = build_context(request.query, reranked, max_context_chars=self.max_context_chars)
        if trace:
            with trace.observation("prompt_construction") as span:
                span.update(
                    metadata={
                        "context_blocks": len(built.used_chunks),
                        "context_chars": built.total_chars,
                        "dropped_by_budget": built.dropped_chunks,
                    }
                )

        # ---- 5. LLM generation ----------------------------------------------
        llm_messages = [
            LLMMessage(
                role="system",
                content=system_prompt(),
            ),
            LLMMessage(
                role="user",
                content=(
                    f"Question: {request.query.strip()}\n\nContext blocks:\n\n{built.context_text}"
                    "\n\nAnswer the question using only the context blocks above. Cite blocks as [n]."
                ),
            ),
        ]
        with trace.observation("llm_generation", as_type="generation") if trace else _noop_cm() as gen_span:
            result = await effective_llm.generate(llm_messages, temperature=0.1)
            if trace:
                gen_span.update(
                    model=effective_llm.model_name,
                    input=result.text,
                    usage_details={"input": result.usage.input_tokens, "output": result.usage.output_tokens},
                    cost_details={"total": result.usage.estimated_cost_usd},
                    metadata={"latency_ms": round(result.usage.latency_ms, 2)},
                )

        # ---- 6. Citation validation -----------------------------------------
        citation_result = extract_citations(result.text, built.used_chunks)
        raw_grounded = citation_result.grounded_answer if citation_result.grounded_answer else result.text
        answer = strip_unresolved_markers(raw_grounded, len(built.used_chunks))
        total_ms = (time.perf_counter() - started) * 1000

        ret_sources = [c.to_dict() for c in citation_result.sources]
        if not ret_sources and eval_hooks_on:
            ret_sources = [_chunk_view(c, full_snippet=True) for c in built.used_chunks]

        debug_payload = None
        if eval_hooks_on and getattr(request, "include_debug", False):
            debug_payload = {
                "retrieved_chunks": [_chunk_view(c, full_snippet=True) for c in built.used_chunks],
                "candidates": stages.get("candidates", []) if stages else [],
                "stage_timings_ms": {
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
            }

        response = PipelineResponse(
            answer=answer,
            sources=ret_sources,
            metadata=self._metadata(
                total_ms,
                retrieval_ms,
                rerank_ms,
                len(candidates),
                len(reranked),
                effective_llm.model_name,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                cost=result.usage.estimated_cost_usd,
                cache_hit=False,
                no_citations=citation_result.no_citations_found,
                invalid_citations=citation_result.invalid_block_numbers,
                context_blocks=len(built.used_chunks),
            ),
            citations=citation_result,
            trace_id=trace.trace_id if trace else None,
            stages=dict(stages) if stages else None,
            debug=debug_payload,
        )

        # ---- 7. Persist to cache --------------------------------------------
        if cache_key is not None and not is_eval_request:
            await self.cache.set(
                cache_key,
                {"answer": response.answer, "sources": response.sources, "metadata": response.metadata},
            )

        if trace:
            trace.finish(metadata=response.metadata, output=answer)

        logger.info(
            "rag_pipeline_complete",
            latency_ms=round(total_ms, 2),
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
            candidates=len(candidates),
            context_blocks=len(built.used_chunks),
            model=effective_llm.model_name,
            cache_hit=False,
        )
        return response

    @staticmethod
    def _metadata(
        total_ms: float,
        retrieval_ms: float,
        rerank_ms: float,
        retrieval_count: int,
        reranked_count: int,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        cache_hit: bool,
        **extra: Any,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "latency_ms": round(total_ms, 2),
            "retrieval_ms": round(retrieval_ms, 2),
            "rerank_ms": round(rerank_ms, 2),
            "retrieval_count": retrieval_count,
            "reranked_count": reranked_count,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": round(cost, 6),
            "cache_hit": cache_hit,
        }
        meta.update(extra)
        return meta

    async def inspect(self, request: PipelineRequest) -> PipelineResponse:
        """Run retrieval, fusion, and rerank without generation or caching.

        Uses the same retriever implementations as `run`.
        """
        started = time.perf_counter()
        top_k = min(request.top_k, self.settings.max_top_k) if request.top_k else self.settings.default_top_k
        strategy = request.strategy or self.settings.strategy
        enable_rerank = self.settings.enable_reranker if request.rerank is None else request.rerank
        retriever = self.retrievers.get(strategy, self.retriever)
        retrieval_request = RetrievalRequest(
            namespace=request.namespace,
            query=request.query,
            top_k=self.settings.candidate_multiplier * top_k if enable_rerank else top_k,
            document_ids=request.document_ids,
            min_similarity=request.min_similarity or self.settings.min_similarity,
        )
        stages = await self._retrieve(retriever, retrieval_request)
        candidates = stages.pop("_selected")
        reranked = candidates
        if enable_rerank and candidates:
            reranked = await self.reranker.rerank(
                request.query,
                candidates[: self.settings.rerank_candidate_count],
                top_n=self.settings.final_context_count,
            )
        stages["reranked"] = [_chunk_view(chunk) for chunk in reranked]
        if reranked:
            built = build_context(request.query, reranked, max_context_chars=self.max_context_chars)
            stages["context"] = [_chunk_view(chunk) for chunk in built.used_chunks]
        else:
            stages["context"] = []
        elapsed = (time.perf_counter() - started) * 1000
        return PipelineResponse(
            answer="",
            sources=[],
            metadata=self._metadata(
                elapsed,
                elapsed,
                0.0,
                len(candidates),
                len(reranked),
                self.llm.model_name,
                input_tokens=0,
                output_tokens=0,
                cost=0.0,
                cache_hit=False,
                strategy=strategy,
                rerank=enable_rerank,
                embedding_model=self.embedding_model,
            ),
            stages=stages,
        )

    async def _retrieve(self, retriever: Retriever, request: RetrievalRequest) -> dict[str, Any]:
        if hasattr(retriever, "collect"):
            selected, legs = await retriever.collect(request)  # type: ignore[attr-defined]
            payload: dict[str, Any] = {name: [_chunk_view(chunk) for chunk in chunks] for name, chunks in legs.items()}
            payload["_selected"] = selected
            return payload
        selected = await retriever.retrieve(request)
        name = getattr(retriever, "name", "retrieval")
        return {name: [_chunk_view(chunk) for chunk in selected], "_selected": selected}


def _chunk_view(chunk: RetrievedChunk, full_snippet: bool = False) -> dict[str, Any]:
    text = chunk.content or ""
    if full_snippet:
        return {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "page": chunk.page_number,
            "filename": chunk.metadata.get("filename", "") if chunk.metadata else "",
            "chunk_index": chunk.chunk_index,
            "score": round(float(chunk.score), 6),
            "snippet": text,
            "content": text,
            "fused_score": chunk.metadata.get("fused_score"),
        }
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "page": chunk.page_number,
        "chunk_index": chunk.chunk_index,
        "score": round(float(chunk.score), 6),
        "snippet": text[:400],
        "fused_score": chunk.metadata.get("fused_score"),
    }


class _noop_cm:
    """Async-safe no-op context manager used when tracing is disabled."""

    def __enter__(self) -> _NoopTrace:
        return _NoopTrace()

    def __exit__(self, *exc: object) -> None:
        return None

    def update(self, **kwargs: object) -> None:
        return None
