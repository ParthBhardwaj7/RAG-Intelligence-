"""Query application service: authorization, cache-key material, pipeline
execution, and query recording."""

from __future__ import annotations

import time
import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.domain.query.pipeline import PipelineRequest, PipelineResponse, RAGPipeline
from app.infrastructure.cache.query_cache import QueryCache
from app.infrastructure.database.models import DocumentStatus
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.query_repository import QueryRepository
from app.infrastructure.observability.tracing import LangfuseTracer, _NoopTracer

logger = structlog.stdlib.get_logger("query.service")


class QueryService:
    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        pipeline: RAGPipeline,
        cache: QueryCache,
        tracer: LangfuseTracer | _NoopTracer,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.pipeline = pipeline
        self.cache = cache
        self.tracer = tracer
        self.settings = settings

    async def ask(
        self,
        *,
        user_id: uuid.UUID,
        query: str,
        document_ids: list[str] | None,
        top_k: int | None,
        request_id: str | None = None,
    ) -> PipelineResponse:
        started = time.perf_counter()
        # ---- Authorization: every requested document must belong to the user,
        # and only READY documents are queryable. For 'search all' queries the
        # user's full READY-document set feeds the cache key.
        hashes: list[str] = []
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            if document_ids:
                for doc_id in document_ids:
                    raw = doc_id.removeprefix("doc_")
                    try:
                        doc_uuid = uuid.UUID(hex=raw)
                    except ValueError as exc:
                        raise NotFoundError(
                            "Document not found", safe_detail=f"Unknown document id '{doc_id}'"
                        ) from exc
                    document = await repo.get_for_user(doc_uuid, user_id)
                    if document.status not in (DocumentStatus.READY,):
                        raise NotFoundError(
                            "Document not queryable",
                            safe_detail=f"Document '{doc_id}' is not ready (status: {document.status.value}).",
                        )
                    hashes.append(document.content_hash)
            else:
                hashes = await repo.ready_hashes_for_user(user_id)

        trace = self.tracer.trace_query(
            request_id=request_id,
            user_id=f"user_{user_id.hex}" if user_id else None,
            metadata={"document_ids": document_ids, "top_k": top_k},
            input_query=query,
        )
        try:
            response = await self.pipeline.run(
                PipelineRequest(
                    query=query,
                    namespace=user_id.hex,
                    user_id=f"user_{user_id.hex}",
                    top_k=top_k or self.settings.retrieval.default_top_k,
                    document_ids=document_ids,
                    document_hashes=hashes,
                ),
                trace=trace,
            )
        finally:
            self.tracer.flush()

        latency_ms = (time.perf_counter() - started) * 1000
        meta = response.metadata
        async with self.session_factory() as session:
            await QueryRepository(session).create(
                user_id=user_id,
                query_text=query,
                document_ids=document_ids or [],
                answer=response.answer,
                latency_ms=round(latency_ms, 2),
                input_tokens=int(meta.get("input_tokens", 0)),
                output_tokens=int(meta.get("output_tokens", 0)),
                estimated_cost=float(meta.get("estimated_cost_usd", 0.0)),
                model=str(meta.get("model", "")),
                retrieval_count=int(meta.get("retrieval_count", 0)),
                reranked_count=int(meta.get("reranked_count", 0)),
                cache_hit=response.cache_hit,
                trace_id=response.trace_id,
                request_id=request_id,
            )
            await session.commit()

        response.metadata["total_latency_ms"] = round(latency_ms, 2)
        return response
