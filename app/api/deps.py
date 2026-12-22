"""Application wiring: one ServiceContainer per process, injected via
FastAPI dependencies (or constructed manually by the worker / tests)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.infrastructure.cache.embedding_cache import EmbeddingCache
from app.infrastructure.cache.query_cache import QueryCache
from app.infrastructure.database.session import create_engine, create_session_factory
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.llm.base import LLMProvider
from app.infrastructure.observability.tracing import LangfuseTracer, _NoopTracer
from app.infrastructure.queue.base import JobQueue
from app.infrastructure.ratelimit import RateLimiter
from app.infrastructure.storage.base import ObjectStorage
from app.infrastructure.vectorstore.base import VectorStore

if TYPE_CHECKING:
    from app.application.auth_service import AuthService
    from app.application.document_service import DocumentService
    from app.application.ingestion_service import IngestionPipeline
    from app.application.query_service import QueryService
    from app.domain.query.pipeline import RAGPipeline
    from app.workers.ingestion_worker import IngestionWorker

logger = structlog.stdlib.get_logger("container")


@dataclass
class ServiceContainer:
    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    engine: AsyncEngine
    redis: Redis | None
    storage: ObjectStorage
    vector_store: VectorStore
    embedding_provider: EmbeddingProvider
    llm: LLMProvider
    queue: JobQueue
    query_cache: QueryCache
    embedding_cache: EmbeddingCache
    tracer: LangfuseTracer | _NoopTracer
    rate_limiter: RateLimiter
    pipeline: RAGPipeline
    document_service: DocumentService
    query_service: QueryService
    auth_service: AuthService
    worker: IngestionWorker | None = None
    ingestion_pipeline: IngestionPipeline | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    async def close(self) -> None:
        await self.engine.dispose()
        if self.redis is not None:
            try:
                await self.redis.aclose()
            except Exception:
                pass
        try:
            self.tracer.flush()  # type: ignore[attr-defined]
        except Exception:
            pass


def build_container(settings: Settings | None = None, *, redis_client: Redis | None = None) -> ServiceContainer:
    """Compose all services. `redis_client`/provider overrides support tests."""
    settings = settings or get_settings()

    engine = create_engine(settings.db)
    session_factory = create_session_factory(engine)

    # Redis (optional at boot: the app degrades if Redis is down at runtime).
    redis = redis_client
    if redis is None:
        import redis.asyncio as aioredis

        redis = aioredis.from_url(
            settings.redis.url,
            socket_timeout=settings.redis.socket_timeout_seconds,
            socket_connect_timeout=settings.redis.socket_connect_timeout_seconds,
            decode_responses=True,
        )

    # Storage
    from app.infrastructure.storage.factory import build_storage

    storage = build_storage(settings.storage)

    # Vector store
    from app.infrastructure.vectorstore.chroma_store import ChromaVectorStore

    vector_store = ChromaVectorStore.from_settings(settings.chroma)

    # AI providers
    from app.infrastructure.embeddings.factory import build_embedding_provider
    from app.infrastructure.llm.factory import build_llm_provider

    embedding_provider = build_embedding_provider(settings)
    llm = build_llm_provider(settings)
    if hasattr(vector_store, "set_embedding_identity"):
        vector_store.set_embedding_identity(
            embedding_provider.model_name,
            int(getattr(embedding_provider, "dimensions", 0) or 0),
        )

    # Queue
    from app.infrastructure.queue.redis_stream_queue import RedisStreamQueue

    queue = RedisStreamQueue(
        redis,
        stream_key=settings.ingest.stream_key,
        consumer_group=settings.ingest.consumer_group,
    )

    # Retrieval stack
    from app.domain.retrieval.dense import DenseRetriever
    from app.domain.retrieval.hybrid import HybridRetriever
    from app.domain.retrieval.keyword import (
        KeywordRetriever,
        make_db_chunk_source,
        make_db_namespace_chunk_source,
    )
    from app.domain.retrieval.rerankers.llm_reranker import LLMReranker
    from app.domain.retrieval.rerankers.noop import NoopReranker

    dense = DenseRetriever(vector_store, embedding_provider)
    keyword = KeywordRetriever(
        make_db_chunk_source(session_factory),
        namespace_source=make_db_namespace_chunk_source(session_factory),
    )
    hybrid = HybridRetriever(dense, keyword, settings.retrieval)
    retrievers = {"dense": dense, "keyword": keyword, "hybrid": hybrid}
    retriever = retrievers[settings.retrieval.strategy]
    reranker = LLMReranker(llm) if settings.retrieval.enable_reranker else NoopReranker()

    # Caches + tracing + rate limiting
    query_cache = QueryCache(redis, settings.cache)
    embedding_cache = EmbeddingCache(redis, settings.ingest)
    tracer = _build_tracer(settings)
    rate_limiter = RateLimiter(redis, settings.rate_limit)

    # RAG pipeline
    from app.domain.query.pipeline import RAGPipeline

    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        cache=query_cache,
        retrieval_settings=settings.retrieval,
        retrievers=retrievers,
        embedding_model=embedding_provider.model_name,
    )

    # Application services
    from app.application.auth_service import AuthService
    from app.application.document_service import DocumentService
    from app.application.query_service import QueryService

    document_service = DocumentService(
        session_factory=session_factory,
        storage=storage,
        queue=queue,
        vector_store=vector_store,
        settings=settings,
    )
    query_service = QueryService(
        session_factory=session_factory,
        pipeline=pipeline,
        cache=query_cache,
        tracer=tracer,
        settings=settings,
    )
    auth_service = AuthService(session_factory, settings.auth)

    # Ingestion pipeline + worker (worker is run by the worker process)
    from app.application.ingestion_service import IngestionPipeline
    from app.domain.ingestion.chunking.factory import build_chunker
    from app.domain.ingestion.pdf_parser import PDFParser

    ingestion_pipeline = IngestionPipeline(
        storage=storage,
        parser=PDFParser(max_pages=settings.ingest.max_pages),
        chunker=build_chunker(settings.ingest),
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        session_factory=session_factory,
        settings=settings.ingest,
        embedding_cache=embedding_cache,
    )
    from app.workers.ingestion_worker import IngestionWorker

    worker: IngestionWorker = IngestionWorker(
        pipeline=ingestion_pipeline,
        queue=queue,
        session_factory=session_factory,
        settings=settings.ingest,
    )

    return ServiceContainer(
        settings=settings,
        ingestion_pipeline=ingestion_pipeline,
        session_factory=session_factory,
        engine=engine,
        redis=redis,
        storage=storage,
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        llm=llm,
        queue=queue,
        query_cache=query_cache,
        embedding_cache=embedding_cache,
        tracer=tracer,
        rate_limiter=rate_limiter,
        pipeline=pipeline,
        document_service=document_service,
        query_service=query_service,
        auth_service=auth_service,
        worker=worker,
    )


def _build_tracer(settings: Settings) -> LangfuseTracer | _NoopTracer:
    from app.infrastructure.observability.tracing import build_tracer

    return build_tracer(settings.langfuse)
