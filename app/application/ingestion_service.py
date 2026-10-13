"""Ingestion pipeline (application layer): download -> parse -> chunk -> embed
-> index, with per-stage timings, metrics, and idempotent persistence.

Executed by the worker. PostgreSQL owns the document status; the vector store
is reconciled idempotently (delete-then-upsert per document, deterministic
chunk ids) so retries can never duplicate or corrupt index state.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import IngestionSettings
from app.core.exceptions import (
    EncryptedPDFError,
    IngestionError,
    PDFParseError,
    UnsupportedDocumentError,
)
from app.domain.ingestion.chunking.base import ChunkingStrategy
from app.domain.ingestion.pdf_parser import PDFParser
from app.infrastructure.cache.embedding_cache import EmbeddingCache
from app.infrastructure.database.models import Chunk, DocumentStatus
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.observability.metrics import CHUNKS_INDEXED, observe_stage
from app.infrastructure.storage.base import ObjectStorage
from app.infrastructure.vectorstore.base import VectorRecord, VectorStore

if TYPE_CHECKING:
    from app.infrastructure.embeddings.base import EmbeddingProvider

logger = structlog.stdlib.get_logger("ingestion.pipeline")

# Errors that will never succeed on retry — fail the document immediately.
PERMANENT_ERRORS = (EncryptedPDFError, UnsupportedDocumentError, PDFParseError)


@dataclass(slots=True)
class IngestionOutcome:
    ok: bool
    page_count: int = 0
    chunk_count: int = 0
    stage_timings_ms: dict = field(default_factory=dict)
    error_code: str | None = None
    error_message: str | None = None
    permanent_failure: bool = False


class IngestionPipeline:
    def __init__(
        self,
        *,
        storage: ObjectStorage,
        parser: PDFParser,
        chunker: ChunkingStrategy,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        session_factory: async_sessionmaker[AsyncSession],
        settings: IngestionSettings,
        embedding_cache: EmbeddingCache | None = None,
    ) -> None:
        self.storage = storage
        self.parser = parser
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.session_factory = session_factory
        self.settings = settings
        self.embedding_cache = embedding_cache

    async def execute(self, document_id: uuid.UUID) -> IngestionOutcome:
        timings: dict[str, float] = {}
        doc_public_id = f"doc_{document_id.hex}"

        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document = await repo.get(document_id)
            if document is None:
                logger.error("ingestion_document_missing", document_id=doc_public_id)
                return IngestionOutcome(
                    ok=False, error_code="document_missing", error_message="Document not found", permanent_failure=True
                )
            filename = document.filename
            namespace = document.user_id.hex

            # ---- Download ----------------------------------------------------
            await repo.update_status(document_id, DocumentStatus.PROCESSING)
            await session.commit()
            started = time.perf_counter()
            try:
                pdf_bytes = await self.storage.download(document.storage_key)
            except Exception as exc:
                return await self._fail(exc, permanent=False, stage="download", repo=repo, document_id=document_id)
            timings["download"] = (time.perf_counter() - started) * 1000

            # ---- Parse -------------------------------------------------------
            started = time.perf_counter()
            try:
                parsed = await self.parser.parse(pdf_bytes, document_id=doc_public_id, filename=filename)
            except PERMANENT_ERRORS as exc:
                return await self._fail(exc, permanent=True, stage="parse", repo=repo, document_id=document_id)
            timings["parse"] = (time.perf_counter() - started) * 1000

            # ---- Chunk -------------------------------------------------------
            await repo.update_status(document_id, DocumentStatus.CHUNKING)
            await session.commit()
            started = time.perf_counter()
            page_pairs = [(p.page_number, p.text) for p in parsed.pages if p.text]
            chunk_datas = self.chunker.chunk(doc_public_id, page_pairs, filename=filename)
            chunk_models = [
                Chunk(
                    document_id=document_id,
                    page_number=c.page_number,
                    chunk_index=c.chunk_index,
                    content_hash=c.content_hash,
                    content=c.content,
                    vector_id=c.chunk_id,
                    metadata_json=c.metadata,
                )
                for c in chunk_datas
            ]
            # Idempotent write inside this transaction: wipe + insert.
            chunk_repo = ChunkRepository(session)
            await chunk_repo.replace_for_document(document_id, chunk_models)
            await repo.update_status(document_id, DocumentStatus.EMBEDDING, chunk_count=len(chunk_datas))
            await session.commit()
            timings["chunk"] = (time.perf_counter() - started) * 1000

            # ---- Embed (dedupe by content hash; reuse cache) -----------------
            started = time.perf_counter()
            unique: dict[str, str] = {}
            for c in chunk_datas:
                unique.setdefault(c.content_hash, c.content)
            hashes = list(unique.keys())
            vectors_by_hash: dict[str, list[float]] = {}
            if self.embedding_cache:
                vectors_by_hash = await self.embedding_cache.get_many(self.embedding_provider.model_name, hashes)
            to_embed = [unique[h] for h in hashes if h not in vectors_by_hash]
            if to_embed:
                try:
                    result = await self.embedding_provider.embed_documents(to_embed)
                except Exception as exc:
                    return await self._fail(exc, permanent=False, stage="embed", repo=repo, document_id=document_id)
                new_vectors = dict(
                    zip(
                        [h for h in hashes if h not in vectors_by_hash],
                        result.vectors,
                        strict=False,
                    )
                )
                vectors_by_hash.update(new_vectors)
                if self.embedding_cache and new_vectors:
                    await self.embedding_cache.set_many(self.embedding_provider.model_name, new_vectors)
            timings["embed"] = (time.perf_counter() - started) * 1000

            # ---- Index -------------------------------------------------------
            await repo.update_status(document_id, DocumentStatus.INDEXING)
            await session.commit()
            started = time.perf_counter()
            try:
                records = [
                    VectorRecord(
                        id=c.chunk_id,
                        text=c.content,
                        metadata={
                            "document_id": doc_public_id,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                            "filename": filename,
                            "content_hash": c.content_hash,
                            "chunking_strategy": self.chunker.name,
                        },
                    )
                    for c in chunk_datas
                ]
                vectors = [vectors_by_hash[c.content_hash] for c in chunk_datas]
                await self.vector_store.delete_document(namespace, doc_public_id)
                await self.vector_store.add_documents(namespace, records, vectors)
            except Exception as exc:
                return await self._fail(exc, permanent=False, stage="index", repo=repo, document_id=document_id)
            timings["index"] = (time.perf_counter() - started) * 1000

            # ---- Ready -------------------------------------------------------
            await repo.update_status(
                document_id,
                DocumentStatus.READY,
                page_count=parsed.page_count,
                chunk_count=len(chunk_datas),
            )
            await session.commit()

        for stage, ms in timings.items():
            observe_stage(stage, ms / 1000)
        CHUNKS_INDEXED.inc(len(chunk_datas))
        logger.info(
            "ingestion_complete",
            document_id=doc_public_id,
            pages=parsed.page_count,
            chunks=len(chunk_datas),
            empty_pages=len(parsed.empty_page_numbers),
            flagged_pages=parsed.pages_flagged_for_injection,
            timings_ms={k: round(v, 1) for k, v in timings.items()},
        )
        return IngestionOutcome(
            ok=True,
            page_count=parsed.page_count,
            chunk_count=len(chunk_datas),
            stage_timings_ms=timings,
        )

    async def _fail(
        self, exc: Exception, *, permanent: bool, stage: str, repo: DocumentRepository, document_id: uuid.UUID
    ) -> IngestionOutcome:
        code = exc.code if isinstance(exc, IngestionError) else exc.__class__.__name__
        message = getattr(exc, "safe_detail", None) or str(exc)
        observe_stage(stage, 0.0)
        await repo.update_status(document_id, DocumentStatus.FAILED, error_message=message[:2000])
        await repo.session.commit()
        logger.warning("ingestion_stage_failed", stage=stage, error_code=code, permanent=permanent)
        return IngestionOutcome(ok=False, error_code=code, error_message=message, permanent_failure=permanent)
