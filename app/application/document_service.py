"""Document application service: upload validation, lifecycle, deletion.

Route handlers stay thin — every business rule lives here.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.exceptions import FileValidationError, NotFoundError, QueueError
from app.core.security import safe_filename, sha256_hex, validate_pdf_header
from app.core.security_scanner import SecurityScanner
from app.infrastructure.database.models import DocumentStatus
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.ingestion_job_repository import IngestionJobRepository
from app.infrastructure.observability.metrics import DOCUMENTS_UPLOADED
from app.infrastructure.queue.base import JobQueue
from app.infrastructure.storage.base import ObjectStorage
from app.infrastructure.vectorstore.base import VectorStore

if TYPE_CHECKING:
    from app.infrastructure.database.models import Document, IngestionJob

logger = structlog.stdlib.get_logger("documents.service")

ALLOWED_MIME = "application/pdf"


@dataclass(slots=True)
class UploadResult:
    document_id: str
    job_id: str
    status: str
    duplicate: bool = False


class DocumentService:
    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        storage: ObjectStorage,
        queue: JobQueue,
        vector_store: VectorStore,
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.storage = storage
        self.queue = queue
        self.vector_store = vector_store
        self.settings = settings

    async def upload(
        self, *, user_id: uuid.UUID, filename: str, content: bytes, content_type: str | None
    ) -> UploadResult:
        ingest = self.settings.ingest

        # ---- Validation (type, size, structure) --------------------------------
        clean_name = safe_filename(filename or "document.pdf")
        if not clean_name.lower().endswith(".pdf"):
            raise FileValidationError("Only PDF files are accepted", safe_detail="Only .pdf files are accepted.")
        if content_type and content_type not in (
            ALLOWED_MIME,
            "application/x-pdf",
            "binary/octet-stream",
            "application/octet-stream",
        ):
            raise FileValidationError(
                "Unsupported media type", safe_detail=f"Expected MIME type {ALLOWED_MIME}, got '{content_type}'."
            )
        if len(content) == 0:
            raise FileValidationError("Empty file", safe_detail="The uploaded file is empty.")
        if len(content) > ingest.max_file_size_bytes:
            raise FileValidationError(
                "File too large",
                safe_detail=f"File exceeds the {ingest.max_file_size_bytes // (1024 * 1024)} MB limit.",
            )
        if not validate_pdf_header(content):
            raise FileValidationError("Invalid PDF", safe_detail="File content is not a valid PDF.")

        SecurityScanner(max_file_size=ingest.max_file_size_bytes).scan_pdf_bytes(content)
        content_hash = sha256_hex(content)

        # ---- Persist metadata + blob + enqueue ---------------------------------
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document_uuid = uuid.uuid4()
            storage_key = f"users/{user_id.hex}/documents/{document_uuid.hex}/{clean_name}"
            document = await repo.create(
                user_id=user_id,
                filename=clean_name,
                storage_key=storage_key,
                content_hash=content_hash,
                file_size=len(content),
                status=DocumentStatus.UPLOADED,
            )
            job_repo = IngestionJobRepository(session)
            job = await job_repo.create(document.id, max_attempts=ingest.job_max_attempts)
            await session.commit()

            document_id = document.public_id
            job_id = job.public_id

        try:
            await self.storage.upload(storage_key, content, content_type=ALLOWED_MIME)
        except Exception:
            # Storage failed: roll the DB row back (compensating delete).
            async with self.session_factory() as session:
                await DocumentRepository(session).delete(document.id)
                await session.commit()
            raise

        try:
            await self.queue.enqueue({"job_id": job_id, "document_id": document_id, "attempt": 0})
        except QueueError:
            async with self.session_factory() as session:
                await DocumentRepository(session).delete(document.id)
                await session.commit()
            await self.storage.delete(storage_key)
            raise

        DOCUMENTS_UPLOADED.inc()
        logger.info(
            "document_uploaded", document_id=document_id, job_id=job_id, size_bytes=len(content), filename=clean_name
        )
        return UploadResult(document_id=document_id, job_id=job_id, status=DocumentStatus.UPLOADED.value)

    async def get_for_user(self, user_id: uuid.UUID, document_id: str) -> tuple[Document, IngestionJob | None]:
        doc_uuid = self._parse_doc_id(document_id)
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document = await repo.get_for_user(doc_uuid, user_id)
            job = await IngestionJobRepository(session).latest_for_document(document.id)
            return document, job

    async def list_for_user(
        self, user_id: uuid.UUID, *, status: str | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        from app.core.exceptions import ValidationError as VE

        status_filter = None
        if status:
            try:
                status_filter = DocumentStatus(status.upper())
            except ValueError as exc:
                raise VE("Invalid status filter", safe_detail=f"Unknown document status '{status}'.") from exc
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            return await repo.list_for_user(user_id, status=status_filter, limit=min(limit, 200), offset=max(offset, 0))

    async def delete_for_user(self, user_id: uuid.UUID, document_id: str) -> None:
        doc_uuid = self._parse_doc_id(document_id)
        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document = await repo.get_for_user(doc_uuid, user_id)
            storage_key = document.storage_key
            namespace = user_id.hex
            # Delete vectors first: a stray DB row without vectors is queryable-
            # dead anyway; the reverse (vectors without DB row) must be avoided.
            try:
                await self.vector_store.delete_document(namespace, document_id)
            except Exception as exc:
                logger.warning(
                    "vector_delete_failed_on_document_delete", document_id=document_id, error=exc.__class__.__name__
                )
            await repo.delete(document.id)
            await session.commit()
        await self.storage.delete(storage_key)
        logger.info("document_deleted", document_id=document_id)

    async def reindex_document(self, user_id: uuid.UUID, document_id: str) -> UploadResult:
        """Trigger Blue/Green re-indexing: preserves existing vector index while new version builds."""
        doc_uuid = self._parse_doc_id(document_id)

        async with self.session_factory() as session:
            repo = DocumentRepository(session)
            document = await repo.get_for_user(doc_uuid, user_id)
            if not document:
                raise NotFoundError("Document not found", safe_detail="Document not found")

            # Blue/Green safety: Keep existing vectors active during re-indexing.
            # Do NOT wipe vectors until the new version is validated and ready.
            next_version = (document.active_version or 1) + 1
            await repo.stage_version(document.id, next_version, DocumentStatus.PROCESSING)
            job_repo = IngestionJobRepository(session)
            job = await job_repo.create(document.id, max_attempts=self.settings.ingest.job_max_attempts)
            await session.commit()

            job_id = job.public_id

        await self.queue.enqueue(
            {
                "job_id": job_id,
                "document_id": document_id,
                "attempt": 0,
                "target_version": next_version,
                "reindex": True,
            }
        )
        logger.info("document_reindex_triggered_blue_green", document_id=document_id, job_id=job_id)
        return UploadResult(document_id=document_id, job_id=job_id, status=document.status.value)

    async def wait_document_ready(self, user_id: uuid.UUID, document_id: str, *, timeout_s: float = 60.0) -> bool:
        """Poll until the document reaches READY (or any terminal state).
        Used by e2e tests and the smoke script."""
        import asyncio

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        terminal_ready = {DocumentStatus.READY, DocumentStatus.FAILED}
        while loop.time() < deadline:
            document, _ = await self.get_for_user(user_id, document_id)
            if document is None:
                return False
            if document.status in terminal_ready:
                return document.status == DocumentStatus.READY
            await asyncio.sleep(0.25)
        return False

    @staticmethod
    def _parse_doc_id(document_id: str) -> uuid.UUID:
        raw = document_id.removeprefix("doc_")
        try:
            return uuid.UUID(hex=raw)
        except ValueError as exc:
            raise NotFoundError("Document not found", safe_detail="Document not found") from exc
