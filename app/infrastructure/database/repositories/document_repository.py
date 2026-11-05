"""Document repository: all document-related persistence logic lives here, never
inside API routes."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import AlreadyExistsError, NotFoundError
from app.infrastructure.database.models import Chunk, Document, DocumentStatus


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        user_id: uuid.UUID,
        filename: str,
        storage_key: str,
        content_hash: str,
        file_size: int,
        mime_type: str = "application/pdf",
        status: DocumentStatus = DocumentStatus.UPLOADED,
    ) -> Document:
        existing = await self.find_active_by_hash(user_id, content_hash)
        if existing is not None:
            raise AlreadyExistsError(
                "An identical document already exists",
                safe_detail="Duplicate document: the same file was already uploaded.",
                details={"document_id": existing.public_id},
            )
        document = Document(
            user_id=user_id,
            filename=filename,
            storage_key=storage_key,
            content_hash=content_hash,
            file_size=file_size,
            mime_type=mime_type,
            status=status,
        )
        self.session.add(document)
        await self.session.flush()
        return document

    async def get(self, document_id: uuid.UUID) -> Document | None:
        # SELECT (not session.get) so repeated reads in one session observe
        # bulk updates issued earlier in the same transaction.
        stmt = select(Document).where(Document.id == document_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def get_for_user(self, document_id: uuid.UUID, user_id: uuid.UUID) -> Document:
        """Fetch a document enforcing tenant ownership. Raises NotFoundError on
        a missing OR foreign document (avoids existence leakage)."""
        document = await self.get(document_id)
        if document is None or document.user_id != user_id:
            raise NotFoundError("Document not found", safe_detail="Document not found")
        return document

    async def find_active_by_hash(self, user_id: uuid.UUID, content_hash: str) -> Document | None:
        stmt = (
            select(Document)
            .where(
                Document.user_id == user_id,
                Document.content_hash == content_hash,
                Document.status != DocumentStatus.DELETED,
            )
            .limit(1)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_for_user(
        self,
        user_id: uuid.UUID,
        *,
        status: DocumentStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Document], int]:
        conditions = [Document.user_id == user_id]
        if status is not None:
            conditions.append(Document.status == status)
        stmt = select(Document).where(*conditions).order_by(Document.created_at.desc()).limit(limit).offset(offset)
        rows = (await self.session.execute(stmt)).scalars().all()
        count_stmt = select(func.count()).select_from(Document).where(*conditions)
        total = (await self.session.execute(count_stmt)).scalar_one()
        return list(rows), int(total)

    async def activate_version(
        self,
        document_id: uuid.UUID,
        new_version: int,
        *,
        chunk_count: int,
        page_count: int | None = None,
    ) -> None:
        """Atomically promote staged index version to active_version in PostgreSQL."""
        values: dict = {
            "active_version": new_version,
            "staging_version": None,
            "status": DocumentStatus.READY,
            "chunk_count": chunk_count,
            "error_message": None,
            "updated_at": datetime.now(UTC),
        }
        if page_count is not None:
            values["page_count"] = page_count
        await self.session.execute(update(Document).where(Document.id == document_id).values(**values))
        await self.session.flush()

    async def stage_version(
        self,
        document_id: uuid.UUID,
        staging_version: int,
        status: DocumentStatus = DocumentStatus.PROCESSING,
    ) -> None:
        """Set document to staging version while keeping active_version unchanged for query serving."""
        await self.session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(staging_version=staging_version, status=status, updated_at=datetime.now(UTC))
        )
        await self.session.flush()

    async def update_status(
        self,
        document_id: uuid.UUID,
        status: DocumentStatus,
        error_message: str | None = None,
        page_count: int | None = None,
        chunk_count: int | None = None,
    ) -> None:
        values: dict = {"status": status, "updated_at": datetime.now(UTC)}
        if error_message is not None:
            values["error_message"] = error_message
        if page_count is not None:
            values["page_count"] = page_count
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        await self.session.execute(update(Document).where(Document.id == document_id).values(**values))

    async def delete(self, document_id: uuid.UUID) -> None:
        await self.session.execute(delete(Document).where(Document.id == document_id))

    async def ready_hashes_for_user(self, user_id: uuid.UUID) -> list[str]:
        """Content hashes of all the user's READY documents — cache-key material
        for 'search all documents' queries."""
        stmt = select(Document.content_hash).where(Document.user_id == user_id, Document.status == DocumentStatus.READY)
        return [row[0] for row in (await self.session.execute(stmt)).all()]

    async def counts_by_status(self, user_id: uuid.UUID) -> dict[str, int]:
        stmt = (
            select(Document.status, func.count())
            .where(Document.user_id == user_id)
            .group_by(Document.status)
        )
        rows = (await self.session.execute(stmt)).all()
        return {status.value if hasattr(status, "value") else str(status): int(count) for status, count in rows}

    async def count_chunks(self, document_id: uuid.UUID) -> int:
        stmt = select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
        return int((await self.session.execute(stmt)).scalar_one())

    async def get_with_jobs(self, document_id: uuid.UUID) -> Document | None:
        stmt = select(Document).options(selectinload(Document.jobs)).where(Document.id == document_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()
