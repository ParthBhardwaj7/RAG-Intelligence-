"""Chunk repository."""

from __future__ import annotations

import uuid
from typing import Any, cast

from sqlalchemy import CursorResult, delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database.models import Chunk, Document, DocumentStatus


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_for_document(self, document_id: uuid.UUID, chunks: list[Chunk]) -> None:
        """Idempotent write: wipe the document's chunks, then insert the new set."""
        await self.session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        for chunk in chunks:
            self.session.add(chunk)
        await self.session.flush()

    async def replace_for_document_version(self, document_id: uuid.UUID, doc_version: int, chunks: list[Chunk]) -> None:
        """Idempotent write for a specific version: wipe ONLY that version's chunks, then insert."""
        await self.session.execute(
            delete(Chunk).where(
                Chunk.document_id == document_id,
                Chunk.doc_version == doc_version,
            )
        )
        for chunk in chunks:
            self.session.add(chunk)
        await self.session.flush()

    async def delete_older_than(self, document_id: uuid.UUID, active_version: int) -> int:
        """Blue/Green cleanup: delete chunks strictly older than active_version.
        Cannot delete chunks belonging to active_version or future versions.
        """
        res = await self.session.execute(
            delete(Chunk).where(
                Chunk.document_id == document_id,
                Chunk.doc_version < active_version,
            )
        )
        await self.session.flush()
        # DML statements return a CursorResult, which carries rowcount.
        return cast(CursorResult[Any], res).rowcount or 0

    async def get_chunks_for_document_version(self, document_id: uuid.UUID, doc_version: int) -> list[Chunk]:
        """Fetch all chunks belonging to a specific document and index version."""
        stmt = (
            select(Chunk)
            .where(
                Chunk.document_id == document_id,
                Chunk.doc_version == doc_version,
            )
            .order_by(Chunk.chunk_index)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_for_documents(self, document_ids: list[uuid.UUID], active_only: bool = True) -> list[Chunk]:
        if not document_ids:
            return []
        if active_only:
            # Enforce version isolation: return only chunks belonging to active_version
            stmt = (
                select(Chunk)
                .join(Document, Chunk.document_id == Document.id)
                .where(
                    Chunk.document_id.in_(document_ids),
                    Chunk.doc_version == Document.active_version,
                )
                .order_by(Chunk.document_id, Chunk.chunk_index)
            )
        else:
            stmt = (
                select(Chunk).where(Chunk.document_id.in_(document_ids)).order_by(Chunk.document_id, Chunk.chunk_index)
            )
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_ready_for_user(self, user_id: uuid.UUID) -> list[Chunk]:
        """Active-version chunks of every READY document owned by `user_id`.

        Used by keyword search when a query has no document filter. Tenant
        isolation is enforced in SQL (Document.user_id), and the blue/green rule
        matches `list_for_documents`: only chunks of each document's
        active_version are returned.
        """
        stmt = (
            select(Chunk)
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Document.user_id == user_id,
                Document.status == DocumentStatus.READY,
                Chunk.doc_version == Document.active_version,
            )
            .order_by(Chunk.document_id, Chunk.chunk_index)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_for_document(self, document_id: uuid.UUID, active_only: bool = True) -> list[Chunk]:
        return await self.list_for_documents([document_id], active_only=active_only)

    async def list_page(self, document_id: uuid.UUID, *, limit: int = 50, offset: int = 0) -> tuple[list[Chunk], int]:
        stmt = (
            select(Chunk)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.document_id == document_id, Chunk.doc_version == Document.active_version)
            .order_by(Chunk.chunk_index)
            .limit(limit)
            .offset(offset)
        )
        rows = list((await self.session.execute(stmt)).scalars().all())
        total_stmt = (
            select(func.count())
            .select_from(Chunk)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.document_id == document_id, Chunk.doc_version == Document.active_version)
        )
        total = (await self.session.execute(total_stmt)).scalar_one()
        return rows, int(total)
