"""Chunk repository."""

from __future__ import annotations

import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database.models import Chunk


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_for_document(self, document_id: uuid.UUID, chunks: list[Chunk]) -> None:
        """Idempotent write: wipe the document's chunks, then insert the new set.

        Called inside the worker's transaction so a crash mid-ingest never
        leaves a half-written chunk set.
        """
        await self.session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        for chunk in chunks:
            self.session.add(chunk)
        await self.session.flush()

    async def list_for_documents(self, document_ids: list[uuid.UUID]) -> list[Chunk]:
        if not document_ids:
            return []
        stmt = select(Chunk).where(Chunk.document_id.in_(document_ids)).order_by(Chunk.document_id, Chunk.chunk_index)
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_for_document(self, document_id: uuid.UUID) -> list[Chunk]:
        return await self.list_for_documents([document_id])
