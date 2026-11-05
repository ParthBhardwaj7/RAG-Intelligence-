"""Ingestion job repository."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database.models import IngestionJob, JobStatus


class IngestionJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, document_id: uuid.UUID, max_attempts: int = 3) -> IngestionJob:
        job = IngestionJob(document_id=document_id, status=JobStatus.PENDING, max_attempts=max_attempts)
        self.session.add(job)
        await self.session.flush()
        return job

    async def get(self, job_id: uuid.UUID) -> IngestionJob | None:
        stmt = select(IngestionJob).where(IngestionJob.id == job_id)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_for_document(self, document_id: uuid.UUID) -> list[IngestionJob]:
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.created_at.asc())
        )
        return list((await self.session.execute(stmt)).scalars().all())

    async def latest_for_document(self, document_id: uuid.UUID) -> IngestionJob | None:
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.created_at.desc())
            .limit(1)
        )
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def mark_running(self, job_id: uuid.UUID) -> None:
        await self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(status=JobStatus.RUNNING, started_at=datetime.now(UTC))
        )

    async def mark_status(
        self,
        job_id: uuid.UUID,
        status: JobStatus,
        error_message: str | None = None,
        attempts: int | None = None,
        stage_timings: dict | None = None,
    ) -> None:
        values: dict = {"status": status}
        if error_message is not None:
            values["error_message"] = error_message
        if attempts is not None:
            values["attempts"] = attempts
        if stage_timings is not None:
            values["stage_timings"] = stage_timings
        if status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.DEAD):
            values["completed_at"] = datetime.now(UTC)
        await self.session.execute(update(IngestionJob).where(IngestionJob.id == job_id).values(**values))
