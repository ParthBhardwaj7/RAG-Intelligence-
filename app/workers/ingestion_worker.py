"""Async ingestion worker.

Consumes Redis Streams messages and drives documents through the state
machine. Guarantees:

* At-least-once delivery; every stage is idempotent, so redelivery is safe.
* Crash recovery: messages pending too long are reclaimed via XAUTOCLAIM.
* Retry with exponential backoff (scheduled via a Redis zset).
* Permanent failures (corrupt/encrypted PDF) exhaust retries immediately.
* PostgreSQL is the source of truth; the queue is only a delivery mechanism.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.application.ingestion_service import IngestionPipeline
from app.core.config import IngestionSettings
from app.infrastructure.database.models import DocumentStatus, JobStatus
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.ingestion_job_repository import IngestionJobRepository
from app.infrastructure.observability.metrics import INGESTION_JOBS, QUEUE_DEPTH
from app.infrastructure.queue.base import JobQueue, QueueMessage

logger = structlog.stdlib.get_logger("worker.ingestion")


class IngestionWorker:
    def __init__(
        self,
        *,
        pipeline: IngestionPipeline,
        queue: JobQueue,
        session_factory: async_sessionmaker[AsyncSession],
        settings: IngestionSettings,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.pipeline = pipeline
        self.queue = queue
        self.session_factory = session_factory
        self.settings = settings
        self.poll_interval = poll_interval_seconds
        self._stopping = asyncio.Event()
        self._consumer = settings.consumer_name

    async def stop(self) -> None:
        self._stopping.set()

    async def run_forever(self) -> None:
        await self.queue.ensure_group()
        logger.info("worker_started", consumer=self._consumer, stream=self.settings.stream_key)
        depth_task = asyncio.create_task(self._depth_reporter())
        try:
            while not self._stopping.is_set():
                await self._tick()
        finally:
            depth_task.cancel()
            logger.info("worker_stopped", consumer=self._consumer)

    async def _heartbeat(self) -> None:
        redis = getattr(self.queue, "redis", None)
        if redis is None:
            return
        try:
            await redis.set(
                "worker:heartbeat",
                json.dumps({"consumer": self._consumer, "ts": time.time()}),
                ex=30,
            )
        except Exception:
            logger.debug("worker_heartbeat_failed")

    async def _tick(self) -> None:
        await self._heartbeat()
        try:
            # 1. Surface due retries back onto the stream.
            await self.queue.poll_due(now_epoch=time.time())
            # 2. Recover messages abandoned by dead consumers.
            stale = await self.queue.reclaim_stale(self._consumer, idle_ms=self.settings.claim_idle_ms)
            for message in stale:
                logger.info("reclaimed_stale_message", message_id=message.id)
                await self._handle(message, reclaimed=True)
            # 3. Consume new work (short block so the stop flag is honoured).
            messages = await self.queue.claim(self._consumer, count=4, block_ms=500)
            for message in messages:
                await self._handle(message)
        except Exception as exc:
            logger.error("worker_tick_failed", error=exc.__class__.__name__)
            await asyncio.sleep(self.poll_interval)

    async def _depth_reporter(self) -> None:
        while True:
            depth = await self.queue.depth()
            QUEUE_DEPTH.set(depth)
            await asyncio.sleep(10)

    async def _handle(self, message: QueueMessage, *, reclaimed: bool = False) -> None:
        data = message.data
        try:
            job_id = uuid.UUID(hex=str(data.get("job_id", "")).removeprefix("job_"))
            document_id = uuid.UUID(hex=str(data.get("document_id", "")).removeprefix("doc_"))
        except (ValueError, AttributeError):
            logger.error("malformed_queue_message", message_id=message.id)
            await self.queue.ack(message.id)
            return

        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            doc_repo = DocumentRepository(session)
            job = await job_repo.get(job_id)
            document = await doc_repo.get(document_id)
            if job is None or document is None:
                logger.warning("job_or_document_missing", job_id=str(job_id), document_id=str(document_id))
                await self.queue.ack(message.id)
                return

            # Idempotency: already done elsewhere → just ack.
            if job.status == JobStatus.COMPLETED and document.status.value == "READY":
                await self.queue.ack(message.id)
                return
            # Retrying job re-queued while another attempt is running → skip.
            if job.status == JobStatus.RUNNING and not reclaimed:
                await self.queue.ack(message.id)
                return

            attempts = job.attempts + 1
            max_attempts = job.max_attempts
            await job_repo.mark_status(job.id, JobStatus.RUNNING, attempts=attempts, error_message=None)
            await session.commit()

        started = time.perf_counter()
        logger.info(
            "job_started",
            job_id=f"job_{job_id.hex}",
            document_id=f"doc_{document_id.hex}",
            attempt=attempts,
            reclaimed=reclaimed,
        )
        target_version = data.get("target_version")
        outcome = await self.pipeline.execute(document_id, target_version=target_version)
        duration_ms = (time.perf_counter() - started) * 1000

        async with self.session_factory() as session:
            job_repo = IngestionJobRepository(session)
            doc_repo = DocumentRepository(session)
            if outcome.ok:
                await job_repo.mark_status(
                    job.id,
                    JobStatus.COMPLETED,
                    stage_timings={k: round(v, 1) for k, v in outcome.stage_timings_ms.items()},
                )
                INGESTION_JOBS.labels(status="completed").inc()
                logger.info(
                    "job_completed",
                    job_id=f"job_{job_id.hex}",
                    document_id=f"doc_{document_id.hex}",
                    duration_ms=round(duration_ms, 1),
                )
                await session.commit()
                await self.queue.ack(message.id)
                return

            # ---- Failure path ------------------------------------------------
            error_text = f"[{outcome.error_code}] {outcome.error_message}"[:2000]
            if outcome.permanent_failure or attempts >= max_attempts:
                final_status = JobStatus.DEAD
                await job_repo.mark_status(job.id, final_status, error_message=error_text, attempts=attempts)
                INGESTION_JOBS.labels(status="dead").inc()
                # Push permanent failure to Dead-Letter Queue (DLQ)
                redis = getattr(self.queue, "redis", None)
                if redis is not None:
                    try:
                        await redis.xadd(
                            "dlq:ingestion",
                            {
                                "job_id": f"job_{job_id.hex}",
                                "document_id": f"doc_{document_id.hex}",
                                "attempts": str(attempts),
                                "error": error_text,
                                "timestamp": str(time.time()),
                            },
                            maxlen=5000,
                        )
                    except Exception:
                        pass
                logger.error(
                    "job_dead",
                    job_id=f"job_{job_id.hex}",
                    document_id=f"doc_{document_id.hex}",
                    attempts=attempts,
                    error=error_text,
                )
                await session.commit()
                await self.queue.ack(message.id)
                return

            # Retryable: schedule with exponential backoff.
            backoff = self.settings.retry_backoff_base_seconds * (2 ** (attempts - 1))
            not_before = time.time() + backoff
            await job_repo.mark_status(job.id, JobStatus.RETRYING, error_message=error_text, attempts=attempts)
            await doc_repo.update_status(document_id, DocumentStatus.RETRYING, error_message=error_text)
            INGESTION_JOBS.labels(status="retrying").inc()
            await session.commit()
            await self.queue.enqueue_at(
                {"job_id": f"job_{job_id.hex}", "document_id": f"doc_{document_id.hex}", "attempt": attempts},
                not_before,
            )
            await self.queue.ack(message.id)
            logger.warning(
                "job_retry_scheduled",
                job_id=f"job_{job_id.hex}",
                document_id=f"doc_{document_id.hex}",
                attempt=attempts,
                backoff_seconds=backoff,
                error=error_text,
            )

    async def drain_once(self, *, max_seconds: float = 60.0) -> int:
        """Process everything pending until the queue is empty (tests / CLI).

        Honours retry backoff: waits for scheduled retries to come due within
        `max_seconds`, mirroring real worker semantics.
        """
        await self.queue.ensure_group()
        await self._heartbeat()
        processed = 0
        deadline = time.time() + max_seconds
        while time.time() < deadline:
            await self.queue.poll_due(now_epoch=time.time())
            messages = await self.queue.claim(self._consumer, count=8, block_ms=50)
            if not messages:
                if await self.queue.depth() > 0:
                    await asyncio.sleep(0.2)  # wait for scheduled retries
                    continue
                break
            for message in messages:
                await self._handle(message)
                processed += 1
        return processed
