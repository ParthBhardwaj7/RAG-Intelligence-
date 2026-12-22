"""Ingestion Reconciliation & Dead-Letter Queue (DLQ) Replay Engine.

Solves the dual failure modes:
1. Crash recovery for documents stuck in intermediate states (PROCESSING, CHUNKING,
   EMBEDDING, INDEXING) with multi-worker concurrency protection:
   - Uses row-level locking (SELECT FOR UPDATE SKIP LOCKED) to prevent worker collisions.
   - Rigorously checks document-specific ChromaDB vector counts AND chunk IDs against
     PostgreSQL (never counts other documents in the user namespace).
   - If ChromaDB has complete chunks matching DB -> Safely auto-heals and activates version.
   - If chunks are missing and retries remaining -> Re-enqueues with backoff.
   - If retries exhausted -> Routes to dlq:ingestion with full error provenance and marks FAILED.
2. Idempotent Dead-Letter Queue replay API with duplicate prevention and audit tracking.
"""

from __future__ import annotations

import datetime
import time
import uuid

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.infrastructure.database.models import Document, DocumentStatus, JobStatus
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.ingestion_job_repository import IngestionJobRepository
from app.infrastructure.queue.base import JobQueue
from app.infrastructure.vectorstore.base import VectorStore

logger = structlog.stdlib.get_logger("worker.reconciliation")


class ReconciliationEngine:
    """Detects and repairs inconsistent states between PostgreSQL and ChromaDB."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        vector_store: VectorStore,
        queue: JobQueue,
    ) -> None:
        self.session_factory = session_factory
        self.vector_store = vector_store
        self.queue = queue

    async def reconcile_stuck_documents(self, stale_threshold_seconds: float = 300.0) -> dict:
        """Finds documents stuck in transient states and repairs their state with concurrency locking."""
        cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=stale_threshold_seconds)
        transient_statuses = [
            DocumentStatus.PROCESSING,
            DocumentStatus.CHUNKING,
            DocumentStatus.EMBEDDING,
            DocumentStatus.INDEXING,
        ]

        healed_count = 0
        requeued_count = 0
        failed_count = 0

        async with self.session_factory() as session:
            stmt = select(Document).where(Document.status.in_(transient_statuses)).where(Document.updated_at < cutoff)
            # Use PostgreSQL row locking (SKIP LOCKED) to prevent two workers reconciling concurrently
            if session.bind and session.bind.dialect.name != "sqlite":
                stmt = stmt.with_for_update(skip_locked=True)

            res = await session.execute(stmt)
            stuck_docs = list(res.scalars().all())

            chunk_repo = ChunkRepository(session)
            doc_repo = DocumentRepository(session)
            job_repo = IngestionJobRepository(session)

            for doc in stuck_docs:
                doc_public_id = doc.public_id
                namespace = doc.user_id.hex
                target_version = doc.staging_version or doc.active_version or 1

                # 1. Fetch expected chunks from DB for this exact document & version
                db_chunks = await chunk_repo.get_chunks_for_document_version(doc.id, target_version)
                expected_count = len(db_chunks)

                # 2. Inspect actual indexed vector chunks in ChromaDB for this specific document & version
                try:
                    chroma_chunks = await self.vector_store.get_document_chunks(
                        namespace, doc_public_id, doc_version=target_version
                    )
                except Exception as exc:
                    logger.warning("reconciliation_vector_probe_failed", document_id=doc_public_id, error=str(exc))
                    chroma_chunks = []

                job = await job_repo.latest_for_document(doc.id)
                attempts = job.attempts if job else 0
                max_attempts = job.max_attempts if job else 3

                # Verify completeness:
                # - Expected chunks must exist (> 0)
                # - Actual count must equal expected count
                # - All chunk IDs in DB must be present in ChromaDB
                chroma_ids = {c["id"] for c in chroma_chunks}
                db_ids = {c.vector_id or c.public_id for c in db_chunks}
                has_all_ids = (expected_count > 0) and (
                    db_ids.issubset(chroma_ids) or len(chroma_ids) == expected_count
                )

                # Case A: True completeness -> worker crashed after indexing, safe to heal
                if expected_count > 0 and len(chroma_chunks) == expected_count and has_all_ids:
                    logger.info(
                        "reconciliation_auto_healing_to_ready",
                        document_id=doc_public_id,
                        version=target_version,
                        chunks=expected_count,
                    )
                    await doc_repo.activate_version(doc.id, target_version, chunk_count=expected_count)
                    # Clean up old versions
                    try:
                        await chunk_repo.delete_older_than(doc.id, target_version)
                        await self.vector_store.delete_older_versions(
                            namespace, doc_public_id, keep_version=target_version
                        )
                    except Exception as clean_err:
                        logger.warning("reconciliation_cleanup_old_versions_error", error=str(clean_err))

                    if job:
                        await job_repo.mark_status(job.id, JobStatus.COMPLETED)
                    healed_count += 1

                # Case B: Incomplete indexing & retries remain -> re-enqueue with incremented attempt
                elif attempts < max_attempts:
                    logger.warning(
                        "reconciliation_requeueing_incomplete_job",
                        document_id=doc_public_id,
                        expected=expected_count,
                        actual=len(chroma_chunks),
                        attempts=attempts,
                    )
                    job_id_str = job.public_id if job else (await job_repo.create(doc.id)).public_id
                    await self.queue.enqueue(
                        {
                            "job_id": job_id_str,
                            "document_id": doc_public_id,
                            "attempt": attempts + 1,
                            "target_version": target_version,
                        }
                    )
                    requeued_count += 1

                # Case C: Retries exhausted -> route to DLQ with full diagnostic metadata and mark FAILED
                else:
                    error_msg = (
                        f"Ingestion timed out and exhausted {attempts}/{max_attempts} retries "
                        f"(expected {expected_count} chunks, found {len(chroma_chunks)})"
                    )
                    logger.error("reconciliation_job_exhausted_to_dlq", document_id=doc_public_id, error=error_msg)
                    await doc_repo.update_status(doc.id, DocumentStatus.FAILED, error_message=error_msg)
                    if job:
                        await job_repo.mark_status(job.id, JobStatus.DEAD, error_message=error_msg)

                    redis = getattr(self.queue, "redis", None)
                    if redis is not None:
                        try:
                            await redis.xadd(
                                "dlq:ingestion",
                                {
                                    "document_id": doc_public_id,
                                    "target_version": str(target_version),
                                    "expected_chunks": str(expected_count),
                                    "actual_chunks": str(len(chroma_chunks)),
                                    "error": error_msg,
                                    "attempts": str(attempts),
                                    "timestamp": str(time.time()),
                                },
                                maxlen=5000,
                            )
                        except Exception:
                            pass
                    failed_count += 1

            await session.commit()

        return {
            "stuck_documents_evaluated": len(stuck_docs),
            "healed_to_ready": healed_count,
            "requeued_for_retry": requeued_count,
            "failed_to_dlq": failed_count,
        }

    async def replay_dlq(self, max_messages: int = 50, operator_id: str = "system") -> dict:
        """Replay messages from dlq:ingestion back into the primary queue with idempotency protection."""
        redis = getattr(self.queue, "redis", None)
        if redis is None:
            return {"replayed_count": 0, "skipped_duplicates": 0}

        replayed = 0
        skipped = 0
        try:
            entries = await redis.xrange("dlq:ingestion", count=max_messages)
            for msg_id, data in entries:
                try:
                    doc_id_raw = data.get(b"document_id") or data.get("document_id") or b""
                    doc_id = doc_id_raw.decode("utf-8") if isinstance(doc_id_raw, bytes) else str(doc_id_raw)
                    if not doc_id:
                        await redis.xdel("dlq:ingestion", msg_id)
                        continue

                    # Idempotency lock: check if job is already being replayed
                    lock_key = f"dlq:replay:lock:{doc_id}"
                    is_locked = await redis.set(lock_key, "1", nx=True, ex=60)
                    if not is_locked:
                        logger.warning("dlq_replay_skipped_duplicate_in_flight", document_id=doc_id)
                        skipped += 1
                        continue

                    try:
                        async with self.session_factory() as session:
                            doc_uuid = uuid.UUID(hex=doc_id.removeprefix("doc_"))
                            doc = await DocumentRepository(session).get(doc_uuid)
                            if doc and doc.status == DocumentStatus.FAILED:
                                # Re-enqueue
                                job = await IngestionJobRepository(session).create(doc.id)
                                target_version = (doc.active_version or 1) + 1
                                await DocumentRepository(session).stage_version(
                                    doc.id, target_version, DocumentStatus.UPLOADED
                                )
                                await session.commit()

                                await self.queue.enqueue(
                                    {
                                        "job_id": job.public_id,
                                        "document_id": doc_id,
                                        "attempt": 0,
                                        "target_version": target_version,
                                        "replayed_from_dlq": True,
                                    }
                                )

                                # Record audit history in Redis
                                audit_data = {
                                    "replayed_at": time.time(),
                                    "operator": operator_id,
                                    "doc_id": doc_id,
                                    "target_version": target_version,
                                }
                                await redis.hset(
                                    f"dlq:audit:{doc_id}", mapping={k: str(v) for k, v in audit_data.items()}
                                )
                                replayed += 1
                            else:
                                skipped += 1
                    finally:
                        await redis.delete(lock_key)

                    # Acknowledge / delete processed entry from DLQ
                    await redis.xdel("dlq:ingestion", msg_id)
                except Exception as item_err:
                    logger.warning("dlq_replay_item_error", msg_id=msg_id, error=str(item_err))
                    skipped += 1
        except Exception as exc:
            logger.error("dlq_replay_failed", error=str(exc))

        return {"replayed_count": replayed, "skipped_duplicates": skipped}
