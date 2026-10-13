"""Integration tests: repositories against real PostgreSQL."""

from __future__ import annotations

import uuid

import pytest

from app.core.exceptions import AlreadyExistsError, NotFoundError
from app.infrastructure.database.models import (
    Chunk,
    DocumentStatus,
    JobStatus,
    User,
)
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository
from app.infrastructure.database.repositories.document_repository import DocumentRepository
from app.infrastructure.database.repositories.ingestion_job_repository import (
    IngestionJobRepository,
)
from app.infrastructure.database.repositories.query_repository import QueryRepository
from app.infrastructure.database.repositories.user_repository import UserRepository

pytestmark = pytest.mark.integration


async def _make_user(session) -> User:
    repo = UserRepository(session)
    user = await repo.create(f"{uuid.uuid4().hex[:10]}@example.com", "x" * 60)
    await session.commit()
    return user


class TestUserRepository:
    async def test_create_and_get(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            fetched = await UserRepository(session).get(user.id)
            assert fetched is not None
            assert fetched.email == user.email

    async def test_get_by_email(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            found = await UserRepository(session).get_by_email(user.email)
            assert found is not None and found.id == user.id
            assert await UserRepository(session).get_by_email("nope@example.com") is None


class TestDocumentRepository:
    async def test_create_and_ownership(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = DocumentRepository(session)
            doc = await repo.create(
                user_id=user.id,
                filename="a.pdf",
                storage_key=f"k-{uuid.uuid4().hex}",
                content_hash=uuid.uuid4().hex,
                file_size=100,
            )
            await session.commit()
            # owner can fetch; another user gets NotFound
            assert (await repo.get_for_user(doc.id, user.id)).id == doc.id
            other = await _make_user(session)
            with pytest.raises(NotFoundError):
                await repo.get_for_user(doc.id, other.id)

    async def test_duplicate_content_rejected(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = DocumentRepository(session)
            content_hash = uuid.uuid4().hex
            await repo.create(
                user_id=user.id,
                filename="a.pdf",
                storage_key=f"k1-{uuid.uuid4().hex}",
                content_hash=content_hash,
                file_size=1,
            )
            await session.commit()
            with pytest.raises(AlreadyExistsError):
                await repo.create(
                    user_id=user.id,
                    filename="b.pdf",
                    storage_key=f"k2-{uuid.uuid4().hex}",
                    content_hash=content_hash,
                    file_size=1,
                )

    async def test_same_hash_different_users_allowed(self, session_factory):
        async with session_factory() as session:
            user_a = await _make_user(session)
            user_b = await _make_user(session)
            repo = DocumentRepository(session)
            content_hash = uuid.uuid4().hex
            await repo.create(
                user_id=user_a.id,
                filename="a.pdf",
                storage_key=f"ka-{uuid.uuid4().hex}",
                content_hash=content_hash,
                file_size=1,
            )
            await repo.create(
                user_id=user_b.id,
                filename="a.pdf",
                storage_key=f"kb-{uuid.uuid4().hex}",
                content_hash=content_hash,
                file_size=1,
            )
            await session.commit()

    async def test_status_transitions(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = DocumentRepository(session)
            doc = await repo.create(
                user_id=user.id,
                filename="a.pdf",
                storage_key=f"k-{uuid.uuid4().hex}",
                content_hash=uuid.uuid4().hex,
                file_size=1,
            )
            await session.commit()
            for status in (
                DocumentStatus.PROCESSING,
                DocumentStatus.CHUNKING,
                DocumentStatus.EMBEDDING,
                DocumentStatus.INDEXING,
                DocumentStatus.READY,
            ):
                await repo.update_status(doc.id, status, page_count=3, chunk_count=9)
                await session.commit()
            fetched = await repo.get(doc.id)
            assert fetched.status == DocumentStatus.READY
            assert fetched.page_count == 3 and fetched.chunk_count == 9

    async def test_list_pagination_and_status_filter(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = DocumentRepository(session)
            for i in range(5):
                doc = await repo.create(
                    user_id=user.id,
                    filename=f"f{i}.pdf",
                    storage_key=f"k{i}-{uuid.uuid4().hex}",
                    content_hash=uuid.uuid4().hex,
                    file_size=i,
                )
                if i % 2 == 0:
                    await repo.update_status(doc.id, DocumentStatus.READY)
            await session.commit()
            rows, total = await repo.list_for_user(user.id, limit=3, offset=0)
            assert total == 5 and len(rows) == 3
            _ready_rows, ready_total = await repo.list_for_user(
                user.id, status=DocumentStatus.READY, limit=10, offset=0
            )
            assert ready_total == 3

    async def test_ready_hashes_for_cache_key(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = DocumentRepository(session)
            hashes = set()
            for i in range(3):
                h = uuid.uuid4().hex
                hashes.add(h)
                doc = await repo.create(
                    user_id=user.id,
                    filename=f"f{i}.pdf",
                    storage_key=f"k{i}-{uuid.uuid4().hex}",
                    content_hash=h,
                    file_size=1,
                )
                await repo.update_status(doc.id, DocumentStatus.READY)
            # one non-ready doc that must be excluded
            await repo.create(
                user_id=user.id,
                filename="pending.pdf",
                storage_key=f"kp-{uuid.uuid4().hex}",
                content_hash=uuid.uuid4().hex,
                file_size=1,
            )
            await session.commit()
            ready = await repo.ready_hashes_for_user(user.id)
            assert set(ready) == hashes


class TestJobRepository:
    async def test_job_lifecycle(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            doc = await DocumentRepository(session).create(
                user_id=user.id,
                filename="a.pdf",
                storage_key=f"k-{uuid.uuid4().hex}",
                content_hash=uuid.uuid4().hex,
                file_size=1,
            )
            job_repo = IngestionJobRepository(session)
            job = await job_repo.create(doc.id, max_attempts=3)
            await session.commit()
            assert job.status == JobStatus.PENDING

            await job_repo.mark_status(job.id, JobStatus.RUNNING, attempts=1)
            await session.commit()
            fetched = await job_repo.get(job.id)
            assert fetched.status == JobStatus.RUNNING and fetched.attempts == 1

            await job_repo.mark_status(job.id, JobStatus.RETRYING, error_message="boom")
            await session.commit()
            fetched = await job_repo.get(job.id)
            assert fetched.status == JobStatus.RETRYING and fetched.error_message == "boom"

            await job_repo.mark_status(job.id, JobStatus.COMPLETED)
            await session.commit()
            fetched = await job_repo.get(job.id)
            assert fetched.status == JobStatus.COMPLETED
            assert fetched.completed_at is not None
            latest = await job_repo.latest_for_document(doc.id)
            assert latest.id == job.id


class TestChunkRepository:
    async def test_replace_is_idempotent(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            doc = await DocumentRepository(session).create(
                user_id=user.id,
                filename="a.pdf",
                storage_key=f"k-{uuid.uuid4().hex}",
                content_hash=uuid.uuid4().hex,
                file_size=1,
            )
            await session.commit()

            def _chunks(tag: str) -> list[Chunk]:
                return [
                    Chunk(
                        document_id=doc.id,
                        page_number=1,
                        chunk_index=i,
                        content_hash=f"{tag}-{i}",
                        content=f"{tag} chunk {i}",
                        vector_id=f"chk_{i}",
                        metadata_json={},
                    )
                    for i in range(4)
                ]

            repo = ChunkRepository(session)
            await repo.replace_for_document(doc.id, _chunks("first"))
            await session.commit()
            assert await repo.list_for_document(doc.id) is not None
            rows = await repo.list_for_document(doc.id)
            assert len(rows) == 4

            # Re-run with different content: exactly the new set remains.
            await repo.replace_for_document(doc.id, _chunks("second"))
            await session.commit()
            rows = await repo.list_for_document(doc.id)
            assert len(rows) == 4
            assert all(r.content.startswith("second") for r in rows)


class TestQueryRepository:
    async def test_record_and_usage_summary(self, session_factory):
        async with session_factory() as session:
            user = await _make_user(session)
            repo = QueryRepository(session)
            await repo.create(
                user_id=user.id,
                query_text="q1",
                document_ids=["doc_a"],
                answer="a",
                latency_ms=100.5,
                input_tokens=10,
                output_tokens=20,
                estimated_cost=0.001,
                model="gpt-4o-mini",
                retrieval_count=10,
                reranked_count=5,
                cache_hit=False,
            )
            await repo.create(
                user_id=user.id,
                query_text="q2",
                document_ids=[],
                answer="b",
                latency_ms=50.0,
                input_tokens=5,
                output_tokens=5,
                estimated_cost=0.0005,
                model="gpt-4o-mini",
                retrieval_count=8,
                reranked_count=4,
                cache_hit=True,
            )
            await session.commit()
            _rows, total = await repo.list_for_user(user.id)
            assert total == 2
            summary = await repo.usage_summary(user.id)
            assert summary["query_count"] == 2
            assert summary["input_tokens"] == 15
            assert summary["output_tokens"] == 25
            assert abs(summary["estimated_cost_usd"] - 0.0015) < 1e-9
