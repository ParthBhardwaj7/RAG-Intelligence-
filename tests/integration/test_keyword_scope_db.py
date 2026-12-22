"""Tenant-wide chunk loading for keyword search: tenant isolation, READY only,
and the blue/green active_version rule."""

from __future__ import annotations

import uuid

import pytest

from app.domain.retrieval.keyword import load_namespace_chunks_from_db
from app.infrastructure.database.models import Chunk, Document, DocumentStatus, User
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository

pytestmark = pytest.mark.integration


def _user() -> User:
    return User(email=f"{uuid.uuid4().hex[:10]}@example.com", password_hash="x" * 60)


def _document(user: User, status: DocumentStatus, active_version: int = 1) -> Document:
    return Document(
        user=user,
        filename="f.pdf",
        storage_key=f"k-{uuid.uuid4().hex}",
        content_hash=uuid.uuid4().hex,
        file_size=1,
        status=status,
        active_version=active_version,
    )


def _chunk(document: Document, content: str, *, version: int = 1, index: int = 0) -> Chunk:
    return Chunk(
        document=document,
        page_number=1,
        chunk_index=index,
        doc_version=version,
        content_hash=uuid.uuid4().hex,
        content=content,
    )


async def test_list_ready_for_user_enforces_tenant_status_and_active_version(clean_db, session_factory):
    async with session_factory() as session:
        alice, bob = _user(), _user()
        reindexed = _document(alice, DocumentStatus.READY, active_version=2)
        processing = _document(alice, DocumentStatus.PROCESSING)
        failed = _document(alice, DocumentStatus.FAILED)
        foreign = _document(bob, DocumentStatus.READY)
        session.add_all(
            [
                alice,
                bob,
                _chunk(reindexed, "old version text", version=1),
                _chunk(reindexed, "active version text", version=2),
                _chunk(reindexed, "staged next version text", version=3),
                _chunk(processing, "still processing text"),
                _chunk(failed, "failed document text"),
                _chunk(foreign, "bob secret text"),
            ]
        )
        await session.commit()

        rows = await ChunkRepository(session).list_ready_for_user(alice.id)
        assert [row.content for row in rows] == ["active version text"]

        loaded = await load_namespace_chunks_from_db(session, alice.id.hex)
        assert [c.content for c in loaded] == ["active version text"]
        assert {c.document_id for c in loaded} == {reindexed.public_id}

        bob_loaded = await load_namespace_chunks_from_db(session, bob.id.hex)
        assert [c.content for c in bob_loaded] == ["bob secret text"]


async def test_non_tenant_namespace_loads_nothing(clean_db, session_factory):
    async with session_factory() as session:
        assert await load_namespace_chunks_from_db(session, "rag_eval_benchmark") == []
        assert await load_namespace_chunks_from_db(session, uuid.uuid4().hex) == []
