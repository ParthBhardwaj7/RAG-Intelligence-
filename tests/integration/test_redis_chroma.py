"""Integration tests: Redis Streams queue, caches, rate limiter against real
Redis; vector store against real ChromaDB."""

from __future__ import annotations

import uuid

import pytest

from app.infrastructure.queue.redis_stream_queue import RedisStreamQueue

pytestmark = pytest.mark.integration


@pytest.fixture()
def queue(redis_client, settings):
    return RedisStreamQueue(
        redis_client,
        stream_key=f"test:stream:{uuid.uuid4().hex[:8]}",
        consumer_group="test-group",
        retry_zset_key=f"test:retry:{uuid.uuid4().hex[:8]}",
    )


class TestRedisStreamQueue:
    async def test_enqueue_claim_ack_roundtrip(self, queue):
        await queue.ensure_group()
        msg_id = await queue.enqueue({"job_id": "job_abc", "document_id": "doc_123"})
        assert msg_id
        messages = await queue.claim("consumer-1", count=10, block_ms=100)
        assert len(messages) == 1
        assert messages[0].data["job_id"] == "job_abc"
        assert messages[0].data["document_id"] == "doc_123"
        await queue.ack(messages[0].id)
        assert await queue.claim("consumer-1", count=10, block_ms=50) == []

    async def test_consumer_groups_isolate_deliveries(self, queue):
        await queue.ensure_group()
        await queue.enqueue({"n": 1})
        first = await queue.claim("consumer-a", count=1, block_ms=100)
        second = await queue.claim("consumer-b", count=1, block_ms=100)
        assert len(first) == 1 and len(second) == 0, "each message is delivered to exactly one consumer"

    async def test_scheduled_retry_is_hidden_until_due(self, queue):
        import time

        await queue.ensure_group()
        await queue.enqueue_at({"job_id": "job_r", "attempt": 1}, time.time() + 3600)
        # Not due yet -> nothing claimable.
        await queue.poll_due(now_epoch=time.time())
        assert await queue.claim("c", count=5, block_ms=50) == []
        # Due now -> moved onto the stream and claimable.
        await queue.enqueue_at({"job_id": "job_r2", "attempt": 1}, time.time() - 1)
        moved = await queue.poll_due(now_epoch=time.time())
        assert moved == 1
        messages = await queue.claim("c", count=5, block_ms=100)
        assert messages[0].data["job_id"] == "job_r2"

    async def test_stale_messages_reclaimed(self, queue):
        await queue.ensure_group()
        await queue.enqueue({"job_id": "job_s"})
        messages = await queue.claim("ghost-consumer", count=1, block_ms=100)
        assert len(messages) == 1
        # Not idle long enough yet.
        none = await queue.reclaim_stale("c", idle_ms=60_000)
        # Simulate a dead consumer: force idle time by rewriting min_idle to 0.
        stale = await queue.reclaim_stale("c", idle_ms=0)
        assert all(isinstance(m.data, dict) for m in stale)
        assert len(none) == 0 and len(stale) == 1
        assert stale[0].data["job_id"] == "job_s"

    async def test_depth_counts_pending(self, queue):
        await queue.ensure_group()
        assert await queue.depth() == 0
        await queue.enqueue({"a": 1})
        assert await queue.depth() >= 1


class TestEmbeddingCache:
    async def test_roundtrip_many(self, redis_client, settings):
        from app.infrastructure.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache(redis_client, settings.ingest)
        vectors = {"h1": [0.1, 0.2], "h2": [0.3, 0.4]}
        await cache.set_many("m1", vectors)
        found = await cache.get_many("m1", ["h1", "h2", "h3"])
        assert found == vectors

    async def test_missing_keys_empty(self, redis_client, settings):
        from app.infrastructure.cache.embedding_cache import EmbeddingCache

        cache = EmbeddingCache(redis_client, settings.ingest)
        assert await cache.get_many("m1", ["nope"]) == {}


class TestQueryCacheRedis:
    async def test_set_get_expiry_semantics(self, redis_client, settings):
        from app.infrastructure.cache.query_cache import QueryCache

        cache = QueryCache(redis_client, settings.cache)
        key = cache.build_key(
            user_id="u1",
            query="q",
            document_ids=["doc_a"],
            document_hashes=["h1"],
            retrieval=settings.retrieval,
            model="m",
        )
        await cache.set(key, {"answer": "a", "sources": [1]})
        assert (await cache.get(key))["answer"] == "a"
        assert await cache.get("cache:query:missing") is None


class TestChromaVectorStore:
    async def test_add_search_delete_roundtrip(self, chroma_store):
        ns = uuid.uuid4().hex  # unique tenant namespace
        from app.infrastructure.vectorstore.base import VectorRecord

        records = [
            VectorRecord(
                id="chk_a",
                text="Photosynthesis converts sunlight into glucose.",
                metadata={"document_id": "doc_1", "page_number": 1, "chunk_index": 0, "filename": "bio.pdf"},
            ),
            VectorRecord(
                id="chk_b",
                text="Quarterly revenue grew by four percent.",
                metadata={"document_id": "doc_1", "page_number": 2, "chunk_index": 1, "filename": "bio.pdf"},
            ),
        ]
        # Deterministic provider embeddings give lexical-semantic behaviour.
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )

        embedder = DeterministicEmbeddingProvider(dimensions=256)
        vectors = (await embedder.embed_documents([r.text for r in records])).vectors
        await chroma_store.add_documents(ns, records, vectors)
        assert await chroma_store.count(ns) == 2

        query_vec = (await embedder.embed_query("photosynthesis glucose sunlight")).vectors[0]
        hits = await chroma_store.similarity_search(ns, query_vec, top_k=2)
        assert len(hits) == 2
        assert hits[0].id == "chk_a", "most similar chunk must rank first"

        # Document-scoped deletion.
        deleted = await chroma_store.delete_document(ns, "doc_1")
        assert deleted == 2
        assert await chroma_store.count(ns) == 0

    async def test_metadata_filter_by_document(self, chroma_store):
        ns = uuid.uuid4().hex
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )
        from app.infrastructure.vectorstore.base import VectorRecord

        embedder = DeterministicEmbeddingProvider(dimensions=256)
        records = [
            VectorRecord(
                id=f"chk_{i}",
                text=f"content number {i} about finance",
                metadata={"document_id": f"doc_{i % 2}", "page_number": i, "chunk_index": i, "filename": "f.pdf"},
            )
            for i in range(4)
        ]
        vectors = (await embedder.embed_documents([r.text for r in records])).vectors
        await chroma_store.add_documents(ns, records, vectors)
        hits = await chroma_store.similarity_search(ns, vectors[0], top_k=10, document_ids=["doc_1"])
        assert hits and all(h.metadata["document_id"] == "doc_1" for h in hits)

    async def test_tenant_isolation_structural(self, chroma_store):
        """Data written under namespace A must be invisible from namespace B."""
        from app.infrastructure.embeddings.deterministic_provider import (
            DeterministicEmbeddingProvider,
        )
        from app.infrastructure.vectorstore.base import VectorRecord

        ns_a, ns_b = uuid.uuid4().hex, uuid.uuid4().hex
        embedder = DeterministicEmbeddingProvider(dimensions=256)
        record = VectorRecord(
            id="chk_secret",
            text="user A private data",
            metadata={"document_id": "doc_a", "page_number": 1, "chunk_index": 0},
        )
        vectors = (await embedder.embed_documents([record.text])).vectors
        await chroma_store.add_documents(ns_a, [record], vectors)
        assert await chroma_store.count(ns_b) == 0
        hits = await chroma_store.similarity_search(ns_b, vectors[0], top_k=5)
        assert hits == []

    async def test_invalid_namespace_rejected(self, chroma_store):
        from app.core.exceptions import VectorStoreError

        with pytest.raises(VectorStoreError):
            await chroma_store.count("../../evil")
