"""ChromaDB-backed vector store.

Tenant isolation is enforced *structurally*: one collection per user
(`{prefix}_{user_hex}`), so even a buggy filter cannot leak another user's
chunks. Chroma's client is synchronous — every call is wrapped in
`asyncio.to_thread` to keep the event loop free.

Cosine space is configured explicitly so `distance` is comparable across
embedding providers.
"""

from __future__ import annotations

import asyncio
import os
import re
from typing import Any

import structlog

from app.core.config import ChromaSettings
from app.core.exceptions import VectorStoreError
from app.infrastructure.embeddings.identity import embedding_fingerprint
from app.infrastructure.vectorstore.base import ScoredChunk, VectorRecord, VectorStore

logger = structlog.stdlib.get_logger("vectorstore.chroma")

_SAFE_NS = re.compile(r"^[a-f0-9]{32}$")  # user uuid hex


class ChromaVectorStore(VectorStore):
    def __init__(self, client: Any | None, settings: ChromaSettings) -> None:
        self.settings = settings
        self._collections: dict[str, Any] = {}
        # Client creation is deferred: Chroma's HttpClient connects eagerly, and
        # the API must boot (degraded) even while Chroma is down.
        self._client: Any | None = client
        self._fingerprint = settings.embedding_fingerprint

    @classmethod
    def from_settings(cls, settings: ChromaSettings) -> ChromaVectorStore:
        return cls(None, settings)

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        def _connect() -> Any:
            import chromadb

            if self.settings.mode == "http":
                return chromadb.HttpClient(host=self.settings.host, port=self.settings.port)
            return chromadb.PersistentClient(path=self.settings.persist_dir)

        client = _connect()
        self._client = client
        self._connected = True
        return client

    def set_embedding_identity(self, model_name: str, dimensions: int) -> None:
        """Separate collections per embedding model and dimension."""
        self._fingerprint = embedding_fingerprint(model_name, dimensions)

    def get_collection_metadata(self, namespace: str) -> dict[str, Any]:
        try:
            client = self._ensure_client()
            name = self._namespace_collection_name(namespace)
            col = client.get_collection(name)
            return dict(col.metadata or {})
        except Exception:
            return {}

    def _namespace_collection_name(self, namespace: str) -> str:
        eval_hooks_on = os.getenv("EVAL_HOOKS_ENABLED", "").lower() in ("true", "1")
        if eval_hooks_on and re.match(r"^rag_eval_[a-z0-9_]{1,64}$", namespace):
            return namespace
        if not _SAFE_NS.match(namespace):
            raise VectorStoreError("Invalid namespace", safe_detail="Invalid tenant namespace")
        base = f"{self.settings.collection_prefix}_{namespace}"
        if self._fingerprint:
            return f"{base}_{self._fingerprint}"
        return base

    async def _get_collection(self, namespace: str) -> Any:
        name = self._namespace_collection_name(namespace)
        if name in self._collections:
            return self._collections[name]

        def _get_or_create() -> Any:
            client = self._ensure_client()
            return client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

        try:
            collection = await asyncio.to_thread(_get_or_create)
        except Exception as exc:
            logger.error("chroma_collection_failed", collection=name, error=exc.__class__.__name__)
            raise VectorStoreError(
                "Vector store unavailable", safe_detail="Vector store is temporarily unavailable"
            ) from exc
        self._collections[name] = collection
        return collection

    @staticmethod
    def _clean_metadata(metadata: dict) -> dict:
        """Chroma metadata values must be str/int/float/bool."""
        cleaned: dict = {}
        for k, v in metadata.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                cleaned[k] = v
            else:
                cleaned[k] = str(v)
        return cleaned

    async def add_documents(self, namespace: str, records: list[VectorRecord], vectors: list[list[float]]) -> None:
        if len(records) != len(vectors):
            raise VectorStoreError("Records/vectors length mismatch")
        if not records:
            return
        collection = await self._get_collection(namespace)
        logger.info(
            "chroma_search_inspect",
            collection_name=self._namespace_collection_name(namespace),
            count=collection.count(),
            namespace=namespace,
        )

        def _add() -> None:
            # Upsert makes ingestion idempotent: re-running a job rewrites the
            # same chunk ids instead of duplicating them.
            collection.upsert(
                ids=[r.id for r in records],
                documents=[r.text for r in records],
                metadatas=[self._clean_metadata(r.metadata) for r in records],
                embeddings=vectors,
            )

        try:
            await asyncio.to_thread(_add)
        except Exception as exc:
            logger.error("chroma_upsert_failed", error=exc.__class__.__name__, count=len(records))
            raise VectorStoreError("Failed to index chunks", safe_detail="Vector indexing failed") from exc

    async def similarity_search(
        self,
        namespace: str,
        query_vector: list[float],
        *,
        top_k: int = 10,
        document_ids: list[str] | None = None,
        doc_version: int | None = None,
        document_versions: dict[str, int] | None = None,
    ) -> list[ScoredChunk]:
        collection = await self._get_collection(namespace)
        where: dict | None = None
        if document_ids:
            where = {"document_id": {"$in": list(document_ids)}}

        def _query() -> Any:
            return collection.query(
                query_embeddings=[query_vector],
                n_results=min(top_k * 2 if (doc_version or document_versions) else top_k, collection.count() or 1),
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        try:
            raw = await asyncio.to_thread(_query)
        except Exception as exc:
            self._collections.pop(self._namespace_collection_name(namespace), None)
            logger.error("chroma_query_failed", error=exc.__class__.__name__, detail=str(exc))
            raise VectorStoreError(
                "Vector search failed", safe_detail="Vector search is temporarily unavailable"
            ) from exc

        ids = raw.get("ids", [[]])[0]
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        results: list[ScoredChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, dists, strict=False):
            meta_dict = dict(meta or {})
            chunk_doc_id = str(meta_dict.get("document_id", ""))
            chunk_version = int(meta_dict.get("doc_version", 1))

            # Version isolation: enforce active_version boundary
            if doc_version is not None and chunk_version != doc_version:
                continue
            if (
                document_versions
                and chunk_doc_id in document_versions
                and chunk_version != document_versions[chunk_doc_id]
            ):
                continue

            similarity = 1.0 - float(dist)
            results.append(
                ScoredChunk(id=chunk_id, text=text or "", score=similarity, distance=float(dist), metadata=meta_dict)
            )
            if len(results) >= top_k:
                break
        return results

    async def delete_document(self, namespace: str, document_id: str) -> int:
        collection = await self._get_collection(namespace)
        before = collection.count()

        def _delete() -> None:
            collection.delete(where={"document_id": document_id})

        try:
            await asyncio.to_thread(_delete)
        except Exception as exc:
            logger.error("chroma_delete_failed", error=exc.__class__.__name__)
            raise VectorStoreError("Failed to delete document vectors") from exc
        after = collection.count()
        return max(0, before - after)

    async def delete_older_versions(self, namespace: str, document_id: str, keep_version: int) -> int:
        """Blue/Green vector cleanup: prune chunks of older versions, keeping `keep_version` intact."""
        collection = await self._get_collection(namespace)
        before = collection.count()

        def _delete() -> None:
            data = collection.get(where={"document_id": document_id}, include=["metadatas"])
            ids_to_delete = []
            for item_id, meta in zip(data.get("ids", []), data.get("metadatas", []), strict=False):
                item_version = int((meta or {}).get("doc_version", 1))
                if item_version < keep_version:
                    ids_to_delete.append(item_id)
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)

        try:
            await asyncio.to_thread(_delete)
        except Exception as exc:
            logger.error("chroma_delete_older_versions_failed", error=exc.__class__.__name__)
            raise VectorStoreError("Failed to prune old versions") from exc
        after = collection.count()
        return max(0, before - after)

    async def get_document_chunks(self, namespace: str, document_id: str, doc_version: int | None = None) -> list[dict]:
        """Fetch chunk metadata and IDs belonging specifically to document_id (and optional doc_version)."""
        collection = await self._get_collection(namespace)

        def _get() -> list[dict]:
            where = {"document_id": document_id}
            data = collection.get(where=where, include=["metadatas", "documents"])
            items: list[dict] = []
            ids = data.get("ids", [])
            metas = data.get("metadatas", [])
            docs = data.get("documents", [])
            for i, chunk_id in enumerate(ids):
                meta = metas[i] if i < len(metas) else {}
                item_version = int((meta or {}).get("doc_version", 1))
                if doc_version is not None and item_version != doc_version:
                    continue
                items.append(
                    {
                        "id": chunk_id,
                        "metadata": meta,
                        "text": docs[i] if i < len(docs) else "",
                    }
                )
            return items

        try:
            return await asyncio.to_thread(_get)
        except Exception as exc:
            logger.error("chroma_get_document_chunks_failed", error=exc.__class__.__name__)
            return []

    async def count_document_chunks(self, namespace: str, document_id: str, doc_version: int | None = None) -> int:
        """Count vectors indexed specifically for document_id (isolated from other docs)."""
        chunks = await self.get_document_chunks(namespace, document_id, doc_version=doc_version)
        return len(chunks)

    async def count(self, namespace: str) -> int:
        collection = await self._get_collection(namespace)

        def _count() -> int:
            return collection.count()

        try:
            return await asyncio.to_thread(_count)
        except Exception as exc:
            raise VectorStoreError("Vector store unavailable") from exc

    async def health_check(self) -> bool:
        def _beat() -> bool:
            client = self._ensure_client()
            client.heartbeat()
            return True

        try:
            return await asyncio.to_thread(_beat)
        except Exception:
            return False
