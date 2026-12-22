"""Dense (vector) retrieval: query embedding -> kNN over the user's namespace."""

from __future__ import annotations

import os
from typing import Any

import structlog

from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.infrastructure.embeddings.base import EmbeddingProvider
from app.infrastructure.vectorstore.base import VectorStore

logger = structlog.stdlib.get_logger("retrieval.dense")


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, vector_store: VectorStore, embedding_provider: EmbeddingProvider) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        provider = self.embedding_provider
        eval_hooks_on = os.getenv("EVAL_HOOKS_ENABLED", "").lower() in ("true", "1")
        if eval_hooks_on:
            target_model = None
            if hasattr(self.vector_store, "get_collection_metadata"):
                meta = self.vector_store.get_collection_metadata(request.namespace) or {}
                target_model = meta.get("embedding_model")
            req_model = getattr(request, "embedding_model", None)
            default_names = ("deterministic-hash-256", "deterministic:deterministic:256", "deterministic:256", "")
            if req_model and req_model not in default_names:
                target_model = req_model

            if target_model:
                if str(target_model).lower() in ("deterministic", "deterministic-hash-256") and not meta.get(
                    "embedding_model"
                ):
                    from app.infrastructure.embeddings.deterministic_provider import DeterministicEmbeddingProvider

                    provider = DeterministicEmbeddingProvider(256)
                elif any(k in str(target_model).lower() for k in ("bge", "fastembed", "384")):
                    from app.infrastructure.embeddings.fastembed_provider import FastEmbedProvider

                    provider = FastEmbedProvider("BAAI/bge-small-en-v1.5", 384)
                elif "deterministic" in str(target_model).lower():
                    from app.infrastructure.embeddings.deterministic_provider import DeterministicEmbeddingProvider

                    provider = DeterministicEmbeddingProvider(256)
        embedding = await provider.embed_query(request.query)
        search_kwargs: dict[str, Any] = {
            "namespace": request.namespace,
            "query_vector": embedding.vectors[0],
            "top_k": request.top_k,
            "document_ids": request.document_ids,
        }
        if request.doc_version is not None:
            search_kwargs["doc_version"] = request.doc_version
        if request.document_versions is not None:
            search_kwargs["document_versions"] = request.document_versions
        try:
            hits = await self.vector_store.similarity_search(**search_kwargs)
        except TypeError:
            search_kwargs.pop("doc_version", None)
            search_kwargs.pop("document_versions", None)
            hits = await self.vector_store.similarity_search(**search_kwargs)
        results: list[RetrievedChunk] = []
        for hit in hits:
            if request.min_similarity > 0 and hit.score < request.min_similarity:
                continue
            meta = hit.metadata
            chunk_doc_id = str(meta.get("document_id", ""))
            chunk_version = int(meta.get("doc_version", 1))

            # Strict version isolation: filter out non-active version chunks
            if request.doc_version is not None and chunk_version != request.doc_version:
                continue
            if (
                request.document_versions
                and chunk_doc_id in request.document_versions
                and chunk_version != request.document_versions[chunk_doc_id]
            ):
                continue

            if request.section and meta.get("section") != request.section:
                continue
            if request.category and meta.get("category") != request.category:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=hit.id,
                    document_id=chunk_doc_id,
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    content=hit.text,
                    score=hit.score,
                    metadata=dict(meta),
                )
            )
        logger.debug("dense_retrieval_complete", hits=len(results), top_k=request.top_k)
        return results
