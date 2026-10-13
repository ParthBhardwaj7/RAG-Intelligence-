"""Dense (vector) retrieval: query embedding -> kNN over the user's namespace."""

from __future__ import annotations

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
        embedding = await self.embedding_provider.embed_query(request.query)
        hits = await self.vector_store.similarity_search(
            namespace=request.namespace,
            query_vector=embedding.vectors[0],
            top_k=request.top_k,
            document_ids=request.document_ids,
        )
        results: list[RetrievedChunk] = []
        for hit in hits:
            if request.min_similarity > 0 and hit.score < request.min_similarity:
                continue
            meta = hit.metadata
            results.append(
                RetrievedChunk(
                    chunk_id=hit.id,
                    document_id=str(meta.get("document_id", "")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    content=hit.text,
                    score=hit.score,
                    metadata=dict(meta),
                )
            )
        logger.debug("dense_retrieval_complete", hits=len(results), top_k=request.top_k)
        return results
