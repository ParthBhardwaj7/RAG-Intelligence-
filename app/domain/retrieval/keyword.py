"""Keyword (BM25) retrieval over chunk text.

Design note / tradeoff: the BM25 index is built in-memory per query over the
chunks of the requested documents (loaded from PostgreSQL). For per-document
question answering this is fast (a few thousand chunks) and requires zero extra
infrastructure. For corpus-scale keyword search the upgrade path is Postgres
full-text search (tsvector + GIN) behind the same `Retriever` interface — the
swap is local to this module and the application wiring.

`ChunkSource` is injected so the domain layer never touches SQLAlchemy.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(slots=True)
class LoadedChunk:
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    content: str


async def load_chunks_from_db(session: AsyncSession, document_ids: list[str]) -> list[LoadedChunk]:
    """Adapter: fetch chunks by public document ids (`doc_<hex>`)."""
    repo = ChunkRepository(session)
    ids: list[uuid.UUID] = []
    for doc_id in document_ids:
        raw = doc_id.removeprefix("doc_")
        try:
            ids.append(uuid.UUID(hex=raw))
        except ValueError:
            continue
    rows = await repo.list_for_documents(ids)
    return [
        LoadedChunk(
            chunk_id=row.public_id,
            document_id=row.document.public_id if row.document else f"doc_{row.document_id.hex}",
            page_number=row.page_number,
            chunk_index=row.chunk_index,
            content=row.content,
        )
        for row in rows
    ]


class KeywordRetriever(Retriever):
    name = "keyword"

    def __init__(self, chunk_source: Callable[[list[str]], Awaitable[list[LoadedChunk]]]) -> None:
        self._chunk_source = chunk_source

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        doc_ids = request.document_ids or []
        if not doc_ids or not request.query.strip():
            return []
        loaded = await self._chunk_source(doc_ids)
        if not loaded:
            return []
        corpus = [tokenize(c.content) for c in loaded]
        # Empty documents (no alphanumeric tokens) break BM25Okapi; filter them.
        pairs = [(chunk, tokens) for chunk, tokens in zip(loaded, corpus, strict=False) if tokens]
        if not pairs:
            return []
        bm25 = BM25Okapi([tokens for _, tokens in pairs])
        scores = bm25.get_scores(tokenize(request.query))
        ranked = sorted(zip((c for c, _ in pairs), scores, strict=False), key=lambda pair: pair[1], reverse=True)
        results: list[RetrievedChunk] = []
        for chunk, score in ranked[: request.top_k]:
            if score <= 0:
                break
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=float(score),
                    metadata={"retriever": self.name},
                )
            )
        return results


def make_db_chunk_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> Callable[[list[str]], Awaitable[list[LoadedChunk]]]:
    """Bind a session factory into a chunk source callable."""

    async def source(document_ids: list[str]) -> list[LoadedChunk]:
        async with session_factory() as session:
            return await load_chunks_from_db(session, document_ids)

    return source
