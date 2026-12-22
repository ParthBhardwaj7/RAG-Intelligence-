"""Keyword (BM25) retrieval over chunk text.

Design note / tradeoff: the BM25 index is built in-memory per query over the
chunks of the requested documents (loaded from PostgreSQL). For per-document
question answering this is fast (a few thousand chunks) and requires zero extra
infrastructure. For corpus-scale keyword search the upgrade path is Postgres
full-text search (tsvector + GIN) behind the same `Retriever` interface — the
swap is local to this module and the application wiring.

`ChunkSource` is injected so the domain layer never touches SQLAlchemy.

Scope: with explicit `document_ids` BM25 runs over those documents (already
authorized by the query service). With no ids, which is the default "search all
my documents" query, it runs over every READY document of the tenant named by
`request.namespace` (the user's uuid hex), so hybrid search keeps its keyword
leg instead of silently degrading to dense-only.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from rank_bm25 import BM25Okapi
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.domain.retrieval.base import RetrievalRequest, RetrievedChunk, Retriever
from app.infrastructure.database.models import Chunk
from app.infrastructure.database.repositories.chunk_repository import ChunkRepository

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class _BM25(BM25Okapi):
    """BM25 with the Lucene/Elasticsearch IDF, log(1 + (N - n + 0.5) / (n + 0.5)).

    rank_bm25's Okapi IDF, log((N - n + 0.5) / (n + 0.5)), is zero or negative
    for any term found in half or more of the chunks. On small corpora (a user
    with one or two short documents) every matching term lands there, all
    scores come out <= 0 and keyword search returns nothing. The Lucene form
    is always positive and keeps the same ordering on larger corpora.
    """

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))
        self.average_idf = sum(self.idf.values()) / len(self.idf) if self.idf else 0.0


@dataclass(slots=True)
class LoadedChunk:
    chunk_id: str
    document_id: str
    page_number: int
    chunk_index: int
    content: str


ChunkSource = Callable[[list[str]], Awaitable[list[LoadedChunk]]]
NamespaceChunkSource = Callable[[str], Awaitable[list[LoadedChunk]]]


def _to_loaded(rows: list[Chunk]) -> list[LoadedChunk]:
    return [
        LoadedChunk(
            chunk_id=row.public_id,
            document_id=f"doc_{row.document_id.hex}",
            page_number=row.page_number,
            chunk_index=row.chunk_index,
            content=row.content,
        )
        for row in rows
    ]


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
    return _to_loaded(await repo.list_for_documents(ids))


async def load_namespace_chunks_from_db(session: AsyncSession, namespace: str) -> list[LoadedChunk]:
    """Adapter: every READY, active-version chunk of the tenant `namespace`.

    The namespace is the user's uuid hex. Anything else (e.g. an eval-only
    `rag_eval_*` collection, which has no rows in Postgres) yields nothing.
    """
    try:
        user_id = uuid.UUID(hex=namespace)
    except ValueError:
        return []
    return _to_loaded(await ChunkRepository(session).list_ready_for_user(user_id))


class KeywordRetriever(Retriever):
    name = "keyword"

    def __init__(self, chunk_source: ChunkSource, namespace_source: NamespaceChunkSource | None = None) -> None:
        self._chunk_source = chunk_source
        self._namespace_source = namespace_source

    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]:
        if not request.query.strip():
            return []
        doc_ids = request.document_ids or []
        if doc_ids:
            loaded = await self._chunk_source(doc_ids)
        elif self._namespace_source is not None and request.namespace:
            # No filter means "all of this user's documents" (RetrievalRequest contract).
            loaded = await self._namespace_source(request.namespace)
        else:
            return []
        if not loaded:
            return []
        corpus = [tokenize(c.content) for c in loaded]
        # Empty documents (no alphanumeric tokens) break BM25Okapi; filter them.
        pairs = [(chunk, tokens) for chunk, tokens in zip(loaded, corpus, strict=False) if tokens]
        if not pairs:
            return []
        bm25 = _BM25([tokens for _, tokens in pairs])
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


def make_db_chunk_source(session_factory: async_sessionmaker[AsyncSession]) -> ChunkSource:
    """Bind a session factory into a chunk source callable."""

    async def source(document_ids: list[str]) -> list[LoadedChunk]:
        async with session_factory() as session:
            return await load_chunks_from_db(session, document_ids)

    return source


def make_db_namespace_chunk_source(session_factory: async_sessionmaker[AsyncSession]) -> NamespaceChunkSource:
    """Bind a session factory into a tenant-wide (no document filter) chunk source."""

    async def source(namespace: str) -> list[LoadedChunk]:
        async with session_factory() as session:
            return await load_namespace_chunks_from_db(session, namespace)

    return source
