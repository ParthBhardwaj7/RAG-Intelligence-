"""Keyword (BM25) scope: explicit document ids vs. "all my documents"."""

from __future__ import annotations

from app.domain.retrieval.base import RetrievalRequest
from app.domain.retrieval.keyword import KeywordRetriever, LoadedChunk


def _loaded(chunk_id: str, document_id: str, content: str) -> LoadedChunk:
    return LoadedChunk(chunk_id=chunk_id, document_id=document_id, page_number=1, chunk_index=0, content=content)


class _Sources:
    def __init__(self) -> None:
        self.by_ids: list[list[str]] = []
        self.by_namespace: list[str] = []

    async def chunks(self, document_ids: list[str]) -> list[LoadedChunk]:
        self.by_ids.append(list(document_ids))
        return [_loaded("chk_explicit", document_ids[0], "revenue grew to 4.2 billion")]

    async def namespace(self, namespace: str) -> list[LoadedChunk]:
        self.by_namespace.append(namespace)
        return [
            _loaded("chk_rev", "doc_a", "total revenue was 4.2 billion dollars"),
            _loaded("chk_other", "doc_b", "the eiffel tower is in paris"),
        ]


async def test_no_document_filter_searches_the_tenant_namespace():
    sources = _Sources()
    retriever = KeywordRetriever(sources.chunks, namespace_source=sources.namespace)

    for document_ids in (None, []):
        hits = await retriever.retrieve(
            RetrievalRequest(namespace="tenant-a", query="total revenue", document_ids=document_ids)
        )
        assert [hit.chunk_id for hit in hits] == ["chk_rev"]

    assert sources.by_namespace == ["tenant-a", "tenant-a"]
    assert sources.by_ids == []


async def test_explicit_document_ids_keep_the_document_scope():
    sources = _Sources()
    retriever = KeywordRetriever(sources.chunks, namespace_source=sources.namespace)

    hits = await retriever.retrieve(RetrievalRequest(namespace="tenant-a", query="revenue", document_ids=["doc_x"]))

    assert [hit.chunk_id for hit in hits] == ["chk_explicit"]
    assert sources.by_ids == [["doc_x"]]
    assert sources.by_namespace == []


async def test_without_a_namespace_source_an_unfiltered_query_returns_nothing():
    sources = _Sources()
    retriever = KeywordRetriever(sources.chunks)

    assert await retriever.retrieve(RetrievalRequest(namespace="tenant-a", query="revenue")) == []
    assert sources.by_ids == []


async def test_blank_query_does_not_load_chunks():
    sources = _Sources()
    retriever = KeywordRetriever(sources.chunks, namespace_source=sources.namespace)

    assert await retriever.retrieve(RetrievalRequest(namespace="tenant-a", query="   ")) == []
    assert sources.by_namespace == []
