"""Retrieval domain types + strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(slots=True)
class RetrievedChunk:
    """A scored chunk flowing through retrieval -> rerank -> context -> LLM."""

    chunk_id: str  # public chunk id (chk_...)
    document_id: str  # public document id (doc_...)
    page_number: int
    chunk_index: int
    content: str
    score: float = 0.0  # strategy-specific similarity/rank score
    metadata: dict = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalRequest:
    namespace: str  # tenant (user uuid hex) — hard isolation boundary
    query: str
    top_k: int = 10
    document_ids: list[str] | None = None  # public doc ids; None = all user docs
    min_similarity: float = 0.0
    section: str | None = None
    category: str | None = None
    date_range: tuple[str, str] | None = None
    filters: dict | None = None
    doc_version: int | None = None
    document_versions: dict[str, int] | None = None
    embedding_model: str | None = None


class Retriever(ABC):
    """Retrieval strategies are replaceable: dense, keyword, hybrid."""

    name: str = "base"

    @abstractmethod
    async def retrieve(self, request: RetrievalRequest) -> list[RetrievedChunk]: ...
