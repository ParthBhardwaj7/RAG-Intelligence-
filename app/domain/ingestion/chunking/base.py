"""Chunking strategy interface and chunk model."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(slots=True)
class ChunkData:
    """A chunk ready for persistence + embedding."""

    document_id: str  # public document id (doc_...)
    chunk_index: int
    page_number: int
    content: str
    content_hash: str
    chunk_id: str  # deterministic public id — stable across re-ingestion
    metadata: dict = field(default_factory=dict)

    @property
    def token_estimate(self) -> int:
        # ~4 chars per token is the standard cheap estimate for English prose.
        return max(1, len(self.content) // 4)


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def deterministic_chunk_id(document_id: str, chunk_index: int) -> str:
    """Chunk ids derive from (document, position) so re-ingesting the same
    document produces identical vector-store ids — making upserts idempotent."""
    return "chk_" + hashlib.sha256(f"{document_id}:{chunk_index}".encode()).hexdigest()[:32]


class ChunkingStrategy(ABC):
    """Interface all chunkers implement. Adding SemanticChunker or
    ParentChildChunker later means adding a subclass — nothing else changes."""

    name: str = "base"

    @abstractmethod
    def chunk(
        self, document_id: str, pages: list[tuple[int, str]], *, filename: str = "document.pdf"
    ) -> list[ChunkData]:
        """Chunk (page_number, text) pairs into ChunkData objects.

        Implementations must produce contiguous `chunk_index` values starting
        at 0 and attach the source `page_number` to every chunk.
        """

    def _make_chunk(
        self, document_id: str, chunk_index: int, page_number: int, content: str, filename: str
    ) -> ChunkData:
        content = content.strip()
        return ChunkData(
            document_id=document_id,
            chunk_index=chunk_index,
            page_number=page_number,
            content=content,
            content_hash=hash_content(content),
            chunk_id=deterministic_chunk_id(document_id, chunk_index),
            metadata={
                "filename": filename,
                "chunking_strategy": self.name,
            },
        )
