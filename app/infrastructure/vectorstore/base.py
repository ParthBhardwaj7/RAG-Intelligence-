"""Vector store abstraction and record types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(slots=True)
class VectorRecord:
    """A chunk + embedding ready for indexing."""

    id: str  # chunk public id (chk_...)
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(slots=True)
class ScoredChunk:
    """A retrieval hit."""

    id: str
    text: str
    score: float  # similarity in [0, 2]; higher is better
    distance: float  # raw vector-store distance
    metadata: dict = field(default_factory=dict)


class VectorStore(ABC):
    """Interface for vector stores. `namespace` is the tenant (user) boundary:
    implementations MUST keep data from different namespaces unreachable."""

    @abstractmethod
    async def add_documents(self, namespace: str, records: list[VectorRecord], vectors: list[list[float]]) -> None: ...

    @abstractmethod
    async def similarity_search(
        self,
        namespace: str,
        query_vector: list[float],
        *,
        top_k: int = 10,
        document_ids: list[str] | None = None,
        doc_version: int | None = None,
        document_versions: dict[str, int] | None = None,
    ) -> list[ScoredChunk]: ...

    @abstractmethod
    async def delete_document(self, namespace: str, document_id: str) -> int: ...

    @abstractmethod
    async def delete_older_versions(self, namespace: str, document_id: str, keep_version: int) -> int:
        """Blue/Green vector cleanup: prune chunks of older versions, keeping `keep_version` intact."""
        ...

    @abstractmethod
    async def get_document_chunks(
        self, namespace: str, document_id: str, doc_version: int | None = None
    ) -> list[dict]:
        """Fetch chunk metadata and IDs belonging specifically to document_id (and optional doc_version)."""
        ...

    @abstractmethod
    async def count_document_chunks(
        self, namespace: str, document_id: str, doc_version: int | None = None
    ) -> int:
        """Count vectors indexed for a specific document (and optional doc_version), isolated from other docs."""
        ...

    @abstractmethod
    async def count(self, namespace: str) -> int: ...

    @abstractmethod
    async def health_check(self) -> bool: ...
