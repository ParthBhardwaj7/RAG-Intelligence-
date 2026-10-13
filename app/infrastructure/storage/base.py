"""Object storage abstraction.

Production uses S3-compatible storage (AWS S3, Cloudflare R2, MinIO); local
development and tests use the filesystem or in-memory implementations. Only the
storage *key* is persisted in PostgreSQL — never file contents.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ObjectStorage(ABC):
    """Interface for durable PDF blob storage."""

    @abstractmethod
    async def upload(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        """Store bytes under `key`. Overwrites are allowed (same key = same doc)."""

    @abstractmethod
    async def download(self, key: str) -> bytes:
        """Return the object's bytes. Raises StorageError if missing."""

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete the object. Missing objects must NOT raise."""

    @abstractmethod
    async def exists(self, key: str) -> bool: ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Cheap readiness probe of the storage backend."""
