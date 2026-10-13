"""Local filesystem storage (development / tests only)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.core.exceptions import StorageError
from app.infrastructure.storage.base import ObjectStorage


class LocalFileStorage(ObjectStorage):
    """Stores objects under a root directory.

    Keys are validated to prevent path traversal before touching the filesystem.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        # Normalise and refuse traversal outside the root.
        candidate = (self.root / key).resolve()
        if not str(candidate).startswith(str(self.root)):
            raise StorageError("Invalid storage key", safe_detail="Invalid storage key")
        return candidate

    async def upload(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        path = self._resolve(key)

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)

        try:
            await asyncio.to_thread(_write)
        except OSError as exc:
            raise StorageError(f"Failed to store object: {exc.__class__.__name__}") from exc

    async def download(self, key: str) -> bytes:
        path = self._resolve(key)

        def _read() -> bytes:
            return path.read_bytes()

        try:
            return await asyncio.to_thread(_read)
        except FileNotFoundError as exc:
            raise StorageError("Object not found", safe_detail="Stored object not found") from exc
        except OSError as exc:
            raise StorageError(f"Failed to read object: {exc.__class__.__name__}") from exc

    async def delete(self, key: str) -> None:
        path = self._resolve(key)

        def _delete() -> None:
            path.unlink(missing_ok=True)

        await asyncio.to_thread(_delete)

    async def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    async def health_check(self) -> bool:
        try:
            probe = self.root / ".health"
            await asyncio.to_thread(probe.write_bytes, b"ok")
            return True
        except OSError:
            return False
