"""Integration tests: local filesystem storage backend."""

from __future__ import annotations

import pytest

from app.core.exceptions import StorageError
from app.infrastructure.storage.local_storage import LocalFileStorage

pytestmark = pytest.mark.integration


class TestLocalFileStorage:
    async def test_upload_download_roundtrip(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        await store.upload("users/abc/doc.pdf", b"%PDF-1.7 content")
        assert await store.download("users/abc/doc.pdf") == b"%PDF-1.7 content"
        assert await store.exists("users/abc/doc.pdf")

    async def test_overwrite(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        await store.upload("k.bin", b"one")
        await store.upload("k.bin", b"two")
        assert await store.download("k.bin") == b"two"

    async def test_delete_missing_is_noop(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        await store.delete("does-not-exist.bin")

    async def test_path_traversal_blocked(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        with pytest.raises(StorageError):
            await store.upload("../outside.bin", b"evil")
        with pytest.raises(StorageError):
            await store.download("../../etc/passwd")

    async def test_missing_download_raises(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        with pytest.raises(StorageError):
            await store.download("missing.bin")

    async def test_health_check(self, tmp_path):
        store = LocalFileStorage(tmp_path)
        assert await store.health_check() is True
