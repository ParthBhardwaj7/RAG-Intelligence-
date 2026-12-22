"""Worker recovery and the S3 adapter with a mocked client."""

from __future__ import annotations

import pytest

from app.core.exceptions import StorageError
from tests.conftest import auth_headers, make_pdf, register_and_login, upload_pdf
from tests.e2e.test_full_flow import _corrupt_stored_blob, _upload_and_wait_ready

pytestmark = pytest.mark.integration


class _Body:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class _S3Client:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    def put_object(self, **kwargs) -> None:
        if self.fail:
            raise RuntimeError("bucket unavailable")
        self.objects[kwargs["Key"]] = kwargs["Body"]

    def get_object(self, **kwargs) -> dict:
        return {"Body": _Body(self.objects[kwargs["Key"]])}

    def delete_object(self, **kwargs) -> None:
        self.deleted.append(kwargs["Key"])
        self.objects.pop(kwargs["Key"], None)


class TestS3Storage:
    async def test_put_get_delete_roundtrip(self, monkeypatch):
        import boto3

        client = _S3Client()
        monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
        from app.infrastructure.storage.s3_storage import S3Storage

        storage = S3Storage(bucket="docs", access_key_id="key", secret_access_key="secret")
        await storage.upload("users/a/file.pdf", b"%PDF-1.4", content_type="application/pdf")
        assert await storage.download("users/a/file.pdf") == b"%PDF-1.4"
        await storage.delete("users/a/file.pdf")
        assert client.deleted == ["users/a/file.pdf"]
        assert "users/a/file.pdf" not in client.objects

    async def test_failed_put_maps_to_storage_error(self, monkeypatch):
        import boto3

        monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: _S3Client(fail=True))
        from app.infrastructure.storage.s3_storage import S3Storage

        storage = S3Storage(bucket="docs", access_key_id="key", secret_access_key="secret")
        with pytest.raises(StorageError):
            await storage.upload("users/a/file.pdf", b"%PDF-1.4")


class TestWorkerEdges:
    async def test_corrupt_pdf_fails_and_a_second_run_does_not_duplicate_chunks(self, api_app, tmp_path):
        client, container, _llm = api_app
        _, token = await register_and_login(client)
        pdf = make_pdf(["Idempotent revenue paragraph. " * 30], tmp_path / "once.pdf").read_bytes()
        doc_id = await _upload_and_wait_ready(client, container, token, pdf, filename="once.pdf")
        detail = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        chunk_count = detail.json()["chunk_count"]
        assert chunk_count > 0

        status = await client.get(f"/api/v1/documents/{doc_id}/status", headers=auth_headers(token))
        await container.queue.enqueue({"job_id": status.json()["job"]["job_id"], "document_id": doc_id, "attempt": 1})
        await container.worker.drain_once()
        again = await client.get(f"/api/v1/documents/{doc_id}", headers=auth_headers(token))
        assert again.json()["status"] == "READY"
        assert again.json()["chunk_count"] == chunk_count

        other = make_pdf(["A second document that will be corrupted in storage."], tmp_path / "bad.pdf").read_bytes()
        corrupt = await upload_pdf(client, token, other, "bad.pdf")
        await _corrupt_stored_blob(container, corrupt["document_id"])
        for _ in range(8):
            await container.worker.drain_once()
            polled = await client.get(f"/api/v1/documents/{corrupt['document_id']}/status", headers=auth_headers(token))
            if polled.json()["status"] == "FAILED":
                assert polled.json()["error_message"]
                return
        raise AssertionError("corrupt pdf should FAIL permanently")
