"""Unit tests for S3Storage adapter."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest

from app.core.exceptions import StorageError
from app.infrastructure.storage.s3_storage import S3Storage

pytestmark = pytest.mark.unit


@pytest.fixture
def mock_s3():
    with patch("boto3.client") as mock_boto:
        mock_client = MagicMock()
        mock_boto.return_value = mock_client
        storage = S3Storage(
            bucket="test-bucket",
            access_key_id="test-key",
            secret_access_key="test-secret",
            region="us-east-1",
        )
        storage._client = mock_client
        yield storage, mock_client


@pytest.mark.asyncio
async def test_s3_upload(mock_s3):
    storage, mock_client = mock_s3
    await storage.upload("docs/file.pdf", b"pdf data", "application/pdf")
    mock_client.put_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="docs/file.pdf",
        Body=b"pdf data",
        ContentType="application/pdf",
        ServerSideEncryption="AES256",
    )


@pytest.mark.asyncio
async def test_s3_download(mock_s3):
    storage, mock_client = mock_s3
    mock_client.get_object.return_value = {"Body": io.BytesIO(b"file contents")}
    data = await storage.download("docs/file.pdf")
    assert data == b"file contents"
    mock_client.get_object.assert_called_once_with(Bucket="test-bucket", Key="docs/file.pdf")


@pytest.mark.asyncio
async def test_s3_delete(mock_s3):
    storage, mock_client = mock_s3
    await storage.delete("docs/file.pdf")
    mock_client.delete_object.assert_called_once_with(Bucket="test-bucket", Key="docs/file.pdf")


@pytest.mark.asyncio
async def test_s3_exists_true(mock_s3):
    storage, mock_client = mock_s3
    mock_client.head_object.return_value = {}
    assert await storage.exists("docs/file.pdf") is True


@pytest.mark.asyncio
async def test_s3_health_check(mock_s3):
    storage, mock_client = mock_s3
    mock_client.head_bucket.return_value = {}
    assert await storage.health_check() is True
