"""S3-compatible object storage (AWS S3, Cloudflare R2, MinIO).

boto3 is synchronous; calls are wrapped in `asyncio.to_thread` so the event
loop is never blocked. For very high throughput swap in aioboto3 — the
interface stays identical.
"""

from __future__ import annotations

import asyncio

import structlog

from app.core.exceptions import StorageError
from app.infrastructure.storage.base import ObjectStorage

logger = structlog.stdlib.get_logger("storage.s3")


class S3Storage(ObjectStorage):
    def __init__(
        self,
        *,
        bucket: str,
        access_key_id: str | None,
        secret_access_key: str | None,
        region: str = "us-east-1",
        endpoint_url: str | None = None,
        force_path_style: bool = True,
    ) -> None:
        import boto3  # imported lazily so unit tests don't need boto3 config
        from botocore.config import Config

        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region,
            endpoint_url=endpoint_url,
            config=Config(
                retries={"max_attempts": 3, "mode": "adaptive"},
                connect_timeout=5,
                read_timeout=30,
                s3={"addressing_style": "path" if force_path_style else "virtual"},
            ),
        )

    async def upload(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        def _put() -> None:
            self._client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
                ServerSideEncryption="AES256",
            )

        try:
            await asyncio.to_thread(_put)
        except Exception as exc:
            logger.warning("s3_upload_failed", key=key, error=exc.__class__.__name__)
            raise StorageError("Failed to store object in bucket") from exc

    async def download(self, key: str) -> bytes:
        def _get() -> bytes:
            resp = self._client.get_object(Bucket=self.bucket, Key=key)
            return resp["Body"].read()

        try:
            return await asyncio.to_thread(_get)
        except self._client.exceptions.NoSuchKey as exc:  # type: ignore[attr-defined]
            raise StorageError("Object not found", safe_detail="Stored object not found") from exc
        except Exception as exc:
            logger.warning("s3_download_failed", key=key, error=exc.__class__.__name__)
            raise StorageError("Failed to read object from bucket") from exc

    async def delete(self, key: str) -> None:
        def _delete() -> None:
            self._client.delete_object(Bucket=self.bucket, Key=key)

        try:
            await asyncio.to_thread(_delete)
        except Exception as exc:
            logger.warning("s3_delete_failed", key=key, error=exc.__class__.__name__)
            raise StorageError("Failed to delete object from bucket") from exc

    async def exists(self, key: str) -> bool:
        def _head() -> bool:
            try:
                self._client.head_object(Bucket=self.bucket, Key=key)
                return True
            except self._client.exceptions.ClientError as exc:  # type: ignore[attr-defined]
                if "404" in str(exc) or "Not Found" in str(exc):
                    return False
                raise

        try:
            return await asyncio.to_thread(_head)
        except Exception as exc:
            raise StorageError("Failed to probe object in bucket") from exc

    async def health_check(self) -> bool:
        def _probe() -> bool:
            self._client.head_bucket(Bucket=self.bucket)
            return True

        try:
            return await asyncio.to_thread(_probe)
        except Exception:
            return False
