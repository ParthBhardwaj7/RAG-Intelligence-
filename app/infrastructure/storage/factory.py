"""Storage factory."""

from __future__ import annotations

from app.core.config import StorageSettings
from app.infrastructure.storage.base import ObjectStorage
from app.infrastructure.storage.local_storage import LocalFileStorage
from app.infrastructure.storage.s3_storage import S3Storage


def build_storage(settings: StorageSettings) -> ObjectStorage:
    if settings.backend == "s3":
        return S3Storage(
            bucket=settings.s3_bucket,
            access_key_id=settings.s3_access_key_id,
            secret_access_key=settings.s3_secret_access_key,
            region=settings.s3_region,
            endpoint_url=settings.s3_endpoint_url,
            force_path_style=settings.s3_force_path_style,
        )
    return LocalFileStorage(settings.local_root)
