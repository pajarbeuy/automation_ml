from __future__ import annotations

import os
from storage.base import StorageAdapter
from storage.local import LocalStorageAdapter
from storage.s3 import S3StorageAdapter

_adapter_instance: StorageAdapter | None = None


def get_storage_adapter(
    backend: str | None = None,
    base_path: str = "./storage",
    bucket: str = "automl-storage",
    endpoint_url: str = "",
    region: str = "us-east-1",
    access_key: str = "",
    secret_key: str = "",
    prefix: str = "",
    force_new: bool = False,
) -> StorageAdapter:
    """Factory to get the configured StorageAdapter instance."""
    global _adapter_instance

    if _adapter_instance is not None and not force_new:
        return _adapter_instance

    selected_backend = (backend or os.environ.get("STORAGE_BACKEND") or "local").lower()

    if selected_backend in ("s3", "minio", "cloud"):
        adapter = S3StorageAdapter(
            bucket=bucket or os.environ.get("S3_BUCKET", "automl-storage"),
            endpoint_url=endpoint_url or os.environ.get("S3_ENDPOINT_URL", ""),
            region=region or os.environ.get("S3_REGION", "us-east-1"),
            access_key=access_key or os.environ.get("S3_ACCESS_KEY", ""),
            secret_key=secret_key or os.environ.get("S3_SECRET_KEY", ""),
            prefix=prefix or os.environ.get("S3_PREFIX", ""),
        )
    else:
        adapter = LocalStorageAdapter(
            base_path=base_path or os.environ.get("STORAGE_PATH", "./storage")
        )

    if not force_new:
        _adapter_instance = adapter
    return adapter
