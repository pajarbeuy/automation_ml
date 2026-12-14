from __future__ import annotations

import io
from abc import ABC, abstractmethod


class StorageAdapter(ABC):
    """Abstract interface for storage backends (Local filesystem, MinIO, S3)."""

    @abstractmethod
    def save(
        self,
        key: str,
        data: bytes | str | io.BytesIO,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Save data to the storage backend. Returns storage URI."""
        pass

    @abstractmethod
    def load(self, uri_or_key: str) -> bytes:
        """Load binary data from the storage backend."""
        pass

    def load_text(self, uri_or_key: str, encoding: str = "utf-8") -> str:
        """Load text data from the storage backend."""
        return self.load(uri_or_key).decode(encoding)

    @abstractmethod
    def exists(self, uri_or_key: str) -> bool:
        """Check if an object exists in storage."""
        pass

    @abstractmethod
    def delete(self, uri_or_key: str) -> bool:
        """Delete an object from storage."""
        pass

    @abstractmethod
    def get_url(self, uri_or_key: str, expires_in: int = 3600) -> str:
        """Get direct or presigned URL for the object."""
        pass
