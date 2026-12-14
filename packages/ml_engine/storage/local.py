from __future__ import annotations

import io
import os
from pathlib import Path

from storage.base import StorageAdapter


class LocalStorageAdapter(StorageAdapter):
    """Local filesystem storage adapter."""

    def __init__(self, base_path: str | Path = "./storage"):
        self.base_path = Path(base_path).resolve()
        os.makedirs(self.base_path, exist_ok=True)

    def _resolve_path(self, uri_or_key: str) -> Path:
        clean = uri_or_key
        if clean.startswith("file:///"):
            clean = clean[8:]
        elif clean.startswith("file://"):
            clean = clean[7:]

        p = Path(clean)
        if p.is_absolute():
            return p
        return self.base_path / clean

    def save(
        self,
        key: str,
        data: bytes | str | io.BytesIO,
        content_type: str = "application/octet-stream",
    ) -> str:
        target_path = self._resolve_path(key)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(data, str):
            target_path.write_text(data, encoding="utf-8")
        elif isinstance(data, bytes):
            target_path.write_bytes(data)
        elif hasattr(data, "read"):
            val = data.read()
            if isinstance(val, str):
                target_path.write_text(val, encoding="utf-8")
            else:
                target_path.write_bytes(val)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        return str(target_path)

    def load(self, uri_or_key: str) -> bytes:
        target_path = self._resolve_path(uri_or_key)
        if not target_path.exists():
            raise FileNotFoundError(f"Storage object not found: {uri_or_key}")
        return target_path.read_bytes()

    def exists(self, uri_or_key: str) -> bool:
        return self._resolve_path(uri_or_key).exists()

    def delete(self, uri_or_key: str) -> bool:
        target_path = self._resolve_path(uri_or_key)
        if target_path.exists():
            target_path.unlink()
            return True
        return False

    def get_url(self, uri_or_key: str, expires_in: int = 3600) -> str:
        return f"file:///{self._resolve_path(uri_or_key).as_posix()}"
