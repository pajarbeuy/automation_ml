from __future__ import annotations

import datetime
import hashlib
import hmac
import io
import urllib.parse
from typing import Any

from storage.base import StorageAdapter


class S3StorageAdapter(StorageAdapter):
    """
    Cloud Object Storage adapter compatible with AWS S3, MinIO, Ceph, and Cloudflare R2.
    Uses boto3 if installed, or falls back to standard S3 SigV4 REST via httpx.
    """

    def __init__(
        self,
        bucket: str = "automl-storage",
        endpoint_url: str = "",
        region: str = "us-east-1",
        access_key: str = "",
        secret_key: str = "",
        prefix: str = "",
    ):
        self.bucket = bucket
        self.endpoint_url = endpoint_url.rstrip("/") if endpoint_url else ""
        self.region = region
        self.access_key = access_key
        self.secret_key = secret_key
        self.prefix = prefix.strip("/")

        # In-memory buffer for testing when no credentials or live server are provided
        self._mock_store: dict[str, bytes] = {}
        self._use_mock = not (bool(self.access_key and self.secret_key) or bool(self.endpoint_url))

        self._boto_client: Any = None
        if not self._use_mock:
            try:
                import boto3  # type: ignore
                client_kwargs: dict[str, Any] = {
                    "aws_access_key_id": self.access_key,
                    "aws_secret_access_key": self.secret_key,
                    "region_name": self.region,
                }
                if self.endpoint_url:
                    client_kwargs["endpoint_url"] = self.endpoint_url
                self._boto_client = boto3.client("s3", **client_kwargs)
            except ImportError:
                self._boto_client = None

    def _normalize_key(self, uri_or_key: str) -> str:
        k = uri_or_key
        if k.startswith("s3://"):
            parts = k[5:].split("/", 1)
            k = parts[1] if len(parts) > 1 else ""
        if self.prefix and not k.startswith(self.prefix + "/"):
            k = f"{self.prefix}/{k}"
        return k.lstrip("/")

    def save(
        self,
        key: str,
        data: bytes | str | io.BytesIO,
        content_type: str = "application/octet-stream",
    ) -> str:
        norm_key = self._normalize_key(key)
        if isinstance(data, str):
            payload = data.encode("utf-8")
        elif isinstance(data, bytes):
            payload = data
        elif hasattr(data, "read"):
            val = data.read()
            payload = val.encode("utf-8") if isinstance(val, str) else val
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        if self._use_mock:
            self._mock_store[norm_key] = payload
            return f"s3://{self.bucket}/{norm_key}"

        if self._boto_client:
            self._boto_client.put_object(
                Bucket=self.bucket,
                Key=norm_key,
                Body=payload,
                ContentType=content_type,
            )
            return f"s3://{self.bucket}/{norm_key}"

        # Pure Python REST SigV4 fallback via httpx
        self._s3_rest_put(norm_key, payload, content_type)
        return f"s3://{self.bucket}/{norm_key}"

    def load(self, uri_or_key: str) -> bytes:
        norm_key = self._normalize_key(uri_or_key)
        if self._use_mock:
            if norm_key not in self._mock_store:
                raise FileNotFoundError(f"S3 object not found: s3://{self.bucket}/{norm_key}")
            return self._mock_store[norm_key]

        if self._boto_client:
            try:
                resp = self._boto_client.get_object(Bucket=self.bucket, Key=norm_key)
                return resp["Body"].read()
            except Exception as e:
                raise FileNotFoundError(f"S3 object not found: {e}")

        return self._s3_rest_get(norm_key)

    def exists(self, uri_or_key: str) -> bool:
        norm_key = self._normalize_key(uri_or_key)
        if self._use_mock:
            return norm_key in self._mock_store

        if self._boto_client:
            try:
                self._boto_client.head_object(Bucket=self.bucket, Key=norm_key)
                return True
            except Exception:
                return False

        try:
            self._s3_rest_head(norm_key)
            return True
        except Exception:
            return False

    def delete(self, uri_or_key: str) -> bool:
        norm_key = self._normalize_key(uri_or_key)
        if self._use_mock:
            return self._mock_store.pop(norm_key, None) is not None

        if self._boto_client:
            try:
                self._boto_client.delete_object(Bucket=self.bucket, Key=norm_key)
                return True
            except Exception:
                return False

        try:
            self._s3_rest_delete(norm_key)
            return True
        except Exception:
            return False

    def get_url(self, uri_or_key: str, expires_in: int = 3600) -> str:
        norm_key = self._normalize_key(uri_or_key)
        if self._boto_client:
            try:
                return self._boto_client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.bucket, "Key": norm_key},
                    ExpiresIn=expires_in,
                )
            except Exception:
                pass

        base = self.endpoint_url or f"https://{self.bucket}.s3.{self.region}.amazonaws.com"
        return f"{base}/{self.bucket}/{norm_key}" if self.endpoint_url else f"{base}/{norm_key}"

    def _build_sigv4_headers(
        self, method: str, key: str, payload: bytes, content_type: str = "application/octet-stream"
    ) -> dict[str, str]:
        now = datetime.datetime.now(datetime.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        datestamp = now.strftime("%Y%m%d")

        host = urllib.parse.urlparse(self.endpoint_url).netloc if self.endpoint_url else f"{self.bucket}.s3.{self.region}.amazonaws.com"
        canonical_uri = f"/{self.bucket}/{key}" if self.endpoint_url else f"/{key}"
        payload_hash = hashlib.sha256(payload).hexdigest()

        headers = {
            "host": host,
            "x-amz-date": amz_date,
            "x-amz-content-sha256": payload_hash,
        }
        if content_type:
            headers["content-type"] = content_type

        signed_headers = ";".join(sorted(headers.keys()))
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers.keys()))
        canonical_request = f"{method}\n{canonical_uri}\n\n{canonical_headers}\n{signed_headers}\n{payload_hash}"

        credential_scope = f"{datestamp}/{self.region}/s3/aws4_request"
        string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{credential_scope}\n{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"

        def _sign(k: bytes, msg: str) -> bytes:
            return hmac.new(k, msg.encode("utf-8"), hashlib.sha256).digest()

        k_date = _sign(("AWS4" + self.secret_key).encode("utf-8"), datestamp)
        k_region = _sign(k_date, self.region)
        k_service = _sign(k_region, "s3")
        k_signing = _sign(k_service, "aws4_request")
        signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()

        headers["Authorization"] = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )
        return headers

    def _s3_rest_put(self, key: str, payload: bytes, content_type: str) -> None:
        import httpx
        url = f"{self.endpoint_url or f'https://{self.bucket}.s3.{self.region}.amazonaws.com'}/{self.bucket}/{key}" if self.endpoint_url else f"https://{self.bucket}.s3.{self.region}.amazonaws.com/{key}"
        headers = self._build_sigv4_headers("PUT", key, payload, content_type)
        with httpx.Client(timeout=30.0) as client:
            resp = client.put(url, content=payload, headers=headers)
            resp.raise_for_status()

    def _s3_rest_get(self, key: str) -> bytes:
        import httpx
        url = f"{self.endpoint_url or f'https://{self.bucket}.s3.{self.region}.amazonaws.com'}/{self.bucket}/{key}" if self.endpoint_url else f"https://{self.bucket}.s3.{self.region}.amazonaws.com/{key}"
        headers = self._build_sigv4_headers("GET", key, b"")
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            return resp.content

    def _s3_rest_head(self, key: str) -> None:
        import httpx
        url = f"{self.endpoint_url or f'https://{self.bucket}.s3.{self.region}.amazonaws.com'}/{self.bucket}/{key}" if self.endpoint_url else f"https://{self.bucket}.s3.{self.region}.amazonaws.com/{key}"
        headers = self._build_sigv4_headers("HEAD", key, b"")
        with httpx.Client(timeout=10.0) as client:
            resp = client.head(url, headers=headers)
            resp.raise_for_status()

    def _s3_rest_delete(self, key: str) -> None:
        import httpx
        url = f"{self.endpoint_url or f'https://{self.bucket}.s3.{self.region}.amazonaws.com'}/{self.bucket}/{key}" if self.endpoint_url else f"https://{self.bucket}.s3.{self.region}.amazonaws.com/{key}"
        headers = self._build_sigv4_headers("DELETE", key, b"")
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(url, headers=headers)
            resp.raise_for_status()
