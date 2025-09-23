from __future__ import annotations

from typing import List, Tuple, Dict, Optional
from datetime import timedelta
from io import BytesIO
import urllib3
from minio import Minio

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


# -------------------------
# Internal helpers
# -------------------------

def _normalize_endpoint(ep: str) -> str:
    """
    Normalize endpoint of the form 'host[:port]' without schema.
    MinIO SDK expects host[:port] only (secure flag defines scheme).
    """
    if not ep:
        return ep
    # Strip accidental schemes if any (just in case)
    ep = ep.replace("https://", "").replace("http://", "")
    # Keep original behavior: recompose host:port if ':' in endpoint
    if ":" in ep:
        host, port = ep.split(":", 1)
        return f"{host}:{port}"
    return ep


def _configure_http_timeouts(client: Minio, connect_s: float = 30.0, read_s: float = 300.0) -> None:
    """
    Configure underlying urllib3 timeouts on the MinIO client (best-effort).
    """
    if hasattr(client, "_http"):
        client._http.timeout = urllib3.Timeout(connect=connect_s, read=read_s)
        # Optionally silence insecure warnings (kept for compatibility with original code)
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


def _build_client(
    endpoint: str,
    *,
    access_key: Optional[str],
    secret_key: Optional[str],
    secure: bool,
) -> Minio:
    """
    Create a MinIO client with normalized endpoint and configured timeouts.
    """
    ep = _normalize_endpoint(endpoint)
    client = Minio(ep, access_key=access_key, secret_key=secret_key, secure=secure)
    _configure_http_timeouts(client)
    return client


# -------------------------
# Public client factories
# -------------------------

def get_minio_client() -> Minio:
    """
    Return the default MinIO client based on app settings.
    """
    return _build_client(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=settings.minio_secure,
    )


def get_minio_public_client() -> Minio:
    """
    Return a MinIO client for public URL generation (may use different endpoint/secure).
    Falls back to default settings when public overrides are not provided.
    """
    endpoint = getattr(settings, "minio_public_endpoint", None) or settings.minio_endpoint
    secure = getattr(settings, "minio_public_secure", None)
    if secure is None:
        secure = settings.minio_secure

    return _build_client(
        endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=bool(secure),
    )


# -------------------------
# Bucket & object primitives
# -------------------------

def ensure_bucket(bucket: str) -> None:
    """
    Ensure the bucket exists; create it if missing.
    """
    try:
        client = get_minio_client()
        if not client.bucket_exists(bucket):
            client.make_bucket(bucket)
            logger.info("Created bucket: %s", bucket)
    except Exception as exc:
        logger.exception("Error ensuring bucket %s: %s", bucket, exc)
        raise


def upload_bytes(bucket: str, object_name: str, data: bytes, content_type: str | None = None) -> str:
    """
    Upload raw bytes to MinIO as `bucket/object_name`.
    Returns:
      ETag string (stripped of quotes) if available, else empty string.
    """
    try:
        client = get_minio_client()
        ensure_bucket(bucket)
        result = client.put_object(
            bucket,
            object_name,
            data=BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        etag = (getattr(result, "etag", "") or "").strip('"')
        logger.info("Uploaded object: %s/%s etag=%s", bucket, object_name, etag)
        return etag
    except Exception as exc:
        logger.exception("Error uploading to %s/%s: %s", bucket, object_name, exc)
        raise


def presigned_get(
    bucket: str,
    object_name: str,
    *,
    expires_minutes: int = 60,
    content_type: str | None = None,
    filename: str | None = None,
) -> str:
    """
    Generate a presigned GET URL with optional content headers.
    - `content_type` controls response content-type header.
    - `filename` produces a content-disposition (inline for image/*, otherwise attachment).
    """
    try:
        client = get_minio_public_client()

        response_headers: Dict[str, str] = {}
        if content_type:
            response_headers["response-content-type"] = content_type

        disp = "inline" if (content_type and content_type.startswith("image/")) else "attachment"
        if filename:
            # Enclose filename in quotes; caller must ensure it's safe/desired
            response_headers["response-content-disposition"] = f'{disp}; filename="{filename}"'
        else:
            response_headers["response-content-disposition"] = disp

        url = client.presigned_get_object(
            bucket,
            object_name,
            expires=timedelta(minutes=expires_minutes),
            response_headers=response_headers,
        )
        return url
    except Exception as exc:
        logger.exception("Error generating presigned URL for %s/%s: %s", bucket, object_name, exc)
        raise


def get_object_bytes(bucket: str, object_name: str) -> bytes:
    """
    Download an object as bytes. Always closes the response/connection.
    """
    try:
        client = get_minio_client()
        resp = client.get_object(bucket, object_name)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()
    except Exception as exc:
        logger.exception("Error getting object %s/%s: %s", bucket, object_name, exc)
        raise


def list_objects(bucket: str, prefix: str, limit: int = 1000) -> List[Tuple[str, dict]]:
    """
    List up to `limit` objects under `prefix`.
    Returns: List of (object_name, meta-ish dict)
    """
    try:
        client = get_minio_client()
        out: List[Tuple[str, dict]] = []
        for i, obj in enumerate(client.list_objects(bucket, prefix=prefix, recursive=True)):
            if i >= limit:
                break
            out.append(
                (
                    obj.object_name,
                    {
                        "etag": getattr(obj, "etag", None),
                        "size": getattr(obj, "size", None),
                        "last_modified": (
                            getattr(obj, "last_modified", None).isoformat()
                            if getattr(obj, "last_modified", None)
                            else None
                        ),
                        "content_type": None,  # unknown here unless a HEAD request is made
                    },
                )
            )
        return out
    except Exception as exc:
        logger.exception("Error listing objects for %s prefix=%s: %s", bucket, prefix, exc)
        raise


def get_object_bytes_with_meta(bucket: str, object_name: str) -> tuple[bytes, dict]:
    """
    Download an object and return (bytes, meta).
    Meta contains: etag, content_type (fallback 'image/jpeg'), size (bytes).
    """
    try:
        client = get_minio_client()
        resp = client.get_object(bucket, object_name)
        try:
            data = resp.read()
            meta = {
                "etag": resp.getheader("ETag"),
                "content_type": resp.getheader("Content-Type") or "image/jpeg",
                "size": len(data),
            }
            return data, meta
        finally:
            resp.close()
            resp.release_conn()
    except Exception as exc:
        logger.exception("Error getting object with meta %s/%s: %s", bucket, object_name, exc)
        raise


# -------------------------
# Diagnostics (dev use)
# -------------------------

def test_minio_connection() -> bool:
    """
    Dev helper to quickly verify connectivity by listing buckets.
    Returns True/False; logs details instead of printing.
    """
    try:
        client = get_minio_client()
        buckets = client.list_buckets()
        logger.info("Connected to MinIO. Found %d buckets.", len(buckets))
        return True
    except Exception as exc:
        logger.exception("MinIO connection failed: %s", exc)
        return False


def test_simple_connection() -> bool:
    """
    Dev helper for simple connectivity using configured settings.
    WARNING: Avoid hardcoded credentials in source control.
    """
    try:
        client = _build_client(
            getattr(settings, "minio_public_endpoint", None) or settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=bool(getattr(settings, "minio_public_secure", settings.minio_secure)),
        )
        buckets = client.list_buckets()
        logger.info("Simple connection ok. Found %d buckets.", len(buckets))
        return True
    except Exception as exc:
        logger.exception("Simple connection failed: %s", exc)
        return False


def debug_endpoint() -> None:
    """
    Log endpoint/secure flags for quick environment debugging.
    """
    try:
        logger.info("MINIO_ENDPOINT='%s' MINIO_SECURE=%s (%s)",
                    settings.minio_endpoint, settings.minio_secure, type(settings.minio_secure))
        if getattr(settings, "minio_public_endpoint", None) is not None:
            logger.info("MINIO_PUBLIC_ENDPOINT='%s' MINIO_PUBLIC_SECURE=%s",
                        settings.minio_public_endpoint, getattr(settings, "minio_public_secure", None))
    except Exception as exc:
        logger.exception("debug_endpoint failed: %s", exc)
