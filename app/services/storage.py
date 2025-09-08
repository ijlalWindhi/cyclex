from minio import Minio
from app.core.config import get_settings
from datetime import timedelta
from io import BytesIO

settings = get_settings()

def get_minio_client() -> Minio:
    endpoint = settings.minio_endpoint
    secure = settings.minio_secure
    if ":" in endpoint:
        host, port = endpoint.split(":")
        endpoint = f"{host}:{port}"
    return Minio(endpoint, access_key=settings.minio_access_key, secret_key=settings.minio_secret_key, secure=secure)

def ensure_bucket(bucket: str):
    client = get_minio_client()
    exists = client.bucket_exists(bucket)
    if not exists:
        client.make_bucket(bucket)

def upload_bytes(bucket: str, object_name: str, data: bytes, content_type: str | None = None) -> None:
    client = get_minio_client()
    ensure_bucket(bucket)
    client.put_object(bucket, object_name, data=BytesIO(data), length=len(data), content_type=content_type)

def presigned_get(bucket: str, object_name: str, expires_minutes: int = 60) -> str:
    client = get_minio_client()
    return client.presigned_get_object(bucket, object_name, expires=timedelta(minutes=expires_minutes))

def get_object_bytes(bucket: str, object_name: str) -> bytes:
    client = get_minio_client()
    resp = client.get_object(bucket, object_name)
    try:
        return resp.read()
    finally:
        resp.close()
        resp.release_conn()
