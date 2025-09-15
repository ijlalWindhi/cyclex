from minio import Minio
from app.core.config import get_settings
from datetime import timedelta
from io import BytesIO
import urllib3

settings = get_settings()

def get_minio_client() -> Minio:
    endpoint = settings.minio_endpoint
    secure = settings.minio_secure
    
    # Parse endpoint properly
    if ":" in endpoint:
        host, port = endpoint.split(":")
        endpoint = f"{host}:{port}"
    
    # Create client with timeout configuration
    client = Minio(
        endpoint, 
        access_key=settings.minio_access_key, 
        secret_key=settings.minio_secret_key, 
        secure=secure
    )
    
    # Configure HTTP client with proper timeouts
    if hasattr(client, '_http'):
        client._http.timeout = urllib3.Timeout(connect=30.0, read=300.0)
        # Disable SSL warnings if needed
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    return client


def get_minio_public_client() -> Minio:
    endpoint = getattr(settings, "minio_public_endpoint", None) or settings.minio_endpoint
    secure = getattr(settings, "minio_public_secure", None)
    if secure is None:
        secure = settings.minio_secure
    
    # Parse endpoint properly
    if ":" in endpoint:
        host, port = endpoint.split(":")
        endpoint = f"{host}:{port}"
    
    # Create client with timeout configuration
    client = Minio(
        endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key,
        secure=secure
    )
    
    # Configure HTTP client with proper timeouts
    if hasattr(client, '_http'):
        client._http.timeout = urllib3.Timeout(connect=30.0, read=300.0)
        # Disable SSL warnings if needed
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    return client

def ensure_bucket(bucket: str):
    try:
        client = get_minio_client()
        exists = client.bucket_exists(bucket)
        if not exists:
            client.make_bucket(bucket)
    except Exception as e:
        print(f"Error ensuring bucket {bucket}: {str(e)}")
        raise

def upload_bytes(bucket: str, object_name: str, data: bytes, content_type: str | None = None) -> None:
    try:
        client = get_minio_client()
        ensure_bucket(bucket)
        client.put_object(
            bucket, 
            object_name, 
            data=BytesIO(data), 
            length=len(data), 
            content_type=content_type
        )
    except Exception as e:
        print(f"Error uploading to bucket {bucket}, object {object_name}: {str(e)}")
        raise

def presigned_get(
    bucket: str,
    object_name: str,
    *,
    expires_minutes: int = 60,
    content_type: str | None = None,
    filename: str | None = None,
) -> str:
    try:
        client = get_minio_public_client()

        response_headers = {}
        if content_type:
            response_headers["response-content-type"] = content_type

        disp = "inline" if (content_type and content_type.startswith("image/")) else "attachment"
        if filename:
            response_headers["response-content-disposition"] = f'{disp}; filename="{filename}"'
        else:
            response_headers["response-content-disposition"] = disp

        return client.presigned_get_object(
            bucket,
            object_name,
            expires=timedelta(minutes=expires_minutes),
            response_headers=response_headers,
        )
    except Exception as e:
        print(f"Error generating presigned URL for bucket {bucket}, object {object_name}: {str(e)}")
        raise

def get_object_bytes(bucket: str, object_name: str) -> bytes:
    try:
        client = get_minio_client()
        resp = client.get_object(bucket, object_name)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()
    except Exception as e:
        print(f"Error getting object from bucket {bucket}, object {object_name}: {str(e)}")
        raise

# Test connection function
def test_minio_connection():
    """Test function to verify MinIO connectivity"""
    try:
        client = get_minio_client()
        # Try to list buckets as a connectivity test
        buckets = client.list_buckets()
        print(f"Successfully connected to MinIO. Found {len(buckets)} buckets.")
        return True
    except Exception as e:
        print(f"MinIO connection failed: {str(e)}")
        return False
    
def test_simple_connection():
    try:
        client = Minio(
            "minio.jesica.id:443",
            access_key="iNUz4r62bfzHpTtcJYJ5",
            secret_key="eINGEj32BBSZpQoIxvAEGdcBB5vlOsxu7LvlFrpv",
            secure=True
        )
        buckets = client.list_buckets()
        print(f"Success! Found {len(buckets)} buckets")
        return True
    except Exception as e:
        print(f"Connection failed: {e}")
        return False
    
def debug_endpoint():
    from app.core.config import get_settings
    settings = get_settings()
    print(f"MINIO_ENDPOINT: '{settings.minio_endpoint}'")
    print(f"MINIO_SECURE: {settings.minio_secure}")
    print(f"Type of MINIO_SECURE: {type(settings.minio_secure)}")