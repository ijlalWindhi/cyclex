from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from qdrant_client.http.exceptions import ApiException
from app.core.config import get_settings
from fastembed import TextEmbedding
import uuid, logging
import numpy as np

settings = get_settings()
_text_embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir="/tmp/fastembed")

def get_client() -> QdrantClient:
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key or None,
        https=settings.qdrant_https,
        prefer_grpc=False,
        timeout=30.0,
    )

def _text_dim() -> int:
    return len(next(_text_embedder.embed(["hello"])))

def ensure_text_collection():
    client = get_client()
    dim = _text_dim()
    try:
        info = client.get_collection(settings.qdrant_collection)
        current = info.config.params.vectors.size
        if current != dim:
            client.delete_collection(settings.qdrant_collection)
            client.create_collection(settings.qdrant_collection, VectorParams(size=dim, distance=Distance.COSINE))
    except Exception:
        client.create_collection(settings.qdrant_collection, VectorParams(size=dim, distance=Distance.COSINE))

def upsert_text(doc_id: str, text: str, metadata: dict):
    ensure_text_collection()
    client = get_client()
    vec = list(_text_embedder.embed([text]))[0]
    vec = [float(x) for x in vec]
    point = PointStruct(id=str(uuid.uuid4()), vector=vec, payload={"doc_id": doc_id, "text": text, **metadata})
    try:
        client.upsert(collection_name=settings.qdrant_collection, points=[point])
    except ApiException as e:
        logging.exception("Qdrant upsert text failed: %s", getattr(e, "response", None))
        raise

def search_text(query: str, top_k: int = 5):
    ensure_text_collection()
    client = get_client()
    qvec = list(_text_embedder.embed([query]))[0]
    results = client.search(collection_name=settings.qdrant_collection, query_vector=qvec, limit=top_k, with_payload=True)
    return [{"score": r.score, "payload": r.payload} for r in results]

# --- Image vectors
def ensure_image_collection(dim: int):
    client = get_client()
    try:
        info = client.get_collection(settings.qdrant_img_collection)
        current = info.config.params.vectors.size
        if current != dim:
            client.delete_collection(settings.qdrant_img_collection)
            client.create_collection(settings.qdrant_img_collection, VectorParams(size=dim, distance=Distance.COSINE))
    except Exception:
        client.create_collection(settings.qdrant_img_collection, VectorParams(size=dim, distance=Distance.COSINE))

def upsert_image_vector(vector: np.ndarray, payload: dict):
    dim = int(vector.shape[0])
    ensure_image_collection(dim)
    client = get_client()
    point = PointStruct(id=str(uuid.uuid4()), vector=vector.astype(float).tolist(), payload=payload)
    client.upsert(collection_name=settings.qdrant_img_collection, points=[point])

def search_image_vector(vector: np.ndarray, top_k: int = 7):
    dim = int(vector.shape[0])
    ensure_image_collection(dim)
    client = get_client()
    results = client.search(collection_name=settings.qdrant_img_collection,
                            query_vector=vector.astype(float).tolist(),
                            limit=top_k, with_payload=True)
    return [{"score": r.score, "payload": r.payload} for r in results]
