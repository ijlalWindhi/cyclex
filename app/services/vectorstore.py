from __future__ import annotations

import uuid
from typing import Dict, List, Optional
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ApiException
from qdrant_client.models import Distance, PointStruct, VectorParams

from fastembed import TextEmbedding
from fastembed import ImageEmbedding as _ImageEmbedding

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# -------------------------
# Embedders (lazy-ish setup)
# -------------------------

# Text embedder: fixed model (kept for backward compatibility)
_text_embedder = TextEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    cache_dir="/tmp/fastembed",
)

# Image embedder: try FastEmbed image model; fallback handled later
_img_embedder = None  # type: Optional[_ImageEmbedding]
try:
    if _ImageEmbedding is not None:
        _img_embedder = _ImageEmbedding(
            model_name="Qdrant/clip-ViT-B-32-vision",
            cache_dir="/tmp/fastembed",
        )
except Exception as exc:
    logger.warning("FastEmbed Image unavailable, fallback to compute_features: %s", exc)
    _img_embedder = None


# -------------------------
# Qdrant client
# -------------------------

def get_client() -> QdrantClient:
    """
    Create a Qdrant client using app settings.
    Note: prefer_grpc=False kept to avoid extra deps; timeout conservative.
    """
    return QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        api_key=settings.qdrant_api_key or None,
        https=settings.qdrant_https,
        prefer_grpc=False,
        timeout=30.0,
    )


# -------------------------
# Utilities
# -------------------------

def _text_dim() -> int:
    """Probe embedding dimension once from the text embedder."""
    return len(next(_text_embedder.embed(["hello"])))


def _to_float_list(vec: np.ndarray | List[float]) -> List[float]:
    """Convert numpy array to plain Python float list (Qdrant-friendly)."""
    if isinstance(vec, np.ndarray):
        return vec.astype(float).tolist()
    return [float(x) for x in vec]


# -------------------------
# Text vectors
# -------------------------

def ensure_text_collection() -> None:
    """
    Ensure the text collection exists with the correct vector size.
    If size mismatches, the collection is recreated (delete + create).
    """
    client = get_client()
    dim = _text_dim()
    try:
        info = client.get_collection(settings.qdrant_collection)
        current = info.config.params.vectors.size
        if current != dim:
            logger.warning(
                "Text collection dim mismatch (current=%s, expected=%s). Recreating...",
                current,
                dim,
            )
            client.delete_collection(settings.qdrant_collection)
            client.create_collection(
                settings.qdrant_collection,
                VectorParams(size=dim, distance=Distance.COSINE),
            )
    except Exception:
        # Create if not exists or if get_collection failed
        client.create_collection(
            settings.qdrant_collection,
            VectorParams(size=dim, distance=Distance.COSINE),
        )


def upsert_text(doc_id: str, text: str, metadata: Dict) -> None:
    """
    Purpose: Upsert a single text vector with payload.
    Payload includes: doc_id, original text, and additional metadata.
    """
    ensure_text_collection()
    client = get_client()
    try:
        vec = list(_text_embedder.embed([text]))[0]
        vec = _to_float_list(vec)

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={"doc_id": doc_id, "text": text, **(metadata or {})},
        )
        client.upsert(collection_name=settings.qdrant_collection, points=[point])
    except ApiException as exc:
        logger.exception("Qdrant upsert text failed: %s", getattr(exc, "response", None))
        raise
    except Exception as exc:
        logger.exception("Text embedding/upsert failed: %s", exc)
        raise


def search_text(query: str, top_k: int = 5) -> List[Dict]:
    """
    Purpose: Search top-k text neighbors for a query string.
    Returns a list of dicts: {score, payload}.
    """
    ensure_text_collection()
    client = get_client()
    try:
        qvec = list(_text_embedder.embed([query]))[0]
        qvec = _to_float_list(qvec)
        results = client.search(
            collection_name=settings.qdrant_collection,
            query_vector=qvec,
            limit=top_k,
            with_payload=True,
        )
        return [{"score": r.score, "payload": r.payload} for r in results]
    except ApiException as exc:
        logger.exception("Qdrant search text failed: %s", getattr(exc, "response", None))
        raise
    except Exception as exc:
        logger.exception("Text search failed: %s", exc)
        raise


# -------------------------
# Image vectors
# -------------------------

def ensure_image_collection(dim: int) -> None:
    """
    Ensure the image collection exists with the given vector size.
    If size mismatches, the collection is recreated.
    """
    client = get_client()
    try:
        info = client.get_collection(settings.qdrant_img_collection)
        current = info.config.params.vectors.size
        if current != dim:
            logger.warning(
                "Image collection dim mismatch (current=%s, expected=%s). Recreating...",
                current,
                dim,
            )
            client.delete_collection(settings.qdrant_img_collection)
            client.create_collection(
                settings.qdrant_img_collection,
                VectorParams(size=dim, distance=Distance.COSINE),
            )
    except Exception:
        client.create_collection(
            settings.qdrant_img_collection,
            VectorParams(size=dim, distance=Distance.COSINE),
        )


def upsert_image_vector(vector: np.ndarray, payload: Dict) -> None:
    """
    Purpose: Upsert a precomputed image vector with payload.
    """
    dim = int(vector.shape[0])
    ensure_image_collection(dim)
    client = get_client()
    try:
        point = PointStruct(
            id=str(uuid.uuid4()),
            vector=_to_float_list(vector),
            payload=payload or {},
        )
        client.upsert(collection_name=settings.qdrant_img_collection, points=[point])
    except ApiException as exc:
        logger.exception("Qdrant upsert image failed: %s", getattr(exc, "response", None))
        raise
    except Exception as exc:
        logger.exception("Image upsert failed: %s", exc)
        raise


def search_image_vector(vector: np.ndarray, top_k: int = 7) -> List[Dict]:
    """
    Purpose: Search top-k neighbors for a given image vector.
    Returns a list of dicts: {score, payload}.
    """
    dim = int(vector.shape[0])
    ensure_image_collection(dim)
    client = get_client()
    try:
        results = client.search(
            collection_name=settings.qdrant_img_collection,
            query_vector=_to_float_list(vector),
            limit=top_k,
            with_payload=True,
        )
        return [{"score": r.score, "payload": r.payload} for r in results]
    except ApiException as exc:
        logger.exception("Qdrant search image failed: %s", getattr(exc, "response", None))
        raise
    except Exception as exc:
        logger.exception("Image search failed: %s", exc)
        raise


def _embed_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Purpose: Produce an image embedding vector from raw bytes.
    Strategy:
      - Try FastEmbed image model (CLIP ViT-B/32). If that fails/unavailable,
        fall back to handcrafted features via app.services.image_features.compute_features.
    Returns:
      np.ndarray float32 vector (shape depends on embedder; fallback=131 dims).
    """
    # Preferred: FastEmbed Image
    if _img_embedder is not None:
        try:
            from PIL import Image
            import io

            pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            vec = next(_img_embedder.embed([pil]))
            v = np.asarray(vec, dtype=np.float32)
            logger.info("IMG EMBED via FastEmbed, shape=%s dtype=%s first3=%s", v.shape, v.dtype, v[:3])
            return v
        except Exception as exc:
            logger.warning("FastEmbed image embedding failed; using fallback. err=%s", exc)

    # Fallback: handcrafted features
    from app.services.image_features import compute_features
    v = compute_features(image_bytes).astype(np.float32)
    logger.info("IMG EMBED via FALLBACK, shape=%s dtype=%s first3=%s", v.shape, v.dtype, v[:3])
    return v


def upsert_image_from_bytes(image_bytes: bytes, payload: Dict) -> np.ndarray:
    """
    Purpose: Embed from raw image bytes, upsert to image collection, and return the vector.
    """
    vec = _embed_image_from_bytes(image_bytes)
    upsert_image_vector(vec, payload)
    return vec


def search_image_from_bytes(image_bytes: bytes, top_k: int = 7) -> List[Dict]:
    """
    Purpose: Convenience search using raw image bytes (e.g., for a freshly uploaded query).
    """
    vec = _embed_image_from_bytes(image_bytes)
    return search_image_vector(vec, top_k=top_k)
