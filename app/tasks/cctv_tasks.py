from __future__ import annotations

import logging, asyncio
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager

from celery import Celery
from celery.schedules import crontab
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from psycopg.errors import Error as PsycopgError

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models

from app.services.storage import list_objects, get_object_bytes_with_meta
from app.services.vectorstore import search_image_from_bytes, _embed_image_from_bytes
from app.services.llm import explain_grade
from app.api.routes.report import _aggregate_grade, _criteria_for

settings = get_settings()
logger = logging.getLogger(__name__)

# -------------------------
# Celery app (queue: cctv)
# -------------------------
celery_app = Celery("cctv")
celery_app.conf.update(
    broker_url=settings.celery_broker,
    result_backend=settings.celery_backend,
    task_default_queue="cctv",
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    broker_connection_retry_on_startup=True,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_time_limit=360,
    task_soft_time_limit=300,
    worker_concurrency=1,
    worker_max_tasks_per_child=10,
    timezone="Asia/Jakarta",
    enable_utc=False,
)

# ---- Beat schedule: tiap 01:00 WIB panggil scanner
celery_app.conf.beat_schedule = {
    "ingest-cctv-daily-1am": {
        "task": "app.tasks.cctv_tasks.scan_cctv_and_enqueue",
        "schedule": crontab(minute=0, hour=1),
        "args": (),
    },
}

CCTV_BUCKET = getattr(settings, "cctv_bucket", settings.minio_bucket)
CCTV_PREFIX = getattr(settings, "cctv_prefix", "cctv/")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def _now_wib():
    return datetime.now(timezone(timedelta(hours=7)))

def _is_image_key(key: str) -> bool:
    return key.lower().endswith(IMAGE_EXTS)

@contextmanager
def _db_session():
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

def _save_processed(status: str, object_name: str, *, etag: str=None, content_type: str=None, size: int=None, error: str=None, report_id=None):
    with _db_session() as db:
        exists_q = db.query(models.ProcessedFile.id).filter(
            models.ProcessedFile.bucket == CCTV_BUCKET,
            models.ProcessedFile.object_name == object_name
        ).first()
        if exists_q:
            return
        pf = models.ProcessedFile(
            source="cctv",
            bucket=CCTV_BUCKET,
            object_name=object_name,
            etag=etag,
            content_type=content_type,
            size=size,
            status=status,
            error_message=error,
            report_id=report_id,
        )
        db.add(pf)

def _explain_grade_sync(letter, hits) -> str | None:
    # jalankan fungsi async explain_grade sebagai sinkron
    try:
        return asyncio.run(explain_grade(letter, hits))
    except RuntimeError:
        # jika sudah ada event loop (kasus tertentu), fallback tanpa explanation
        logger.warning("explain_grade skipped due to running loop")
        return None
    except Exception as e:
        logger.exception("explain_grade failed: %s", e)
        return None

@celery_app.task(
    name="app.tasks.cctv_tasks.scan_cctv_and_enqueue",
    bind=True,
    max_retries=5,
    autoretry_for=(OperationalError, PsycopgError),
    retry_backoff=True,
    retry_jitter=True,
)
def scan_cctv_and_enqueue(self, limit: int = 500) -> dict:
    logger.info("[CCTV:SCAN] bucket=%s prefix=%s", CCTV_BUCKET, CCTV_PREFIX)
    objects = list_objects(CCTV_BUCKET, CCTV_PREFIX, limit=limit)
    enqueued = 0

    with _db_session() as db:
        for key, meta in objects:
            if not _is_image_key(key):
                continue
            # cek sudah pernah diproses?
            exists_q = db.query(models.ProcessedFile.id).filter(
                models.ProcessedFile.bucket == CCTV_BUCKET,
                models.ProcessedFile.object_name == key
            ).first()
            if exists_q:
                continue
            classify_cctv_object.delay(key)
            enqueued += 1

    logger.info("[CCTV:SCAN] enqueued=%d checked=%d", enqueued, len(objects))
    return {"enqueued": enqueued, "checked": len(objects)}

@celery_app.task(
    name="app.tasks.cctv_tasks.classify_cctv_object",
    bind=True,
    max_retries=5,
    autoretry_for=(OperationalError, PsycopgError),
    retry_backoff=True,
    retry_jitter=True,
)
def classify_cctv_object(self, object_name: str) -> dict:
    """
    Pipeline mirip /classify-sugarcane (tanpa upload ulang). Hasil disimpan ke Report
    dan jejak ProcessedFile dibuat agar idempotent.
    """
    top_k = 5
    require_min_score = 0.90

    # Ambil bytes + meta
    try:
        b, meta = get_object_bytes_with_meta(CCTV_BUCKET, object_name)
        content_type = meta.get("content_type") or "image/jpeg"
        etag = meta.get("etag")
        size = meta.get("size")
        filename = object_name.split("/")[-1]
    except Exception as e:
        _save_processed("failed", object_name, error=f"get_object_bytes: {e}")
        logger.exception("[CCTV:CLASSIFY] get_object_bytes failed: %s", e)
        return {"status": "failed", "error": str(e)}

    # Embed sanity check
    vec = _embed_image_from_bytes(b)
    if tuple(getattr(vec, "shape", ())) != (512,):
        msg = f"Embedder returned dimensions {getattr(vec, 'shape', None)}"
        _save_processed("failed", object_name, etag=etag, content_type=content_type, size=size, error=msg)
        return {"status": "failed", "error": msg}

    # Search neighbors
    hits = search_image_from_bytes(b, top_k=top_k)
    if not hits:
        _save_processed("failed", object_name, etag=etag, content_type=content_type, size=size, error="no_neighbors")
        return {"status": "failed", "error": "no_neighbors"}

    # Aggregate grade
    letter, confidence, by_grade = _aggregate_grade(hits)
    if not letter:
        _save_processed("failed", object_name, etag=etag, content_type=content_type, size=size, error="no_grade")
        return {"status": "failed", "error": "no_grade"}

    top1_score = float(hits[0]["score"])
    is_confident = (top1_score >= require_min_score)

    # Criteria + (opsional) LLM explanation
    criteria_list = _criteria_for(letter)
    cmap = {c["label"]: c["value"] for c in criteria_list}
    try:
        explanation = _explain_grade_sync(letter, hits)  # tidak disimpan, tapi bisa dipakai kalau mau
    except Exception:
        explanation = None

    # Simpan Report + jejak ProcessedFile
    report_id = None
    try:
        with _db_session() as db:
            report = models.Report(
                bucket=CCTV_BUCKET,
                object_name=object_name,
                filename=filename,
                content_type=content_type,
                size=size,
                grade=letter,
                pol=cmap.get("Pol % (Sukrosa)"),
                brix=cmap.get("Brix %"),
                sugar_yield=cmap.get("Rendemen Gula"),
                fiber=cmap.get("Serat"),
                freshness=cmap.get("Kesegaran"),
                cleanliness=cmap.get("Kebersihan"),
                maturity=cmap.get("Kematangan"),
                sugarcane_stalk=cmap.get("Batang"),
            )
            db.add(report)
        # ambil id-nya dalam sesi terpisah (aman seperti pola OCR)
        with _db_session() as db:
            last = (
                db.query(models.Report)
                .filter(models.Report.object_name == object_name, models.Report.bucket == CCTV_BUCKET)
                .order_by(models.Report.created_at.desc())
                .first()
            )
            report_id = str(last.id) if last else None

        _save_processed("done", object_name, etag=etag, content_type=content_type, size=size, report_id=report_id)
    except (OperationalError, PsycopgError):
        raise
    except SQLAlchemyError as e:
        logger.exception("[CCTV:CLASSIFY] DB save failed: %s", e)
        _save_processed("failed", object_name, etag=etag, content_type=content_type, size=size, error=str(e))
        raise

    return {
        "status": "ok",
        "report_id": report_id,
        "grade": letter,
        "confidence": round(float(confidence), 4),
        "top1_score": round(top1_score, 4),
        "is_confident": bool(is_confident),
    }
