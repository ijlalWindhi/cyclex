from __future__ import annotations

import logging
from datetime import datetime

from celery import Celery
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models

from app.services.storage import get_object_bytes
from app.services.ocr import read_overlay_fields
from app.services.parser import canonical_text
from app.services.vectorstore import upsert_text, upsert_image_vector
from app.services.image_features import compute_features

settings = get_settings()
logger = logging.getLogger(__name__)

# -------------------------
# Celery app (queue: ocr)
# -------------------------
celery_app = Celery("ocr")
celery_app.conf.update(
    broker_url=settings.celery_broker,
    result_backend=settings.celery_backend,
    task_default_queue="ocr",
    task_acks_late=True,
    broker_connection_retry_on_startup=True,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    worker_prefetch_multiplier=1,
)


def _get_db() -> Session:
    return SessionLocal()


@celery_app.task(
    name="app.tasks.ocr_tasks.process_job",
    bind=True,
    max_retries=2,
    autoretry_for=(Exception,),
    retry_backoff=5,
    retry_jitter=True,
)
def process_job(self, job_id: str) -> dict:
    """
    Pipeline:
      1) Ambil job & file → unduh gambar dari MinIO
      2) OCR panel hitam per-baris (psm 7) → parse 6 field
      3) Simpan hasil ke DB (raw_text + fields)
      4) Bentuk teks kanonik (6 baris) → index ke Qdrant (text)
      5) Jika ada grade: hitung fitur visual → index ke Qdrant (image)
    """
    db = _get_db()
    try:
        job: models.OcrJob | None = db.get(models.OcrJob, job_id)
        if not job:
            raise RuntimeError(f"OCR job {job_id} not found")

        # mark processing
        job.status = "processing"
        job.engine = "tesseract"
        job.lang = settings.ocr_lang
        job.started_at = datetime.utcnow()
        db.commit()

        # get file
        file: models.File | None = db.get(models.File, job.file_id)
        if not file:
            raise RuntimeError(f"File {job.file_id} not found for job {job_id}")

        bucket = file.bucket or settings.minio_bucket
        img_bytes = get_object_bytes(bucket, file.object_name)

        fields, raw_text = read_overlay_fields(img_bytes)

        # save ocr result to job
        job.raw_text = raw_text
        job.fields = fields
        db.commit()

        # ---- canonic document (6 line) for RAG text
        doc_text = canonical_text(fields)
        doc = models.Document(file_id=file.id, text=doc_text, meta=fields)
        db.add(doc)
        db.commit()

        # index to Qdrant (text collection)
        try:
            upsert_text(str(doc.id), doc_text, fields)
        except Exception as e:
            logger.exception("Failed upsert_text to Qdrant: %s", e)

        try:
            if fields.get("grade_letter"):
                vec = compute_features(img_bytes)
                upsert_image_vector(
                    vec,
                    {
                        "file_id": str(file.id),
                        "grade": fields["grade_letter"],
                        "license_plate": fields.get("license_plate"),
                        "block_name": fields.get("block_name"),
                    },
                )
        except Exception as e:
            logger.exception("Failed upsert_image_vector to Qdrant: %s", e)

        # selesai
        job.status = "done"
        job.finished_at = datetime.utcnow()
        db.commit()

        return {"job_id": job_id, "status": "done", "fields": fields}

    except Exception as e:
        logger.exception("OCR job %s failed: %s", job_id, e)
        try:
            job = db.get(models.OcrJob, job_id)
            if job:
                job.status = "error"
                job.error = str(e)
                job.finished_at = datetime.utcnow()
                db.commit()
        finally:
            raise
    finally:
        db.close()
