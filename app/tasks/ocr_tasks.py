from __future__ import annotations

import logging
from datetime import datetime, timezone, timedelta

from celery import Celery
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models

from app.services.storage import get_object_bytes
from app.services.ocr import read_overlay_fields
from app.services.parser import canonical_text
from app.services.vectorstore import upsert_text, upsert_image_from_bytes
from app.services.storage import upload_bytes
from app.services.image_tuning import tune_for_vision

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


def _extract_individual_fields(fields: dict) -> dict:
    """Extract individual fields from the OCR fields dictionary"""
    extracted = {}
    
    # Map common field names to database columns
    field_mapping = {
        'license_plate': ['license_plate', 'no_polisi', 'plate_number'],
        'quality_grade': ['grade', 'quality_grade', 'nilai_mutu', 'grade'],
        'quality_grade_letter': ['grade_letter', 'quality_grade', 'nilai_mutu', 'grade'],
        'quality_grade_code': ['grade_code', 'quality_code', 'kode_mutu', 'code'],
        'no_spta': ['no_spta', 'spta', 'spta_number'],
        'block_name': ['block_name', 'nama_blok', 'blok'],
        'block_code': ['block_code', 'kode_blok', 'code'],
        'timestamp_raw': ['timestamp_raw', 'waktu', 'datetime', 'time']
    }
    
    for db_field, possible_keys in field_mapping.items():
        for key in possible_keys:
            if key in fields and fields[key]:
                extracted[db_field] = str(fields[key])
                break
        else:
            extracted[db_field] = None
    
    return extracted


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
      3) Simpan hasil ke DB (raw_text + fields + individual columns)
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
        job.started_at = datetime.now(timezone(timedelta(hours=7)))
        db.commit()

        # get file
        file: models.File | None = db.get(models.File, job.file_id)
        if not file:
            raise RuntimeError(f"File {job.file_id} not found for job {job_id}")

        bucket = file.bucket or settings.minio_bucket
        img_bytes = get_object_bytes(bucket, file.object_name)

        fields, raw_text = read_overlay_fields(img_bytes)

        # Extract individual fields for database columns
        individual_fields = _extract_individual_fields(fields)

        # save ocr result to job (both original fields and individual columns)
        job.raw_text = raw_text
        job.fields = fields
        job.license_plate = individual_fields['license_plate']
        letter = individual_fields['quality_grade_letter'] or ''
        code = individual_fields['quality_grade_code'] or ''
        if letter and code:
            job.quality_grade = f"{letter} / {code}"
        elif letter or code:
            job.quality_grade = letter or code
        else:
            job.quality_grade = None
        job.quality_grade_letter = letter
        job.quality_grade_code = code
        job.no_spta = individual_fields['no_spta']
        job.block_name = individual_fields['block_name']
        job.block_code = individual_fields['block_code']
        job.timestamp_info = individual_fields['timestamp_raw']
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

        tuned_bytes = None
        tuned_object_name = None
        tuned_meta = None
        try:
            tuned_bytes, tuned_meta = tune_for_vision(img_bytes)
            tuned_object_name = f"tunning/{file.object_name}"
            if tuned_object_name.count("tunning/") > 1:
                tuned_object_name = tuned_object_name.replace("tunning/tunning/", "tunning/", 1)
            upload_bytes(bucket, tuned_object_name, tuned_bytes, content_type="image/jpeg")
        except Exception as e:
            logger.exception("Tuning image failed: %s", e)

        # Vector image (gunakan gambar hasil tuning jika ada)
        try:
            if individual_fields['quality_grade_letter'] or fields.get("grade_letter"):
                # Pakai tuned image untuk embedding bila tersedia; fallback ke original
                source_bytes = tuned_bytes if tuned_bytes else img_bytes
                payload = {
                    "file_id": str(file.id),
                    "grade": individual_fields['quality_grade_letter'] or fields.get("grade_letter"),
                    "license_plate": individual_fields['license_plate'],
                    "block_name": individual_fields['block_name'],
                    "bucket": bucket,
                    "object_name": file.object_name,
                    "tuned_object_name": tuned_object_name or "",
                    "tuning": tuned_meta or {},
                }
                vec = upsert_image_from_bytes(source_bytes, payload)
                logger.info("Qdrant image vector inserted, shape=%s", getattr(vec, "shape", None))
        except Exception as e:
            logger.exception("Failed upsert_image_vector to Qdrant: %s", e)

        # selesai
        job.status = "done"
        job.finished_at = datetime.now(timezone(timedelta(hours=7)))
        db.commit()

        return {"job_id": job_id, "status": "done", "fields": fields}

    except Exception as e:
        logger.exception("OCR job %s failed: %s", job_id, e)
        try:
            job = db.get(models.OcrJob, job_id)
            if job:
                job.status = "error"
                job.error = str(e)
                job.finished_at = datetime.now(timezone(timedelta(hours=7)))
                db.commit()
        finally:
            raise
    finally:
        db.close()
