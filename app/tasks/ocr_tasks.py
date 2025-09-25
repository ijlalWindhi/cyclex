from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from psycopg.errors import Error as PsycopgError

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import get_object_bytes, upload_bytes
from app.services.ocr import read_overlay_fields
from app.services.parser import canonical_text
from app.services.vectorstore import upsert_text, upsert_image_from_bytes
from app.services.image_tuning import tune_for_vision
from app.tasks.celery_app import celery_app
from app.services.llm import extract_overlay_fields
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# -------------------------
# Helpers
# -------------------------

def _now_jkt() -> datetime:
    """Return current time in UTC+7 (Asia/Jakarta equivalent offset)."""
    return datetime.now(timezone(timedelta(hours=7)))


def _run_async(coro_func, *args, **kwargs):
    """
    Run an async coroutine from a (sync) Celery worker.
    Use asyncio.run; if an event loop exists, create a temporary loop.
    """
    try:
        return asyncio.run(coro_func(*args, **kwargs))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(coro_func(*args, **kwargs))
        finally:
            asyncio.set_event_loop(None)
            loop.close()


def _extract_individual_fields(fields: dict) -> dict:
    """
    Purpose: Map heterogeneous OCR/LLM output keys to standardized DB columns.
    Notes:
      - Picks the first non-empty value among possible aliases per target field.
      - Returns None for missing values.
    """
    extracted: Dict[str, Optional[str]] = {}

    # Map common field names to database columns (ordered by preference)
    field_mapping = {
        "license_plate": ["license_plate", "no_polisi", "plate_number"],
        "quality_grade": ["grade", "quality_grade", "nilai_mutu"],
        "quality_grade_letter": ["grade_letter", "quality_grade", "nilai_mutu"],
        "quality_grade_code": ["grade_code", "quality_code", "kode_mutu", "code"],
        "no_spta": ["no_spta", "spta", "spta_number"],
        "block_name": ["block_name", "nama_blok", "blok"],
        "block_code": ["block_code", "kode_blok", "code"],
        "timestamp_raw": ["timestamp_raw", "waktu", "datetime", "time"],
    }

    for db_field, aliases in field_mapping.items():
        val: Optional[str] = None
        for key in aliases:
            if key in fields and fields[key]:
                val = str(fields[key])
                break
        extracted[db_field] = val

    return extracted


def _merge_fields_use_llm_when_diff(ocr: dict, llm: dict) -> dict:
    """
    Merge OCR & LLM results:
      - For each target key, if LLM's value is non-empty and different from OCR, override with LLM.
      - Keep other OCR values intact.
      - Enforce consistency: grade == grade_letter when present.
    """
    if not llm:
        return ocr

    merged = dict(ocr)  # shallow copy
    keys = [
        "license_plate",
        "grade_letter",
        "grade_code",
        "grade",
        "spta",
        "block_name",
        "block_code",
        "timestamp_raw",
    ]

    for k in keys:
        v_ocr = (ocr.get(k) or "").strip() if isinstance(ocr.get(k), str) else (ocr.get(k) or "")
        v_llm = (llm.get(k) or "").strip() if isinstance(llm.get(k), str) else (llm.get(k) or "")
        if v_llm and v_llm != v_ocr:
            logger.info("OCR reconcile: override %s | ocr='%s' -> llm='%s'", k, v_ocr, v_llm)
            merged[k] = v_llm

    # keep grade equal to grade_letter if present
    if merged.get("grade_letter") and merged.get("grade") != merged.get("grade_letter"):
        merged["grade"] = merged["grade_letter"]

    return merged


@contextmanager
def _db_session():
    """
    Context-managed SQLAlchemy session.
    Commit on success; rollback on any failure; always close.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# -------------------------
# Celery task
# -------------------------

@celery_app.task(
    name="app.tasks.ocr_tasks.process_job",
    bind=True,
    max_retries=5,
    autoretry_for=(OperationalError, PsycopgError),
    retry_backoff=True,
    retry_jitter=True,
)
def process_job(self, job_id: str) -> dict:
    """
    OCR pipeline for a single file:
      1) Load job & file metadata; mark job 'processing'
      2) Download image → OCR overlay → optional LLM field extraction → reconcile
      3) Persist OCR results to DB (raw_text + structured fields + denormalized columns)
      4) Build canonical text (6 lines) → upsert to Qdrant (text)
      5) If a grade is present → tune image → upsert to Qdrant (image)
      6) Mark job 'done'
    """
    # === Phase 1: load job & file, mark "processing" (short transaction)
    with _db_session() as db:
        job: models.OcrJob | None = db.get(models.OcrJob, job_id)
        if not job:
            raise RuntimeError(f"OCR job {job_id} not found")
        job.status = "processing"
        job.engine = "tesseract"
        job.lang = settings.ocr_lang
        job.started_at = _now_jkt()

        file: models.File | None = db.get(models.File, job.file_id)
        if not file:
            raise RuntimeError(f"File {job.file_id} not found for job {job_id}")

        bucket = file.bucket or settings.minio_bucket
        object_name = file.object_name
        file_id_str = str(file.id)

    # === Phase 2: I/O heavy work outside transaction
    img_bytes = get_object_bytes(bucket, object_name)

    # OCR (overlay ROI + multipass)
    fields, raw_text = read_overlay_fields(img_bytes)

    # Optional: use LLM to extract overlay fields & reconcile with OCR
    # try:
    #     llm_fields = _run_async(extract_overlay_fields, img_bytes, content_type="image/jpeg")
    # except Exception as e:
    #     llm_fields = None
    #     logger.warning("LLM overlay extract failed: %s", e)

    # if llm_fields:
    #     fields = _merge_fields_use_llm_when_diff(fields, llm_fields)

    individual_fields = _extract_individual_fields(fields)

    # Image tuning (nice-to-have; failure is non-fatal)
    tuned_bytes: Optional[bytes] = None
    tuned_object_name: Optional[str] = None
    tuned_meta: Optional[dict] = None
    try:
        tuned_bytes, tuned_meta = tune_for_vision(img_bytes, panel_mode="fixed")
        # Keep original "tunning" path prefix for compatibility with existing consumers
        tuned_object_name = f"tunning/{object_name}"
        if tuned_object_name.count("tunning/") > 1:
            tuned_object_name = tuned_object_name.replace("tunning/tunning/", "tunning/", 1)
        upload_bytes(bucket, tuned_object_name, tuned_bytes, content_type="image/jpeg")
    except Exception as e:
        logger.exception("Tuning image failed: %s", e)

    # === Phase 3: persist OCR result on the job (short transaction)
    with _db_session() as db:
        job = db.get(models.OcrJob, job_id)
        if not job:
            raise RuntimeError(f"OCR job {job_id} not found (post OCR)")
        job.raw_text = raw_text
        job.fields = fields

        job.license_plate = individual_fields["license_plate"]

        letter = individual_fields["quality_grade_letter"] or ""
        code = individual_fields["quality_grade_code"] or ""
        if letter and code:
            job.quality_grade = f"{letter} / {code}"
        elif letter or code:
            job.quality_grade = letter or code
        else:
            job.quality_grade = None

        job.quality_grade_letter = letter
        job.quality_grade_code = code
        job.no_spta = individual_fields["no_spta"]
        job.block_name = individual_fields["block_name"]
        job.block_code = individual_fields["block_code"]
        job.timestamp_info = individual_fields["timestamp_raw"]

    # === Phase 4: create canonical document & index text (short transactions)
    doc_text = canonical_text(fields)

    with _db_session() as db:
        doc = models.Document(file_id=file_id_str, text=doc_text, meta=fields)
        db.add(doc)

    # Fetch latest doc id for this file (safe when 1 doc/file)
    doc_id: str = ""
    with _db_session() as db:
        last_doc = (
            db.query(models.Document)
            .filter(models.Document.file_id == file_id_str)
            .order_by(models.Document.created_at.desc())
            .first()
        )
        doc_id = str(last_doc.id) if last_doc else ""

    # Index to Qdrant (text)
    try:
        if doc_id:
            upsert_text(doc_id, doc_text, fields)
    except Exception as e:
        logger.exception("Failed upsert_text to Qdrant: %s", e)

    # Vector image (use tuned image when available), only if we have grade
    try:
        if individual_fields["quality_grade_letter"] or fields.get("grade_letter"):
            source_bytes = tuned_bytes if tuned_bytes else img_bytes
            payload = {
                "file_id": file_id_str,
                "grade": individual_fields["quality_grade_letter"] or fields.get("grade_letter"),
                "license_plate": individual_fields["license_plate"],
                "block_name": individual_fields["block_name"],
                "bucket": bucket,
                "object_name": object_name,
                "tuned_object_name": tuned_object_name or "",
                "tuning": tuned_meta or {},
            }
            vec = upsert_image_from_bytes(source_bytes, payload)
            logger.info("Qdrant image vector inserted, shape=%s", getattr(vec, "shape", None))
    except Exception as e:
        logger.exception("Failed upsert_image_vector to Qdrant: %s", e)

    # === Phase 5: finalize job (short transaction)
    try:
        with _db_session() as db:
            job = db.get(models.OcrJob, job_id)
            if not job:
                raise RuntimeError(f"OCR job {job_id} not found (finalize)")
            job.status = "done"
            job.finished_at = _now_jkt()
    except (OperationalError, PsycopgError):
        raise
    except SQLAlchemyError as e:
        logger.exception("Finalize job failed: %s", e)
        raise

    return {"job_id": job_id, "status": "done", "fields": fields}
