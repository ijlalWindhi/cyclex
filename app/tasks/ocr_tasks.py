from __future__ import annotations

import logging, asyncio
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager

from sqlalchemy.exc import OperationalError, SQLAlchemyError
from psycopg.errors import Error as PsycopgError

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models

from app.services.storage import get_object_bytes
from app.services.ocr import read_overlay_fields
from app.services.parser import canonical_text
from app.services.vectorstore import upsert_text, upsert_image_from_bytes
from app.services.storage import upload_bytes
from app.services.image_tuning import tune_for_vision
from app.tasks.celery_app import celery_app
from app.services.llm import extract_overlay_fields

settings = get_settings()
logger = logging.getLogger(__name__)

# -------------------------
# Celery app (queue: ocr)
# -------------------------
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

def _merge_fields_use_llm_when_diff(ocr: dict, llm: dict) -> dict:
    """
    Gabungkan hasil OCR dan LLM. Untuk setiap field target, jika nilai LLM non-kosong
    dan berbeda dengan OCR, pakai nilai LLM. Selain itu biarkan OCR apa adanya.
    Field target mengikuti skema pipeline OCR.
    """
    if not llm:
        return ocr

    merged = dict(ocr)  # copy
    keys = ["license_plate", "grade_letter", "grade_code", "grade", "spta", "block_name", "block_code", "timestamp_raw"]

    for k in keys:
        v_ocr = (ocr.get(k) or "").strip() if isinstance(ocr.get(k), str) else (ocr.get(k) or "")
        v_llm = (llm.get(k) or "").strip() if isinstance(llm.get(k), str) else (llm.get(k) or "")
        if v_llm and v_llm != v_ocr:
            logger.info("OCR reconcile: override %s | ocr='%s' -> llm='%s'", k, v_ocr, v_llm)
            merged[k] = v_llm

    # konsistensi: grade = grade_letter
    if merged.get("grade_letter") and merged.get("grade") != merged.get("grade_letter"):
        merged["grade"] = merged["grade_letter"]

    return merged

@contextmanager
def _db_session():
    """
    Context manager: 1 task = 1 session (atau 1 fase = 1 session).
    Selalu commit jika sukses, rollback jika gagal, dan close di akhir.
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
    Pipeline:
      1) Ambil job & file → unduh gambar dari MinIO
      2) OCR panel hitam per-baris (psm 7) → parse 6 field
      3) Simpan hasil ke DB (raw_text + fields + individual columns)
      4) Bentuk teks kanonik (6 baris) → index ke Qdrant (text)
      5) Jika ada grade: hitung fitur visual → index ke Qdrant (image)
    """
    # === Fase 1: ambil job+file & mark processing (transaksi singkat) ===
    with _db_session() as db:
        job: models.OcrJob | None = db.get(models.OcrJob, job_id)
        if not job:
            raise RuntimeError(f"OCR job {job_id} not found")
        job.status = "processing"
        job.engine = "tesseract"
        job.lang = settings.ocr_lang
        job.started_at = datetime.now(timezone(timedelta(hours=7)))
        file: models.File | None = db.get(models.File, job.file_id)
        if not file:
            raise RuntimeError(f"File {job.file_id} not found for job {job_id}")
        bucket = file.bucket or settings.minio_bucket
        object_name = file.object_name
        file_id_str = str(file.id)

    # === Fase 2: operasi berat di luar transaksi ===
    img_bytes = get_object_bytes(bucket, object_name)
    fields, raw_text = read_overlay_fields(img_bytes)
    img_bytes = get_object_bytes(bucket, object_name)
    fields, raw_text = read_overlay_fields(img_bytes)

    try:
        llm_fields = asyncio.run(extract_overlay_fields(img_bytes, content_type="image/jpeg"))
    except Exception as e:
        llm_fields = None
        logger.warning("LLM overlay extract failed: %s", e)

    if llm_fields:
        fields = _merge_fields_use_llm_when_diff(fields, llm_fields)

    individual_fields = _extract_individual_fields(fields)

    tuned_bytes = None
    tuned_object_name = None
    tuned_meta = None
    try:
        tuned_bytes, tuned_meta = tune_for_vision(img_bytes)
        tuned_object_name = f"tunning/{object_name}"
        if tuned_object_name.count("tunning/") > 1:
            tuned_object_name = tuned_object_name.replace("tunning/tunning/", "tunning/", 1)
        upload_bytes(bucket, tuned_object_name, tuned_bytes, content_type="image/jpeg")
    except Exception as e:
        logger.exception("Tuning image failed: %s", e)

    # === Fase 3: simpan hasil OCR ke DB (transaksi singkat) ===
    with _db_session() as db:
        job = db.get(models.OcrJob, job_id)
        if not job:
            raise RuntimeError(f"OCR job {job_id} not found (post OCR)")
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

    # === Fase 4: buat dokumen kanonik & commit (transaksi singkat) ===
    doc_text = canonical_text(fields)
    with _db_session() as db:
        doc = models.Document(file_id=file_id_str, text=doc_text, meta=fields)
        db.add(doc)
        # setelah commit oleh context manager, doc.id sudah tersedia
    doc_id: str
    with _db_session() as db:
        # ambil id dokumen terakhir untuk file ini (aman jika 1 doc/file)
        last_doc = (
            db.query(models.Document)
            .filter(models.Document.file_id == file_id_str)
            .order_by(models.Document.created_at.desc())
            .first()
        )
        doc_id = str(last_doc.id) if last_doc else ""

    # index ke Qdrant (text)
    try:
        if doc_id:
            upsert_text(doc_id, doc_text, fields)
    except Exception as e:
        logger.exception("Failed upsert_text to Qdrant: %s", e)

    # Vector image (gunakan gambar hasil tuning jika ada)
    try:
        if individual_fields['quality_grade_letter'] or fields.get("grade_letter"):
            source_bytes = tuned_bytes if tuned_bytes else img_bytes
            payload = {
                "file_id": file_id_str,
                "grade": individual_fields['quality_grade_letter'] or fields.get("grade_letter"),
                "license_plate": individual_fields['license_plate'],
                "block_name": individual_fields['block_name'],
                "bucket": bucket,
                "object_name": object_name,
                "tuned_object_name": tuned_object_name or "",
                "tuning": tuned_meta or {},
            }
            vec = upsert_image_from_bytes(source_bytes, payload)
            logger.info("Qdrant image vector inserted, shape=%s", getattr(vec, "shape", None))
    except Exception as e:
        logger.exception("Failed upsert_image_vector to Qdrant: %s", e)

    # === Fase 5: selesai (transaksi singkat) ===
    try:
        with _db_session() as db:
            job = db.get(models.OcrJob, job_id)
            if not job:
                raise RuntimeError(f"OCR job {job_id} not found (finalize)")
            job.status = "done"
            job.finished_at = datetime.now(timezone(timedelta(hours=7)))
    except (OperationalError, PsycopgError):
        raise
    except SQLAlchemyError as e:
        logger.exception("Finalize job failed: %s", e)
        raise

    return {"job_id": job_id, "status": "done", "fields": fields}
