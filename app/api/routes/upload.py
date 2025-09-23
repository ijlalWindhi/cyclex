from __future__ import annotations

import hashlib
from io import BytesIO
from uuid import uuid4
from typing import Optional, Tuple
from fastapi import APIRouter, File, UploadFile
from PIL import Image

from app.core.config import get_settings
from app.db import models
from app.db.session import SessionLocal
from app.schemas.schemas import JobStatus, UploadResponse
from app.services.storage import upload_bytes
from app.tasks.ocr_tasks import process_job
from app.utils.http import error_response, ok_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter(prefix="/ocr", tags=["ocr"])


# -------------------------
# Small helpers (non-breaking)
# -------------------------

def _sha256(data: bytes) -> str:
    """Return SHA-256 hex digest for given bytes."""
    return hashlib.sha256(data).hexdigest()


def _is_image_content_type(ct: Optional[str]) -> bool:
    return bool(ct and ct.startswith("image/"))


def _probe_image_size(content: bytes) -> Tuple[Optional[int], Optional[int]]:
    """Best-effort to read image dimension; returns (width, height) or (None, None)."""
    try:
        with Image.open(BytesIO(content)) as img:
            img.load()
            w, h = img.size
            return int(w), int(h)
    except Exception:
        return None, None


# -------------------------
# Routes
# -------------------------

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Purpose: Upload an image to MinIO, create a File & OcrJob rows, then queue OCR task.
    Response: UploadResponse + stringified IDs (kept for backward-compat).
    """
    db = SessionLocal()
    try:
        content = await file.read()
        if not content:
            return error_response("EMPTY_FILE", "Uploaded file is empty", status_code=400)

        checksum = _sha256(content)
        width: Optional[int] = None
        height: Optional[int] = None

        if _is_image_content_type(file.content_type):
            width, height = _probe_image_size(content)

        # Storage object key (unchanged pattern)
        object_name = f"knowledge/{uuid4()}_{file.filename}"

        # Upload to MinIO
        upload_bytes(settings.minio_bucket, object_name, content, file.content_type)

        # Persist File row
        f = models.File(
            bucket=settings.minio_bucket,
            object_name=object_name,
            filename=file.filename,
            content_type=file.content_type,
            size=len(content),
            checksum=checksum,
            width=width,
            height=height,
        )
        db.add(f)
        db.commit()
        db.refresh(f)

        # Create OCR job row
        job = models.OcrJob(file_id=f.id, lang=settings.ocr_lang, status="queued")
        db.add(job)
        db.commit()
        db.refresh(job)

        # Enqueue Celery task (fire-and-forget)
        process_job.delay(str(job.id))

        upload_response = UploadResponse(
            file_id=f.id,
            job_id=job.id,
            object_name=object_name,
            bucket=settings.minio_bucket,
        )

        return ok_response(
            data={**upload_response.dict(), "file_id": str(f.id), "job_id": str(job.id)},
            message="File uploaded successfully and OCR job queued",
            status_code=201,
        )

    except Exception as e:
        db.rollback()
        logger.exception("Failed to upload file: %s", e)
        return error_response("UPLOAD_ERROR", "Failed to upload file", status_code=500)
    finally:
        db.close()


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    """
    Purpose: Return OCR job status & extracted fields for a given job_id.
    """
    db = SessionLocal()
    try:
        job: models.OcrJob | None = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        if not job:
            return error_response("JOB_NOT_FOUND", "Job not found", status_code=404)

        job_status = JobStatus(
            job_id=job.id,
            status=job.status,
            error=job.error,
            fields=job.fields,
            raw_text=job.raw_text,
            license_plate=job.license_plate,
            quality_grade=job.quality_grade,
            no_spta=job.no_spta,
            block_name=job.block_name,
            block_code=job.block_code,
            timestamp_info=job.timestamp_info,
        )
        return ok_response(data=job_status, message="Job status retrieved successfully")

    except Exception as e:
        logger.exception("Failed to retrieve job status: %s", e)
        return error_response(
            "JOB_GET_ERROR",
            "Failed to retrieve job status",
            status_code=500,
            description=f"Failed to retrieve job status: {str(e)}",
        )
    finally:
        db.close()


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """
    Purpose: Reset an errored job back to 'queued' and re-enqueue the OCR task.
    Constraints: Only jobs with status == 'error' can be retried.
    """
    db = SessionLocal()
    try:
        job: models.OcrJob | None = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        if not job:
            return error_response("JOB_NOT_FOUND", "Job not found", status_code=404)

        if job.status != "error":
            return error_response(
                "INVALID_STATUS",
                f"Only jobs with 'error' status can be retried. Current status: {job.status}",
                status_code=400,
            )

        file: models.File | None = db.query(models.File).filter(models.File.id == job.file_id).first()
        if not file:
            return error_response(
                "FILE_NOT_FOUND",
                f"File with ID {job.file_id} associated with this job not found",
                status_code=404,
            )

        # Reset job fields
        job.status = "queued"
        job.error = None
        job.started_at = None
        job.finished_at = None

        job.raw_text = None
        job.fields = None
        job.license_plate = None
        job.quality_grade = None
        job.quality_grade_letter = None
        job.quality_grade_code = None
        job.no_spta = None
        job.block_name = None
        job.block_code = None
        job.timestamp_info = None

        db.commit()

        # Re-enqueue
        process_job.delay(str(job_id))

        return ok_response(
            data={"job_id": str(job_id), "status": "queued", "message": "Job has been queued for retry"},
            message="Job retry initiated successfully",
        )

    except Exception as e:
        db.rollback()
        logger.exception("Failed to initiate job retry: %s", e)
        return error_response(
            "JOB_RETRY_ERROR",
            "Failed to initiate job retry",
            status_code=500,
            description=f"Failed to initiate job retry: {str(e)}",
        )
    finally:
        db.close()
