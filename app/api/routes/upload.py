from fastapi import APIRouter, UploadFile, File
from uuid import uuid4
import hashlib
from io import BytesIO
from PIL import Image

from app.core.config import get_settings
from app.schemas.schemas import UploadResponse, JobStatus
from app.db.session import SessionLocal
from app.db import models
from app.utils.logger import get_logger
from app.services.storage import upload_bytes
from app.tasks.ocr_tasks import process_job
from app.utils.http import ok_response, error_response

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(prefix="/ocr", tags=["ocr"])

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    db = SessionLocal()
    try:
        content = await file.read()
        if not content:
            return error_response("EMPTY_FILE", "Uploaded file is empty", status_code=400)

        # --- calculate checksum & dimension ---
        checksum = hashlib.sha256(content).hexdigest()
        width = height = None
        if (file.content_type or "").startswith("image/"):
            try:
                with Image.open(BytesIO(content)) as img:
                    img.load()
                    width, height = img.size
            except Exception:
                width = height = None

        object_name = f"knowledge/{uuid4()}_{file.filename}"
        
        # Upload to storage
        upload_bytes(settings.minio_bucket, object_name, content, file.content_type)

        # Save file record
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

        file_id = f.id
        
        # Create OCR job
        job = models.OcrJob(file_id=file_id, lang=settings.ocr_lang, status="queued")
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

        # Start background task
        process_job.delay(str(job_id))

        upload_response = UploadResponse(
            file_id=file_id, 
            job_id=job_id, 
            object_name=object_name, 
            bucket=settings.minio_bucket
        )
        
        return ok_response(
            data={
                **upload_response.dict(),
                "file_id": str(file_id),
                "job_id": str(job_id),
            },
            message="File uploaded successfully and OCR job queued",
            status_code=201
        )
        
    except Exception as e:
        db.rollback()
        logger.exception("Failed to upload file: %s", e)
        return error_response("UPLOAD_ERROR", "Failed to upload file", status_code=500)
        
    finally:
        db.close()

@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    db = SessionLocal()
    try:
        job = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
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
            timestamp_info=job.timestamp_info
        )
        return ok_response(
            data=job_status,
            message="Job status retrieved successfully"
        )
    except Exception as e:
        logger.exception("Failed to retrieve job status: %s", e)
        return error_response("JOB_GET_ERROR", "Failed to retrieve job status", status_code=500, description=f"Failed to retrieve job status: {str(e)}")
    finally:
        db.close()

@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str):
    db = SessionLocal()
    try:
        job = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        
        if not job:
            return error_response("JOB_NOT_FOUND", "Job not found", status_code=404)

        if job.status != "error":
            return error_response("INVALID_STATUS", f"Only jobs with 'error' status can be retried. Current status: {job.status}", status_code=400)

        file = db.query(models.File).filter(models.File.id == job.file_id).first()
        if not file:
            return error_response("FILE_NOT_FOUND", f"File with ID {job.file_id} associated with this job not found", status_code=404)

        # Reset job status dan error info untuk retry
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
        process_job.delay(str(job_id))
        
        return ok_response(
            data={
                "job_id": str(job_id),
                "status": "queued",
                "message": "Job has been queued for retry"
            },
            message="Job retry initiated successfully"
        )
        
    except Exception as e:
        db.rollback()
        logger.exception("Failed to initiate job retry: %s", e)
        return error_response("JOB_RETRY_ERROR", "Failed to initiate job retry", status_code=500, description=f"Failed to initiate job retry: {str(e)}")
    finally:
        db.close()
