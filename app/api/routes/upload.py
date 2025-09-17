from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from uuid import uuid4
from app.core.config import get_settings
from app.schemas.schemas import UploadResponse, JobStatus, SearchRequest, ClassifyResponse, ClassifyNeighbor, FileListResponse, FileDetailResponse
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import upload_bytes
from app.tasks.ocr_tasks import process_job, celery_app
from app.services.vectorstore import search_text, search_image_vector
from app.services.image_features import compute_features

settings = get_settings()
router = APIRouter(prefix="/ocr", tags=["ocr"])

@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    db = SessionLocal()
    try:
        content = await file.read()
        if not content:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Uploaded file is empty",
                    "error": {
                        "code": "EMPTY_FILE",
                        "message": "Uploaded file is empty"
                    }
                }
            )
        
        object_name = f"knowledge/{uuid4()}_{file.filename}"
        
        # Upload to storage
        upload_bytes(settings.minio_bucket, object_name, content, file.content_type)

        # Save file record
        f = models.File(
            bucket=settings.minio_bucket, 
            object_name=object_name, 
            filename=file.filename, 
            content_type=file.content_type, 
            size=len(content)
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
        
        return JSONResponse(
            status_code=201,
            content={
                "success": True,
                "data": {
                    **upload_response.dict(),
                    "file_id": str(file_id),
                    "job_id": str(job_id),
                },
                "message": "File uploaded successfully and OCR job queued"
            }
        )
        
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to upload file",
                "error": {
                    "code": "UPLOAD_ERROR",
                    "message": f"Failed to upload file: {str(e)}"
                }
            }
        )
    finally:
        db.close()

@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    db = SessionLocal()
    try:
        job = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        if not job:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "Job not found",
                    "error": {
                        "code": "JOB_NOT_FOUND",
                        "message": "Job not found"
                    }
                }
            )
        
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
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": job_status.dict(),
                "message": "Job status retrieved successfully"
            })
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve job status",
                "error": {
                    "code": "JOB_GET_ERROR",
                    "message": f"Failed to retrieve job status: {str(e)}"
                }
            }
        )
    finally:
        db.close()

@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str):
    db = SessionLocal()
    try:
        job = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        
        if not job:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "Job not found",
                    "error": {
                        "code": "JOB_NOT_FOUND",
                        "message": f"Job with ID {job_id} not found"
                    }
                }
            )

        if job.status != "error":
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": f"Job cannot be retried. Current status: {job.status}",
                    "error": {
                        "code": "INVALID_STATUS",
                        "message": f"Only jobs with 'error' status can be retried. Current status: {job.status}"
                    }
                }
            )

        file = db.query(models.File).filter(models.File.id == job.file_id).first()
        if not file:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "Associated file not found",
                    "error": {
                        "code": "FILE_NOT_FOUND",
                        "message": f"File with ID {job.file_id} associated with this job not found"
                    }
                }
            )
        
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
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {
                    "job_id": str(job_id),
                    "status": "queued",
                    "message": "Job has been queued for retry"
                },
                "message": "Job retry initiated successfully"
            }
        )
        
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retry job",
                "error": {
                    "code": "RETRY_ERROR",
                    "message": f"Failed to retry job: {str(e)}"
                }
            }
        )
    finally:
        db.close()

@router.post("/search")
def search(req: SearchRequest):
    try:
        results = search_text(req.query, req.top_k)
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {"results": results},
                "message": "Search completed successfully"
            }
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to perform search",
                "error": {
                    "code": "SEARCH_ERROR",
                    "message": f"Failed to perform search: {str(e)}"
                }
            }
        )

@router.post("/classify")
async def classify_image(file: UploadFile = File(...), top_k: int = 7):
    try:
        content = await file.read()
        
        # Validate file content
        if not content:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Uploaded file is empty",
                    "error": {
                        "code": "EMPTY_FILE",
                        "message": "Uploaded file is empty"
                    }
                }
            )
        
        # Compute features
        vec = compute_features(content)
        hits = search_image_vector(vec, top_k=top_k)
        
        if not hits:
            classify_response = ClassifyResponse(predicted_grade="UNKNOWN", confidence=0.0, neighbors=[])
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "data": classify_response.dict(),
                    "message": "Classification completed - no matches found"
                }
            )

        grades = [h["payload"].get("grade","UNKNOWN") for h in hits if h.get("payload")]
        votes = {}
        for i,g in enumerate(grades):
            votes[g] = votes.get(g, 0) + 1/(i+1)  # bobot rank
        predicted = max(votes.items(), key=lambda x:x[1])[0]
        total_w = sum(votes.values())
        conf = (votes[predicted]/total_w) if total_w>0 else 0.0

        neighbors = [
            ClassifyNeighbor(
                score=float(h["score"]),
                grade=h["payload"].get("grade","-"),
                license_plate=h["payload"].get("license_plate"),
                block_name=h["payload"].get("block_name"),
            ) for h in hits
        ]
        
        classify_response = ClassifyResponse(predicted_grade=predicted, confidence=round(conf,3), neighbors=neighbors)
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": classify_response.dict(),
                "message": "Classification completed successfully"
            }
        )
        
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to classify image",
                "error": {
                    "code": "CLASSIFICATION_ERROR",
                    "message": f"Failed to classify image: {str(e)}"
                }
            }
        )