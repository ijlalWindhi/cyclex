from fastapi import APIRouter, UploadFile, File, HTTPException
from uuid import uuid4
from app.core.config import get_settings
from app.schemas.schemas import UploadResponse, JobStatus, SearchRequest, ClassifyResponse, ClassifyNeighbor
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import upload_bytes
from app.tasks.ocr_tasks import process_job
from app.services.vectorstore import search_text, search_image_vector
from app.services.image_features import compute_features

settings = get_settings()
router = APIRouter(prefix="/api")

@router.post("/upload", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...)):
    content = await file.read()
    object_name = f"{uuid4()}_{file.filename}"
    upload_bytes(settings.minio_bucket, object_name, content, file.content_type)

    db = SessionLocal()
    try:
        f = models.File(bucket=settings.minio_bucket, object_name=object_name, filename=file.filename, content_type=file.content_type, size=len(content))
        db.add(f)
        db.commit()
        db.refresh(f)

        file_id = f.id
        job = models.OcrJob(file_id=file_id, lang=settings.ocr_lang, status="queued")
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id
    finally:
        db.close()

    process_job.delay(str(job_id))

    return UploadResponse(file_id=file_id, job_id=job_id, object_name=object_name, bucket=settings.minio_bucket)

@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    db = SessionLocal()
    try:
        job = db.query(models.OcrJob).filter(models.OcrJob.id == job_id).first()
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return JobStatus(job_id=job.id, status=job.status, error=job.error, fields=job.fields, raw_text=job.raw_text)
    finally:
        db.close()

@router.post("/search")
def search(req: SearchRequest):
    return {"results": search_text(req.query, req.top_k)}

@router.post("/classify", response_model=ClassifyResponse)
async def classify_image(file: UploadFile = File(...), top_k: int = 7):
    content = await file.read()
    vec = compute_features(content)
    hits = search_image_vector(vec, top_k=top_k)
    if not hits:
        return ClassifyResponse(predicted_grade="UNKNOWN", confidence=0.0, neighbors=[])

    # majority vote grade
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
    return ClassifyResponse(predicted_grade=predicted, confidence=round(conf,3), neighbors=neighbors)