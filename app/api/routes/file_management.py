import math
from typing import Optional
from datetime import datetime
from fastapi import APIRouter, Query
from sqlalchemy import or_

from app.db.session import SessionLocal
from app.db import models
from app.schemas.schemas import FileListResponse, FileDetailResponse
from app.services.storage import presigned_get
from app.utils.logger import get_logger
from app.utils.http import ok_response, error_response
from app.utils.format import (
    format_timestamp_for_display,
    format_size,
    format_time_for_display
)

logger = get_logger(__name__)
router = APIRouter(prefix="/file-management", tags=["file management"])

@router.get("/files/{file_id}")
def get_file_detail(file_id: str):
    db = SessionLocal()
    try:
        file_obj = db.query(models.File).filter(models.File.id == file_id).first()
        if not file_obj:
            return error_response("FILE_NOT_FOUND", "File not found", status_code=404)

        ocr_job = db.query(models.OcrJob).filter(models.OcrJob.file_id == file_obj.id).first()
        file_format = None
        if file_obj.content_type:
            file_format = file_obj.content_type.split('/')[-1].upper()
        elif '.' in file_obj.filename:
            file_format = file_obj.filename.split('.')[-1].upper()

        file_url = None
        try:
            file_url = presigned_get(
                bucket=file_obj.bucket,
                object_name=file_obj.object_name,
                expires_minutes=60,
                content_type=file_obj.content_type,
                filename=file_obj.filename,
            )
        except Exception:
            file_url = None

        formatted_timestamp = None
        if ocr_job and ocr_job.timestamp_info:
            formatted_timestamp = format_timestamp_for_display(ocr_job.timestamp_info)
        
        file_detail = FileDetailResponse(
            id=file_obj.id,
            file_name=file_obj.filename,
            file_size=format_size(file_obj.size),
            file_format=file_format,
            file_url=file_url,
            license_plate=ocr_job.license_plate if ocr_job else None,
            quality_grade=ocr_job.quality_grade if ocr_job else None,
            no_spta=ocr_job.no_spta if ocr_job else None,
            block_name=ocr_job.block_name if ocr_job else None,
            block_code=ocr_job.block_code if ocr_job else None,
            timestamp=formatted_timestamp,
            started_at=format_time_for_display(ocr_job.started_at, fmt="%d-%m-%Y %H:%M:%S") if ocr_job and ocr_job.started_at else None,
            finished_at=format_time_for_display(ocr_job.finished_at, fmt="%d-%m-%Y %H:%M:%S") if ocr_job and ocr_job.finished_at else None,
            duration_seconds=(ocr_job.finished_at - ocr_job.started_at).seconds if ocr_job and ocr_job.started_at and ocr_job.finished_at else None,
            error=ocr_job.error if ocr_job else None
        )

        return ok_response(
            data=file_detail,
            message="File detail retrieved successfully"
        )
        
    except Exception as e:
        db.rollback()
        logger.error("Failed to retrieve file detail: %s", e)
        return error_response("FILE_DETAIL_ERROR", "Failed to retrieve file detail", status_code=500, description=f"Failed to initiate job retry: {str(e)}")

    finally:
        db.close()

@router.get("/files")
def list_files(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    quality_grade_filter: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None, description="Date filter (YYYY-MM-DD)"),
):
    db = SessionLocal()
    try:
        query = db.query(models.File, models.OcrJob).outerjoin(
            models.OcrJob, models.File.id == models.OcrJob.file_id
        )

        if search:
            query = query.filter(
                or_(
                    models.File.filename.ilike(f"%{search}%"),
                    models.OcrJob.license_plate.ilike(f"%{search}%"),
                    models.OcrJob.block_name.ilike(f"%{search}%")
                )
            )
        
        if quality_grade_filter:
            query = query.filter(models.OcrJob.quality_grade_letter == quality_grade_filter)
            
        if status_filter:
            query = query.filter(models.OcrJob.status == status_filter)

        if date:
            date_conditions = []
            
            if date:
                try:
                    from_date = datetime.strptime(date, "%Y-%m-%d")
                    date_conditions.append(
                        or_(
                            models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%b %d %Y')}%"),
                            models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%B %d %Y')}%"),
                            models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%m/%d/%Y')}%"),
                            models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%d/%m/%Y')}%")
                        )
                    )
                except ValueError:
                    pass

            if date_conditions:
                if date:
                    query = query.filter(or_(*date_conditions))
        
        query = query.order_by(models.OcrJob.started_at.desc())
        total_count = query.count()
        offset = (page - 1) * page_size
        files_jobs = query.offset(offset).limit(page_size).all()
        
        # Format response
        files_data = []
        for file_obj, job_obj in files_jobs:
            formatted_timestamp = None
            if job_obj and job_obj.timestamp_info:
                formatted_timestamp = format_timestamp_for_display(job_obj.timestamp_info)

            file_url = None
            try:
                file_url = presigned_get(
                    bucket=file_obj.bucket,
                    object_name=file_obj.object_name,
                    expires_minutes=60,
                    content_type=file_obj.content_type,
                    filename=file_obj.filename,
                )
            except Exception:
                file_url = None
            
            files_data.append(FileListResponse(
                file_name=file_obj.filename,
                no_spta=job_obj.no_spta if job_obj else None,
                quality_grade=job_obj.quality_grade if job_obj else None,
                timestamp=formatted_timestamp,
                status=job_obj.status if job_obj else "no_job",
                id=file_obj.id if file_obj else None,
                file_size=format_size(file_obj.size),
                file_url=file_url,
                job_id=job_obj.id if job_obj else None,
                started_at=format_time_for_display(job_obj.started_at, fmt="%d-%m-%Y %H:%M:%S") if job_obj and job_obj.started_at else None,
                finished_at=format_time_for_display(job_obj.finished_at, fmt="%d-%m-%Y %H:%M:%S") if job_obj and job_obj.finished_at else None,
                duration_seconds=(job_obj.finished_at - job_obj.started_at).seconds if job_obj and job_obj.started_at and job_obj.finished_at else None,
                error=job_obj.error if job_obj else None
            ))
        
        total_pages = math.ceil(total_count / page_size)
        
        return ok_response(
            data={
                "files": [file.model_dump() for file in files_data],
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_count": total_count,
                    "total_pages": total_pages,
                    "has_next": page < total_pages,
                    "has_prev": page > 1
                }
            }
        )

    except Exception as e:
        logger.error("Failed to retrieve files: %s", e)
        return error_response("FILES_GET_ERROR", "Failed to retrieve files", status_code=500, description=f"Failed to retrieve files: {str(e)}")

    finally:
        db.close()