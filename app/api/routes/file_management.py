from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from sqlalchemy import or_
from typing import Optional
import math
import re
from datetime import datetime
from app.core.config import get_settings
from app.schemas.schemas import FileListResponse, FileDetailResponse
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import presigned_get

settings = get_settings()
router = APIRouter(prefix="/file-management", tags=["file management"])

def parse_timestamp_info(timestamp_str: str) -> Optional[datetime]:
    """
    Parse timestamp_info string to extract date components.
    Expected format from OCR: "Aug 02 2024 05:40:00"
    Returns datetime object or None if parsing fails
    """
    if not timestamp_str:
        return None
    
    try:
        cleaned_str = re.sub(r'\s+', ' ', timestamp_str.strip())
        pattern = r'([A-Za-z]{3})\s+(\d{1,2})\s+(\d{4})\s+(\d{1,2}):(\d{1,2}):(\d{1,2})'
        match = re.search(pattern, cleaned_str)
        
        if match:
            month_str, day, year, hour, minute, second = match.groups()

            month_map = {
                'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
            }
            
            month = month_map.get(month_str[:3].capitalize())
            if month:
                return datetime(
                    year=int(year),
                    month=month,
                    day=int(day),
                    hour=int(hour),
                    minute=int(minute),
                    second=int(second)
                )
    except (ValueError, AttributeError):
        pass
    
    return None

def format_timestamp_for_display(timestamp_str: str) -> Optional[str]:
    """
    Format timestamp_info for display as DD-MM-YYYY HH:MM
    """
    parsed_dt = parse_timestamp_info(timestamp_str)
    if parsed_dt:
        return parsed_dt.strftime("%d-%m-%Y %H:%M")
    return timestamp_str

def format_size(size_in_bytes: int) -> str:
    """
    Convert size in bytes to a human-readable format.
    """
    if size_in_bytes < 1024:
        return f"{size_in_bytes} B"
    
    size_kb = size_in_bytes / 1024
    if size_kb < 1024:
        return f"{size_kb:.1f} KB"
    
    size_mb = size_kb / 1024
    if size_mb < 1024:
        return f"{size_mb:.1f} MB"
    
    size_gb = size_mb / 1024
    return f"{size_gb:.1f} GB"

@router.get("/files/{file_id}")
def get_file_detail(file_id: str):
    db = SessionLocal()
    try:
        file_obj = db.query(models.File).filter(models.File.id == file_id).first()
        if not file_obj:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "File not found",
                    "error": {
                        "code": "FILE_NOT_FOUND",
                        "message": "File not found"
                    }
                }
            )
        
        # Get the related OCR job
        ocr_job = db.query(models.OcrJob).filter(models.OcrJob.file_id == file_obj.id).first()

        # Get file format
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

        # Format timestamp untuk display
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
            timestamp=formatted_timestamp
        )

        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": file_detail.dict(),
                "message": "File detail retrieved successfully"
            })
        )
        
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve file detail",
                "error": {
                    "code": "FILE_DETAIL_ERROR",
                    "message": f"Failed to retrieve file detail: {str(e)}"
                }
            }
        )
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
        
        # Apply filters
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
        
        # Get total count
        total_count = query.count()
        
        # Apply pagination
        offset = (page - 1) * page_size
        files_jobs = query.offset(offset).limit(page_size).all()
        
        # Format response
        files_data = []
        for file_obj, job_obj in files_jobs:
            # Format timestamp for display
            formatted_timestamp = None
            if job_obj and job_obj.timestamp_info:
                formatted_timestamp = format_timestamp_for_display(job_obj.timestamp_info)

            # Generate presigned URL seperti di detail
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
                job_id=job_obj.id if job_obj else None
            ))
        
        total_pages = math.ceil(total_count / page_size)
        
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": {
                    "files": [file.model_dump(exclude_none=True) for file in files_data],
                    "pagination": {
                        "page": page,
                        "page_size": page_size,
                        "total_count": total_count,
                        "total_pages": total_pages,
                        "has_next": page < total_pages,
                        "has_prev": page > 1
                    }
                },
                "message": "Files retrieved successfully"
            })
        )
        
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve files",
                "error": {
                    "code": "FILES_GET_ERROR",
                    "message": f"Failed to retrieve files: {str(e)}"
                }
            }
        )
    finally:
        db.close()