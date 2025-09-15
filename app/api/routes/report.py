import math
from typing import Optional
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from sqlalchemy import or_
from app.core.config import get_settings
from datetime import datetime
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import presigned_get
from app.schemas.schemas import FileListResponse

settings = get_settings()
router = APIRouter(prefix="/report", tags=["report"])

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


@router.get("/list")
def list_reports(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    quality_grade_filter: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None, description="Date filter (YYYY-MM-DD)"),
):
    db = SessionLocal()
    try:
        query = db.query(models.Report)
        
        # Apply filters
        if search:
            query = query.filter(
                or_(
                    models.Report.filename.ilike(f"%{search}%")
                )
            )
        
        # Get total count
        total_count = query.count()
        
        # Apply pagination
        offset = (page - 1) * page_size
        files_jobs = query.offset(offset).limit(page_size).all()
        
        # Format response
        files_data = []
        for file_obj in files_jobs:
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
            
            files_data.append({
                "id": str(file_obj.id),
                "filename": file_obj.filename,
                "grade": file_obj.grade,
                "pol": file_obj.pol,
                "brix": file_obj.brix,
                "sugar_yield": file_obj.sugar_yield,
                "maturity": file_obj.maturity,
                "file_url": file_url,
            })
        
        total_pages = math.ceil(total_count / page_size)
        # query = query.order_by(models.OcrJob.started_at.desc())
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": {
                    "reports": files_data,
                    "pagination": {
                        "page": page,
                        "page_size": page_size,
                        "total_count": total_count,
                        "total_pages": total_pages,
                        "has_next": page < total_pages,
                        "has_prev": page > 1
                    }
                },
                "message": "Reports retrieved successfully"
            })
        )
        
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve reports",
                "error": {
                    "code": "REPORTS_GET_ERROR",
                    "message": f"Failed to retrieve reports: {str(e)}"
                }
            }
        )
    finally:
        db.close()