from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from sqlalchemy import or_
from typing import Optional
import math
import re
import time
import logging
from datetime import datetime
from app.core.config import get_settings
from app.schemas.schemas import FileListResponse, FileDetailResponse
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import presigned_get

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

settings = get_settings()
router = APIRouter(prefix="/file-management", tags=["file management"])

def parse_timestamp_info(timestamp_str: str) -> Optional[datetime]:
    """
    Parse timestamp_info string to extract date components.
    Expected format from OCR: "Aug 02 2024 05:40:00"
    Returns datetime object or None if parsing fails
    """
    start_time = time.time()
    
    if not timestamp_str:
        logger.debug(f"parse_timestamp_info: Empty timestamp_str - {time.time() - start_time:.4f}s")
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
                result = datetime(
                    year=int(year),
                    month=month,
                    day=int(day),
                    hour=int(hour),
                    minute=int(minute),
                    second=int(second)
                )
                logger.debug(f"parse_timestamp_info: Success parsing '{timestamp_str}' - {time.time() - start_time:.4f}s")
                return result
    except (ValueError, AttributeError) as e:
        logger.warning(f"parse_timestamp_info: Error parsing '{timestamp_str}': {str(e)} - {time.time() - start_time:.4f}s")
        pass
    
    logger.debug(f"parse_timestamp_info: Failed to parse '{timestamp_str}' - {time.time() - start_time:.4f}s")
    return None

def format_timestamp_for_display(timestamp_str: str) -> Optional[str]:
    """
    Format timestamp_info for display as DD-MM-YYYY HH:MM
    """
    start_time = time.time()
    parsed_dt = parse_timestamp_info(timestamp_str)
    if parsed_dt:
        result = parsed_dt.strftime("%d-%m-%Y %H:%M")
        logger.debug(f"format_timestamp_for_display: Success - {time.time() - start_time:.4f}s")
        return result
    logger.debug(f"format_timestamp_for_display: Fallback to original - {time.time() - start_time:.4f}s")
    return timestamp_str

def format_size(size_in_bytes: int) -> str:
    """
    Convert size in bytes to a human-readable format.
    """
    start_time = time.time()
    
    if size_in_bytes < 1024:
        result = f"{size_in_bytes} B"
    elif size_in_bytes < 1024 * 1024:
        size_kb = size_in_bytes / 1024
        result = f"{size_kb:.1f} KB"
    elif size_in_bytes < 1024 * 1024 * 1024:
        size_mb = size_in_bytes / (1024 * 1024)
        result = f"{size_mb:.1f} MB"
    else:
        size_gb = size_in_bytes / (1024 * 1024 * 1024)
        result = f"{size_gb:.1f} GB"
    
    logger.debug(f"format_size: {size_in_bytes} -> {result} - {time.time() - start_time:.4f}s")
    return result

@router.get("/files/{file_id}")
def get_file_detail(file_id: str):
    request_start = time.time()
    logger.info(f"GET /files/{file_id} - Request started")
    
    db = SessionLocal()
    db_connect_time = time.time()
    logger.info(f"Database connection established - {db_connect_time - request_start:.4f}s")
    
    try:
        # Query file
        query_start = time.time()
        file_obj = db.query(models.File).filter(models.File.id == file_id).first()
        query_file_time = time.time()
        logger.info(f"File query completed - {query_file_time - query_start:.4f}s")
        
        if not file_obj:
            logger.warning(f"File not found: {file_id}")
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
        ocr_query_start = time.time()
        ocr_job = db.query(models.OcrJob).filter(models.OcrJob.file_id == file_obj.id).first()
        ocr_query_time = time.time()
        logger.info(f"OCR job query completed - {ocr_query_time - ocr_query_start:.4f}s")

        # Get file format
        format_start = time.time()
        file_format = None
        if file_obj.content_type:
            file_format = file_obj.content_type.split('/')[-1].upper()
        elif '.' in file_obj.filename:
            file_format = file_obj.filename.split('.')[-1].upper()
        format_time = time.time()
        logger.debug(f"File format processing - {format_time - format_start:.4f}s")

        # Generate presigned URL
        presign_start = time.time()
        file_url = None
        try:
            file_url = presigned_get(
                bucket=file_obj.bucket,
                object_name=file_obj.object_name,
                expires_minutes=60,
                content_type=file_obj.content_type,
                filename=file_obj.filename,
            )
            presign_success_time = time.time()
            logger.info(f"Presigned URL generated successfully - {presign_success_time - presign_start:.4f}s")
        except Exception as e:
            presign_error_time = time.time()
            logger.error(f"Presigned URL generation failed: {str(e)} - {presign_error_time - presign_start:.4f}s")
            file_url = None

        # Format timestamp untuk display
        timestamp_start = time.time()
        formatted_timestamp = None
        if ocr_job and ocr_job.timestamp_info:
            formatted_timestamp = format_timestamp_for_display(ocr_job.timestamp_info)
        timestamp_time = time.time()
        logger.debug(f"Timestamp formatting - {timestamp_time - timestamp_start:.4f}s")
        
        # Create response object
        response_build_start = time.time()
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
        response_build_time = time.time()
        logger.debug(f"Response object created - {response_build_time - response_build_start:.4f}s")

        # JSON encoding
        json_start = time.time()
        response_content = jsonable_encoder({
            "success": True,
            "data": file_detail.dict(),
            "message": "File detail retrieved successfully"
        })
        json_time = time.time()
        logger.debug(f"JSON encoding - {json_time - json_start:.4f}s")

        total_time = time.time() - request_start
        logger.info(f"GET /files/{file_id} - Request completed successfully - Total: {total_time:.4f}s")
        
        return JSONResponse(
            status_code=200,
            content=response_content
        )
        
    except Exception as e:
        error_time = time.time() - request_start
        logger.error(f"GET /files/{file_id} - Error: {str(e)} - Time: {error_time:.4f}s")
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
        db_close_start = time.time()
        db.close()
        db_close_time = time.time()
        logger.debug(f"Database connection closed - {db_close_time - db_close_start:.4f}s")

@router.get("/files")
def list_files(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    quality_grade_filter: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None, description="Date filter (YYYY-MM-DD)"),
):
    request_start = time.time()
    logger.info(f"GET /files - Request started with params: page={page}, page_size={page_size}, search={search}, quality_grade_filter={quality_grade_filter}, status_filter={status_filter}, date={date}")
    
    db = SessionLocal()
    db_connect_time = time.time()
    logger.info(f"Database connection established - {db_connect_time - request_start:.4f}s")
    
    try:
        # Build base query
        query_build_start = time.time()
        query = db.query(models.File, models.OcrJob).outerjoin(
            models.OcrJob, models.File.id == models.OcrJob.file_id
        )
        query_build_time = time.time()
        logger.info(f"Base query built - {query_build_time - query_build_start:.4f}s")
        
        # Apply search filter
        if search:
            search_start = time.time()
            query = query.filter(
                or_(
                    models.File.filename.ilike(f"%{search}%"),
                    models.OcrJob.license_plate.ilike(f"%{search}%"),
                    models.OcrJob.block_name.ilike(f"%{search}%")
                )
            )
            search_time = time.time()
            logger.info(f"Search filter applied: '{search}' - {search_time - search_start:.4f}s")
        
        # Apply quality grade filter
        if quality_grade_filter:
            grade_start = time.time()
            query = query.filter(models.OcrJob.quality_grade_letter == quality_grade_filter)
            grade_time = time.time()
            logger.info(f"Quality grade filter applied: '{quality_grade_filter}' - {grade_time - grade_start:.4f}s")
            
        # Apply status filter
        if status_filter:
            status_start = time.time()
            query = query.filter(models.OcrJob.status == status_filter)
            status_time = time.time()
            logger.info(f"Status filter applied: '{status_filter}' - {status_time - status_start:.4f}s")

        # Apply date filter
        if date:
            date_filter_start = time.time()
            date_conditions = []
            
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
                query = query.filter(or_(*date_conditions))
                date_filter_time = time.time()
                logger.info(f"Date filter applied: '{date}' - {date_filter_time - date_filter_start:.4f}s")
            except ValueError as e:
                logger.warning(f"Invalid date format: '{date}' - {str(e)}")

        # Apply ordering
        order_start = time.time()
        query = query.order_by(models.OcrJob.started_at.desc())
        order_time = time.time()
        logger.debug(f"Ordering applied - {order_time - order_start:.4f}s")
        
        # Get total count
        count_start = time.time()
        total_count = query.count()
        count_time = time.time()
        logger.info(f"Total count query: {total_count} records - {count_time - count_start:.4f}s")
        
        # Apply pagination
        pagination_start = time.time()
        offset = (page - 1) * page_size
        files_jobs = query.offset(offset).limit(page_size).all()
        pagination_time = time.time()
        logger.info(f"Pagination query: {len(files_jobs)} records fetched - {pagination_time - pagination_start:.4f}s")
        
        # Format response
        format_start = time.time()
        files_data = []
        logger.debug(f"Formatting {len(files_jobs)} records")
        for i, (file_obj, job_obj) in enumerate(files_jobs):
            logger.debug(f"Processing item {i+1}/{len(files_jobs)}: {file_obj.filename}")
            item_start = time.time()
            
            # Format timestamp for display
            timestamp_format_start = time.time()
            formatted_timestamp = None
            if job_obj and job_obj.timestamp_info:
                logger.debug(f"Item {i+1} timestamp_info: {job_obj.timestamp_info}")
                formatted_timestamp = format_timestamp_for_display(job_obj.timestamp_info)
                logger.debug(f"Item {i+1} formatted timestamp: {formatted_timestamp}")
            timestamp_format_time = time.time()
            
            # Generate presigned URL
            presign_start = time.time()
            file_url = None
            try:
                logger.debug(f"Item {i+1} generating presigned URL")
                file_url = presigned_get(
                    bucket=file_obj.bucket,
                    object_name=file_obj.object_name,
                    expires_minutes=60,
                    content_type=file_obj.content_type,
                    filename=file_obj.filename,
                )
                presign_success_time = time.time()
                logger.debug(f"Item {i+1} presigned URL: Success - {presign_success_time - presign_start:.4f}s")
            except Exception as e:
                presign_error_time = time.time()
                logger.warning(f"Item {i+1} presigned URL: Failed - {str(e)} - {presign_error_time - presign_start:.4f}s")
                file_url = None
            
            files_data.append(FileListResponse(
                file_name=file_obj.filename,
                no_spta=job_obj.no_spta if job_obj else None,
                quality_grade=job_obj.quality_grade if job_obj else None,
                timestamp=formatted_timestamp,
                status=job_obj.status if job_obj else "no_job",
                id=file_obj.id,
                file_size=format_size(file_obj.size),
                file_url=file_url,
                job_id=job_obj.id if job_obj else None
            ))
            logger.debug(f"Item {i+1} formatted - Timestamp: {timestamp_format_time - timestamp_format_start:.4f}s, Presign: {time.time() - presign_start:.4f}s")
            
            item_time = time.time()
            if item_time - item_start > 0.1:  # Log slow items (>100ms)
                logger.warning(f"Slow item processing {i+1}: {file_obj.filename} - {item_time - item_start:.4f}s")
        
        format_time = time.time()
        logger.info(f"Response formatting completed: {len(files_data)} items - {format_time - format_start:.4f}s")
        
        # Calculate pagination info
        calc_start = time.time()
        total_pages = math.ceil(total_count / page_size)
        calc_time = time.time()
        logger.debug(f"Pagination calculation - {calc_time - calc_start:.4f}s")
        
        # JSON encoding
        json_start = time.time()
        response_content = jsonable_encoder({
            "success": True,
            "data": {
                "files": [file.dict() for file in files_data],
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
        json_time = time.time()
        logger.info(f"JSON encoding completed - {json_time - json_start:.4f}s")
        
        total_time = time.time() - request_start
        logger.info(f"GET /files - Request completed successfully - Total: {total_time:.4f}s")
        
        return JSONResponse(
            status_code=200,
            content=response_content
        )
        
    except Exception as e:
        error_time = time.time() - request_start
        logger.error(f"GET /files - Error: {str(e)} - Time: {error_time:.4f}s")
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
        db_close_start = time.time()
        db.close()
        db_close_time = time.time()
        logger.debug(f"Database connection closed - {db_close_time - db_close_start:.4f}s")