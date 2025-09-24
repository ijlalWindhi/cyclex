from __future__ import annotations

import math
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Query
from sqlalchemy import or_

from app.db import models
from app.db.session import SessionLocal
from app.schemas.schemas import FileDetailResponse, FileListResponse
from app.services.storage import presigned_get
from app.utils.format import (
    format_size,
    format_time_for_display,
    format_timestamp_for_display,
)
from app.utils.http import error_response, ok_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/file-management", tags=["file management"])


# -------------------------
# Small helpers (non-breaking)
# -------------------------

def _safe_presigned_url(
    bucket: str,
    object_name: str,
    content_type: Optional[str],
    filename: Optional[str],
    minutes: int = 60,
) -> Optional[str]:
    """Generate a presigned GET URL; return None on failure (keep behavior silent)."""
    try:
        return presigned_get(
            bucket=bucket,
            object_name=object_name,
            expires_minutes=minutes,
            content_type=content_type,
            filename=filename,
        )
    except Exception as e:
        logger.debug("presigned_get failed for %s/%s: %s", bucket, object_name, e)
        return None


def _fmt_job_timestamp(info: Optional[str]) -> Optional[str]:
    """Format OCR job timestamp using overlay timestamp formatter."""
    return format_timestamp_for_display(info) if info else None


def _duration_seconds(started_at: Optional[datetime], finished_at: Optional[datetime]) -> Optional[int]:
    """Return (finished - started).seconds safely, or None."""
    if started_at and finished_at:
        try:
            return int((finished_at - started_at).total_seconds())
        except Exception:
            return None
    return None


# -------------------------
# Routes
# -------------------------

@router.get("/{file_id}")
def get_file_detail(file_id: str):
    """
    Purpose: Return file detail + last OCR job info and a temporary file URL.
    """
    db = SessionLocal()
    try:
        file_obj: models.File | None = (
            db.query(models.File).filter(models.File.id == file_id).first()
        )
        if not file_obj:
            return error_response("FILE_NOT_FOUND", "File not found", status_code=404)

        ocr_job: models.OcrJob | None = (
            db.query(models.OcrJob).filter(models.OcrJob.file_id == file_obj.id).first()
        )

        # Infer file format from content_type or filename
        file_format: Optional[str] = None
        if file_obj.content_type:
            file_format = file_obj.content_type.split("/")[-1].upper()
        elif "." in (file_obj.filename or ""):
            file_format = file_obj.filename.rsplit(".", 1)[-1].upper()

        # Presigned URL (best-effort)
        file_url = _safe_presigned_url(
            bucket=file_obj.bucket,
            object_name=file_obj.object_name,
            content_type=file_obj.content_type,
            filename=file_obj.filename,
            minutes=60,
        )

        formatted_timestamp = _fmt_job_timestamp(getattr(ocr_job, "timestamp_info", None))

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
            timestamp=ocr_job.timestamp_info if ocr_job else None,
            started_at=(
                format_time_for_display(ocr_job.started_at, fmt="%d-%m-%Y %H:%M:%S")
                if ocr_job and ocr_job.started_at else None
            ),
            finished_at=(
                format_time_for_display(ocr_job.finished_at, fmt="%d-%m-%Y %H:%M:%S")
                if ocr_job and ocr_job.finished_at else None
            ),
            duration_seconds=_duration_seconds(
                getattr(ocr_job, "started_at", None),
                getattr(ocr_job, "finished_at", None),
            ),
            error=getattr(ocr_job, "error", None) if ocr_job else None,
        )

        return ok_response(
            data=file_detail,
            message="File detail retrieved successfully",
        )

    except Exception as e:
        db.rollback()
        logger.error("Failed to retrieve file detail: %s", e)
        return error_response(
            "FILE_DETAIL_ERROR",
            "Failed to retrieve file detail",
            status_code=500,
            description=f"Failed to initiate job retry: {str(e)}",
        )
    finally:
        db.close()


@router.get("")
def list_files(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    quality_grade_filter: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None, description="Date filter (YYYY-MM-DD)"),
):
    """
    Purpose: Paginated file list with optional search/filters and best-effort presigned URLs.
    Notes:
      - Search checks filename, license_plate, and block_name (ILIKE).
      - Date filter tries multiple human formats in timestamp_info text (best effort).
    """
    db = SessionLocal()
    try:
        q = (
            db.query(models.File, models.OcrJob)
            .outerjoin(models.OcrJob, models.File.id == models.OcrJob.file_id)
        )

        if search:
            like = f"%{search}%"
            q = q.filter(
                or_(
                    models.File.filename.ilike(like),
                    models.OcrJob.license_plate.ilike(like),
                    models.OcrJob.block_name.ilike(like),
                )
            )

        if quality_grade_filter:
            q = q.filter(models.OcrJob.quality_grade_letter == quality_grade_filter)

        if status_filter:
            q = q.filter(models.OcrJob.status == status_filter)

        # Date filter (best-effort string contains against timestamp_info)
        if date:
            try:
                from_date = datetime.strptime(date, "%Y-%m-%d")
                q = q.filter(
                    or_(
                        models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%b %d %Y')}%"),
                        models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%B %d %Y')}%"),
                        models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%m/%d/%Y')}%"),
                        models.OcrJob.timestamp_info.ilike(f"%{from_date.strftime('%d/%m/%Y')}%"),
                    )
                )
            except ValueError:
                # ignore bad date input, matching original tolerant behavior
                pass

        q = q.order_by(models.OcrJob.started_at.desc())

        total_count = q.count()
        offset = (page - 1) * page_size
        files_jobs = q.offset(offset).limit(page_size).all()

        # Serialize rows
        files_data: list[FileListResponse] = []
        for file_obj, job_obj in files_jobs:
            formatted_timestamp = _fmt_job_timestamp(
                getattr(job_obj, "timestamp_info", None)
            )
            file_url = _safe_presigned_url(
                bucket=file_obj.bucket,
                object_name=file_obj.object_name,
                content_type=file_obj.content_type,
                filename=file_obj.filename,
                minutes=60,
            )
            files_data.append(
                FileListResponse(
                    file_name=file_obj.filename,
                    no_spta=job_obj.no_spta if job_obj else None,
                    quality_grade=job_obj.quality_grade if job_obj else None,
                    timestamp=formatted_timestamp,
                    status=job_obj.status if job_obj else "no_job",
                    id=file_obj.id if file_obj else None,
                    file_size=format_size(file_obj.size),
                    file_url=file_url,
                    job_id=job_obj.id if job_obj else None,
                    started_at=(
                        format_time_for_display(job_obj.started_at, fmt="%d-%m-%Y %H:%M:%S")
                        if job_obj and job_obj.started_at else None
                    ),
                    finished_at=(
                        format_time_for_display(job_obj.finished_at, fmt="%d-%m-%Y %H:%M:%S")
                        if job_obj and job_obj.finished_at else None
                    ),
                    duration_seconds=_duration_seconds(
                        getattr(job_obj, "started_at", None),
                        getattr(job_obj, "finished_at", None),
                    ),
                    error=job_obj.error if job_obj else None,
                )
            )

        total_pages = math.ceil(total_count / page_size) if page_size else 1

        return ok_response(
            data=[
                f.model_dump() for f in files_data
            ],
            message="Files retrieved successfully",
            pagination={
                "page": page,
                "page_size": page_size,
                "total_count": total_count,
                "total_pages": total_pages,
                "has_next": page < total_pages,
                "has_prev": page > 1,
            },
        )

    except Exception as e:
        logger.error("Failed to retrieve files: %s", e)
        return error_response(
            "FILES_GET_ERROR",
            "Failed to retrieve files",
            status_code=500,
            description=f"Failed to retrieve files: {str(e)}",
        )
    finally:
        db.close()
