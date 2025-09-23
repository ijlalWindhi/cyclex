from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import List, Optional
from uuid import uuid4
from fastapi import APIRouter, File, Query, UploadFile
from sqlalchemy import or_

from app.core.config import get_settings
from app.db import models
from app.db.session import SessionLocal
from app.schemas.schemas import ReportDetailResponse, ReportListItem
from app.services.llm import choose_grade, explain_grade, judge_is_sugarcane
from app.services.storage import presigned_get, upload_bytes
from app.services.vectorstore import _embed_image_from_bytes, search_image_from_bytes
from app.utils.classify import decide_classification
from app.utils.format import format_size
from app.utils.grading import GRADE_LABELS, SOP_TABLE, criteria_for
from app.utils.http import error_response, ok_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter(prefix="/report", tags=["report"])


# -------------------------
# Helpers (small, non-breaking)
# -------------------------

def _safe_presigned(
    *,
    bucket: str,
    object_name: str,
    content_type: Optional[str],
    filename: Optional[str],
    minutes: int = 60,
) -> Optional[str]:
    """Best-effort presigned URL (returns None on failure)."""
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


def _norm(s: str) -> str:
    """Normalize filter token (lower, remove spaces, unify symbols)."""
    return (
        (s or "")
        .lower()
        .replace(" ", "")
        .replace("–", "-")
        .replace("%", "")
        .replace("≥", ">=")
        .replace("≤", "<=")
    )


# -------------------------
# Routes
# -------------------------

@router.get("/")
def list_reports(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    search: Optional[str] = Query(default=None),
    date: Optional[str] = Query(default=None, description="Date filter (YYYY-MM-DD)"),
    grades: Optional[List[str]] = Query(default=None, description="['A','B','C']"),
    pol_filters: Optional[List[str]] = Query(default=None, description="['<10%','10-12%','≥12%']"),
    brix_filters: Optional[List[str]] = Query(default=None, description="['<16%','16-18%','≥18%']"),
    sugar_yield_filters: Optional[List[str]] = Query(default=None, description="['<7%','7-9%','≥9%']"),
    maturity_filters: Optional[List[str]] = Query(default=None, description="['Sedikit Muda','Sedikit Tua','Optimal','Terlalu Muda','Terlalu Tua']"),
):
    """
    Purpose: Paginated reports with text filters on grade/metrics and created_at date.
    Notes:
      - All metric filters are string-based matches (keeps behavior consistent).
      - Date filter matches created_at in [00:00, 24:00) of given day.
    """
    db = SessionLocal()
    try:
        q = db.query(models.Report)

        # Search by filename
        if search:
            q = q.filter(models.Report.filename.ilike(f"%{search}%"))

        # Grade filter
        if grades:
            grade_set = {g.strip().upper() for g in grades if g}
            if grade_set:
                q = q.filter(models.Report.grade.in_(sorted(grade_set)))

        # Date filter
        if date:
            try:
                d = datetime.strptime(date, "%Y-%m-%d")
                start = d.replace(hour=0, minute=0, second=0, microsecond=0)
                end = start + timedelta(days=1)
                q = q.filter(models.Report.created_at >= start, models.Report.created_at < end)
            except ValueError:
                pass  # ignore bad date (original tolerant behavior)

        # Pol % (Sukrosa)
        if pol_filters:
            pol_conds = []
            for f in pol_filters:
                k = _norm(f)
                if k in {"<10", "lt10", "kurangdari10"}:
                    pol_conds.append(models.Report.pol.ilike("%< 10%"))
                elif k in {"10-12", "10sampai12", "10hingga12"}:
                    pol_conds.append(
                        or_(models.Report.pol.ilike("%10 – 12%"), models.Report.pol.ilike("%10-12%"))
                    )
                elif k in {">=12", "12keatas", "lebihbesarsamadengan12"}:
                    pol_conds.append(
                        or_(models.Report.pol.ilike("%≥ 12%"), models.Report.pol.ilike("%>= 12%"))
                    )
            if pol_conds:
                q = q.filter(or_(*pol_conds))

        # Brix %
        if brix_filters:
            brix_conds = []
            for f in brix_filters:
                k = _norm(f)
                if k in {"<16", "lt16", "kurangdari16"}:
                    brix_conds.append(models.Report.brix.ilike("%< 16%"))
                elif k in {"16-18", "16sampai18", "16hingga18"}:
                    brix_conds.append(
                        or_(models.Report.brix.ilike("%16 – 18%"), models.Report.brix.ilike("%16-18%"))
                    )
                elif k in {">=18", "18keatas", "lebihbesarsamadengan18"}:
                    brix_conds.append(
                        or_(models.Report.brix.ilike("%≥ 18%"), models.Report.brix.ilike("%>= 18%"))
                    )
            if brix_conds:
                q = q.filter(or_(*brix_conds))

        # Sugar Yield %
        if sugar_yield_filters:
            sy_conds = []
            for f in sugar_yield_filters:
                k = _norm(f)
                if k in {"<7", "lt7", "kurangdari7"}:
                    sy_conds.append(models.Report.sugar_yield.ilike("%< 7%"))
                elif k in {"7-9", "7sampai9", "7hingga9"}:
                    sy_conds.append(
                        or_(
                            models.Report.sugar_yield.ilike("%7 – 9%"),
                            models.Report.sugar_yield.ilike("%7-9%"),
                        )
                    )
                elif k in {">=9", "9keatas", "lebihbesarsamadengan9"}:
                    sy_conds.append(
                        or_(
                            models.Report.sugar_yield.ilike("%≥ 9%"),
                            models.Report.sugar_yield.ilike("%>= 9%"),
                        )
                    )
            if sy_conds:
                q = q.filter(or_(*sy_conds))

        # Maturity
        if maturity_filters:
            mat_conds = []
            for f in maturity_filters:
                k = _norm(f.lower())
                if k in {"optimal", "panenoptimal"}:
                    mat_conds.append(models.Report.maturity.ilike("%Panen optimal%"))
                elif k in {"sedikitmuda"}:
                    mat_conds.append(models.Report.maturity.ilike("%Sedikit muda%"))
                elif k in {"sedikittua"}:
                    mat_conds.append(models.Report.maturity.ilike("%Sedikit%tua%"))
                elif k in {"terlalumuda"}:
                    mat_conds.append(models.Report.maturity.ilike("%Terlalu muda%"))
                elif k in {"terlalutua"}:
                    mat_conds.append(models.Report.maturity.ilike("%Terlalu%tua%"))
            if mat_conds:
                q = q.filter(or_(*mat_conds))

        total_count = q.count()
        offset = (page - 1) * page_size
        rows = (
            q.order_by(models.Report.created_at.desc())
            .offset(offset)
            .limit(page_size)
            .all()
        )

        items: List[ReportListItem] = []
        for r in rows:
            file_url = _safe_presigned(
                bucket=r.bucket,
                object_name=r.object_name,
                content_type=r.content_type,
                filename=r.filename,
                minutes=60,
            )
            items.append(
                ReportListItem(
                    id=r.id,
                    filename=r.filename,
                    grade=r.grade,
                    pol=r.pol,
                    brix=r.brix,
                    sugar_yield=r.sugar_yield,
                    maturity=r.maturity,
                    file_url=file_url,
                    classified=bool(r.classified),
                )
            )

        total_pages = math.ceil(total_count / page_size)
        return ok_response(
            data=[
                it.model_dump() for it in items
            ],
            message="Reports retrieved successfully",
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
        db.rollback()
        logger.error("Failed to retrieve reports: %s", e)
        return error_response(
            "REPORTS_GET_ERROR",
            "Failed to retrieve reports",
            status_code=500,
            description=f"Failed to retrieve reports: {str(e)}",
        )
    finally:
        db.close()


@router.get("/{report_id}")
def get_report_detail(report_id: str):
    """
    Purpose: Return a single report with detailed fields and presigned URL.
    """
    db = SessionLocal()
    try:
        r: models.Report | None = (
            db.query(models.Report).filter(models.Report.id == report_id).first()
        )
        if not r:
            return error_response("REPORT_NOT_FOUND", "Report not found", status_code=404)

        # File format
        file_format: Optional[str] = None
        if r.content_type:
            file_format = r.content_type.split("/")[-1].upper()
        elif "." in (r.filename or ""):
            file_format = r.filename.rsplit(".", 1)[-1].upper()

        file_url = _safe_presigned(
            bucket=r.bucket,
            object_name=r.object_name,
            content_type=r.content_type,
            filename=r.filename,
            minutes=60,
        )

        meta = GRADE_LABELS.get(r.grade or "", {"label": f"Grade {r.grade}", "meaning": ""})

        payload = ReportDetailResponse(
            id=r.id,
            file_name=r.filename,
            file_size=format_size(r.size or 0) if r.size is not None else None,
            file_format=file_format,
            file_url=file_url,
            grade_letter=r.grade,
            grade_label=meta.get("label"),
            grade_meaning=meta.get("meaning"),
            pol=r.pol,
            brix=r.brix,
            sugar_yield=r.sugar_yield,
            fiber=r.fiber,
            freshness=r.freshness,
            cleanliness=r.cleanliness,
            maturity=r.maturity,
            sugarcane_stalk=r.sugarcane_stalk,
            classified=bool(r.classified),
            llm_explanation=r.llm_explanation,
        )

        return ok_response(
            data=payload.model_dump(),
            message="Report detail retrieved successfully",
        )

    except Exception as e:
        db.rollback()
        logger.error("Failed to retrieve report detail: %s", e)
        return error_response(
            "REPORT_DETAIL_ERROR",
            "Failed to retrieve report detail",
            status_code=500,
            description=f"Failed to retrieve report detail: {str(e)}",
        )
    finally:
        db.close()


@router.post("/classify-sugarcane")
async def classify_sugarcane(file: UploadFile = File(...)):
    """
    Purpose: Classify a single uploaded image as sugarcane and (if applicable) grade it.
    Flow:
      1) Validate image → embed → nearest neighbors
      2) If not classified by vectors, ask LLM binary gate (sugarcane or not)
      3) If sugarcane but no grade, ask LLM to pick A/B/C
      4) Save to MinIO + insert Report row
    """
    top_k = 5
    require_min_score = 0.90
    require_min_confidence = 0.50

    if not file.content_type or not file.content_type.startswith(("image/",)):
        return error_response("invalid_file", "Please upload image (image/*).", status_code=400)

    b = await file.read()

    # Vector step
    vec = _embed_image_from_bytes(b)
    if getattr(vec, "shape", None) != (512,):
        return error_response(
            "embedder_error",
            f"Embedder returned dimensions {getattr(vec, 'shape', None)}, please ensure CLIP 512-dim.",
            status_code=500,
        )
    hits = search_image_from_bytes(b, top_k=top_k)

    # Vector decision
    info = decide_classification(
        hits,
        require_min_score=require_min_score,
        require_min_confidence=require_min_confidence,
    )
    classified = bool(info["classified"])
    letter = info["letter"]
    confidence = float(info["confidence"] or 0.0)
    by_grade = info["by_grade"] or {}
    top1_score = float(info["top1_score"] or 0.0)
    criteria_list = info["criteria_list"] or []
    cmap = info["cmap"] or {}
    meta = info["meta"] or {"label": None, "meaning": None}
    explanation: Optional[str] = None

    # LLM gate (binary)
    if not classified:
        try:
            verdict = await judge_is_sugarcane(b, file.content_type or "image/jpeg")
            if verdict is not None:
                is_cane, llm_reason = verdict
                if is_cane:
                    classified = True  # sugarcane, but no grade yet
                    logger.info("LLM gate: classified as sugarcane (no grade). reason=%s", llm_reason)
        except Exception as e:
            logger.warning("LLM gate failed, skip: %s", e)

    # LLM grade selection
    if classified and not letter:
        try:
            choose = await choose_grade(b, file.content_type or "image/jpeg")
        except Exception:
            choose = None

        if choose:
            letter, llm_reason = choose
            criteria_list = criteria_for(letter)  # SOP-consistent
            cmap = {c["label"]: c["value"] for c in criteria_list}
            meta = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})
            if not explanation:
                explanation = llm_reason

    # Neighbor-based explanation if graded
    if classified and letter:
        try:
            explanation = await explain_grade(letter, hits)
        except Exception:
            explanation = None

    # Upload original file to MinIO
    object_name = f"reports/{uuid4()}_{file.filename}"
    try:
        upload_bytes(settings.minio_bucket, object_name, b, file.content_type)
    except Exception as e:
        logger.error("Failed to upload file to MinIO: %s", e)
        return error_response("UPLOAD_FAILED", f"Failed to upload file: {e}", status_code=500)

    # Save report
    db = SessionLocal()
    try:
        report = models.Report(
            bucket=settings.minio_bucket,
            object_name=object_name,
            filename=file.filename,
            content_type=file.content_type,
            size=len(b),
            # NULL if not classified/graded
            grade=letter if (classified and letter) else None,
            pol=cmap.get("Pol % (Sukrosa)") if (classified and letter) else None,
            brix=cmap.get("Brix %") if (classified and letter) else None,
            sugar_yield=cmap.get("Rendemen Gula") if (classified and letter) else None,
            fiber=cmap.get("Serat") if (classified and letter) else None,
            freshness=cmap.get("Kesegaran") if (classified and letter) else None,
            cleanliness=cmap.get("Kebersihan") if (classified and letter) else None,
            maturity=cmap.get("Kematangan") if (classified and letter) else None,
            sugarcane_stalk=cmap.get("Batang") if (classified and letter) else None,
            classified=bool(classified),
            llm_explanation=explanation if (classified and letter and explanation) else None,
        )
        db.add(report)
        db.commit()
        db.refresh(report)

        file_url = _safe_presigned(
            bucket=report.bucket,
            object_name=report.object_name,
            content_type=report.content_type,
            filename=report.filename,
            minutes=60,
        )
    except Exception as e:
        db.rollback()
        logger.error("Failed to save report to database: %s", e)
        return error_response("SAVE_FAILED", f"Failed to save report: {e}", status_code=500)
    finally:
        db.close()

    data = {
        "classified": bool(classified),
        "grade": {
            "letter": letter,
            "label": meta["label"] if (classified and letter) else None,
            "meaning": meta["meaning"] if (classified and letter) else None,
            "confidence": round(float(confidence), 4) if (classified and letter) else None,
            "top1_score": round(float(top1_score), 4) if hits else None,
            "is_confident": bool(classified and letter),
        },
        "criteria": criteria_list if (classified and letter) else [],
        "sop_table": (
            {
                "columns": ["Kriteria", "Grade A (Bagus)", "Grade B (Sedang)", "Grade C (Rendah)"],
                "rows": [{"Kriteria": r["label"], "A": r["A"], "B": r["B"], "C": r["C"]} for r in SOP_TABLE],
            }
            if (classified and letter)
            else None
        ),
        "neighbors": [
            {
                "score": round(h["score"], 4),
                "file_id": (h["payload"] or {}).get("file_id"),
                "grade": (h["payload"] or {}).get("grade"),
                "block_name": (h["payload"] or {}).get("block_name"),
                "license_plate": (h["payload"] or {}).get("license_plate"),
                "object_name": (h["payload"] or {}).get("object_name"),
                "bucket": (h["payload"] or {}).get("bucket"),
            }
            for h in (hits or [])
        ] if hits else [],
        "scores_by_grade": ({k: round(v, 4) for k, v in by_grade.items()} if (classified and letter) else {}),
        "llm_explanation": explanation if (classified and letter) else None,
        "report": {
            "id": str(report.id),
            "filename": report.filename,
            "grade": report.grade,
            "file_url": file_url,
        },
        "reason": None
        if classified
        else (
            "Image not identified as sugarcane (low similarity/confidence or no neighbors)."
            if hits
            else "No neighbors found in vector store."
        ),
    }
    message = (
        "Image classified & saved successfully."
        if (classified and letter)
        else ("Image saved; identified as sugarcane (no grade yet)." if classified else "Image saved; not classified as sugarcane.")
    )
    return ok_response(data=data, message=message)


@router.post("/ingest-cctv/scan")
def trigger_scan():
    """
    Purpose: Trigger Celery task to scan CCTV bucket/prefix and enqueue classification jobs.
    """
    try:
        # fire-and-forget
        celery_app.send_task("app.tasks.cctv_tasks.scan_cctv_and_enqueue")
        return ok_response(data={}, message="Scan enqueued")
    except Exception as e:
        logger.error("Failed to enqueue scan task: %s", e)
        return error_response(
            "SCAN_ENQUEUE_ERROR",
            "Failed to enqueue scan task",
            status_code=500,
            description=f"Failed to enqueue scan task: {str(e)}",
        )
