from __future__ import annotations

import math
from typing import Optional, Dict, List, Tuple
from uuid import uuid4
from datetime import datetime, timedelta

from fastapi import APIRouter, Query, UploadFile, File
from sqlalchemy import or_

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import presigned_get, upload_bytes
from app.services.vectorstore import search_image_from_bytes, _embed_image_from_bytes
from app.services.llm import explain_grade
from app.utils.logger import get_logger
from app.utils.http import ok_response, error_response
from app.tasks.cctv_tasks import scan_cctv_and_enqueue
from app.utils.format import (
    format_size,
)
from app.schemas.schemas import ReportListItem, ReportDetailResponse

logger = get_logger(__name__)
settings = get_settings()
router = APIRouter(prefix="/report", tags=["report"])

SOP_TABLE = [
    {"label": "Pol % (Sukrosa)", "A": "≥ 12%",            "B": "10 – 12%",                       "C": "< 10%"},
    {"label": "Brix %",           "A": "≥ 18%",            "B": "16 – 18%",                       "C": "< 16%"},
    {"label": "Rendemen Gula",    "A": "≥ 9%",             "B": "7 – 9%",                         "C": "< 7%"},
    {"label": "Serat",            "A": "12 – 14% (ideal)", "B": "14 – 16%",                       "C": "> 16%"},
    {"label": "Kesegaran",        "A": "Digiling ≤ 24 jam setelah panen",
                                   "B": "24 – 48 jam setelah panen",                               "C": "> 48 jam (layu/fermentasi)"},
    {"label": "Kebersihan",       "A": "Bersih, tanpa daun & tanah",
                                   "B": "Ada sedikit daun & tanah",                                "C": "Banyak kotoran (tanah, akar, daun)"},
    {"label": "Kematangan",       "A": "Panen optimal (10–12 bulan)",
                                   "B": "Sedikit muda/tua",                                        "C": "Terlalu muda / terlalu tua"},
    {"label": "Batang",           "A": "Besar, padat, berisi", "B": "Sedang",                      "C": "Kecil, kurus"},
]

GRADE_LABELS = {
    "A": {"label": "Grade A", "meaning": "Bagus"},
    "B": {"label": "Grade B", "meaning": "Sedang"},
    "C": {"label": "Grade C", "meaning": "Rendah"},
}

def _criteria_for(letter: str):
    letter = letter if letter in ("A", "B", "C") else "C"
    return [{"label": r["label"], "value": r[letter]} for r in SOP_TABLE]

def _aggregate_grade(hits: List[dict]) -> Tuple[str, float, Dict[str, float]]:
    by_grade: Dict[str, float] = {}
    total = 0.0
    for h in hits:
        g = (h.get("payload", {}) or {}).get("grade")
        s = float(h.get("score") or 0.0)
        if not g:
            continue
        by_grade[g] = by_grade.get(g, 0.0) + s
        total += s
    if not by_grade:
        return "", 0.0, {}
    letter = max(by_grade.items(), key=lambda x: x[1])[0]
    confidence = (by_grade[letter] / total) if total > 0 else 0.0
    return letter, float(confidence), by_grade

@router.get("/list")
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
    db = SessionLocal()
    try:
        query = db.query(models.Report)

        # Search filename
        if search:
            query = query.filter(models.Report.filename.ilike(f"%{search}%"))

        # ----- Grade filter -----
        grade_set = set()
        if grades:
            grade_set.update([g.strip().upper() for g in grades if g])
        if grade_set:
            query = query.filter(models.Report.grade.in_(sorted(grade_set)))

        # ----- Date filter -----
        if date:
            try:
                d = datetime.strptime(date, "%Y-%m-%d")
                start = d.replace(hour=0, minute=0, second=0, microsecond=0)
                end = start + timedelta(days=1)
                query = query.filter(models.Report.created_at >= start,
                                     models.Report.created_at < end)
            except ValueError:
                pass

        # Helper normalizer
        def _norm(s: str) -> str:
            return (s or "").lower().replace(" ", "").replace("–", "-").replace("%", "").replace("≥", ">=").replace("≤", "<=")

        # ----- Pol % (Sukrosa) -----
        if pol_filters:
            pol_conds = []
            for f in pol_filters:
                k = _norm(f)
                if k in {"<10", "lt10", "kurangdari10"}:
                    pol_conds.append(models.Report.pol.ilike("%< 10%"))
                elif k in {"10-12", "10sampai12", "10hingga12"}:
                    pol_conds.append(or_(
                        models.Report.pol.ilike("%10 – 12%"),
                        models.Report.pol.ilike("%10-12%")
                    ))
                elif k in {">=12", "12keatas", "lebihbesarsamadengan12"}:
                    pol_conds.append(or_(
                        models.Report.pol.ilike("%≥ 12%"),
                        models.Report.pol.ilike("%>= 12%")
                    ))
            if pol_conds:
                query = query.filter(or_(*pol_conds))

        # ----- Brix % -----
        if brix_filters:
            brix_conds = []
            for f in brix_filters:
                k = _norm(f)
                if k in {"<16", "lt16", "kurangdari16"}:
                    brix_conds.append(models.Report.brix.ilike("%< 16%"))
                elif k in {"16-18", "16sampai18", "16hingga18"}:
                    brix_conds.append(or_(
                        models.Report.brix.ilike("%16 – 18%"),
                        models.Report.brix.ilike("%16-18%")
                    ))
                elif k in {">=18", "18keatas", "lebihbesarsamadengan18"}:
                    brix_conds.append(or_(
                        models.Report.brix.ilike("%≥ 18%"),
                        models.Report.brix.ilike("%>= 18%")
                    ))
            if brix_conds:
                query = query.filter(or_(*brix_conds))

        # ----- Sugar Yield % -----
        if sugar_yield_filters:
            sy_conds = []
            for f in sugar_yield_filters:
                k = _norm(f)
                if k in {"<7", "lt7", "kurangdari7"}:
                    sy_conds.append(models.Report.sugar_yield.ilike("%< 7%"))
                elif k in {"7-9", "7sampai9", "7hingga9"}:
                    sy_conds.append(or_(
                        models.Report.sugar_yield.ilike("%7 – 9%"),
                        models.Report.sugar_yield.ilike("%7-9%")
                    ))
                elif k in {">=9", "9keatas", "lebihbesarsamadengan9"}:
                    sy_conds.append(or_(
                        models.Report.sugar_yield.ilike("%≥ 9%"),
                        models.Report.sugar_yield.ilike("%>= 9%")
                    ))
            if sy_conds:
                query = query.filter(or_(*sy_conds))

        # ----- Maturity -----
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
                query = query.filter(or_(*mat_conds))

        total_count = query.count()
        offset = (page - 1) * page_size
        rows = query.order_by(models.Report.created_at.desc()).offset(offset).limit(page_size).all()

        items: List[ReportListItem] = []
        for r in rows:
            file_url = None
            try:
                file_url = presigned_get(
                    bucket=r.bucket,
                    object_name=r.object_name,
                    expires_minutes=60,
                    content_type=r.content_type,
                    filename=r.filename,
                )
            except Exception:
                file_url = None

            items.append(ReportListItem(
                id=r.id,
                filename=r.filename,
                grade=r.grade,
                pol=r.pol,
                brix=r.brix,
                sugar_yield=r.sugar_yield,
                maturity=r.maturity,
                file_url=file_url
            ))
        total_pages = math.ceil(total_count / page_size)
        return ok_response(
            data={
                "reports": [it.model_dump(exclude_none=True) for it in items],
                "pagination": {
                    "page": page,
                    "page_size": page_size,
                    "total_count": total_count,
                    "total_pages": total_pages,
                    "has_next": page < total_pages,
                    "has_prev": page > 1
                }
            },
            message="Reports retrieved successfully"
        )

    except Exception as e:
        db.rollback()
        logger.error("Failed to retrieve reports: %s", e)
        return error_response("REPORTS_GET_ERROR", "Failed to retrieve reports", status_code=500, description=f"Failed to retrieve reports: {str(e)}")

    finally:
        db.close()

@router.get("/{report_id}")
def get_report_detail(report_id: str):
    db = SessionLocal()
    try:
        r = db.query(models.Report).filter(models.Report.id == report_id).first()
        if not r:
            return error_response("REPORT_NOT_FOUND", "Report not found", status_code=404)

        # file format
        file_format = None
        if r.content_type:
            file_format = r.content_type.split('/')[-1].upper()
        elif '.' in r.filename:
            file_format = r.filename.split('.')[-1].upper()

        file_url = None
        try:
            file_url = presigned_get(
                bucket=r.bucket,
                object_name=r.object_name,
                expires_minutes=60,
                content_type=r.content_type,
                filename=r.filename,
            )
        except Exception:
            file_url = None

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
            sugarcane_stalk=r.sugarcane_stalk
        )

        return ok_response(
            data=payload.model_dump(exclude_none=True),
            message="Report detail retrieved successfully"
        )

    except Exception as e:
        db.rollback()
        logger.error("Failed to retrieve report detail: %s", e)
        return error_response("REPORT_DETAIL_ERROR", "Failed to retrieve report detail", status_code=500, description=f"Failed to retrieve report detail: {str(e)}")

    finally:
        db.close()

@router.post("/classify-sugarcane")
async def classify_sugarcane(
    file: UploadFile = File(...),
):
    top_k = 5
    require_min_score = 0.90

    if not file.content_type or not file.content_type.startswith(("image/",)):
        return error_response("invalid_file", "Please upload image (image/*).", status_code=400)
    b = await file.read()

    # 1) Embed local (sanity check)
    vec = _embed_image_from_bytes(b)
    if vec.shape != (512,):
        return error_response("embedder_error", f"Embedder returned dimensions {vec.shape}, please ensure CLIP 512-dim.", status_code=500)

    # 2) Search image->image
    hits = search_image_from_bytes(b, top_k=top_k)
    if not hits:
        return error_response("no_neighbors", "No neighbors found in vector store.", status_code=404)

    # 3) Grade Prediction = majority vote weighted by similarity score
    letter, confidence, by_grade = _aggregate_grade(hits)
    if not letter:
        return error_response("no_grade", "Payload 'grade' not found in stored vectors.", status_code=500)

    # 4) Confidence rule
    top1_score = float(hits[0]["score"])
    is_confident = (top1_score >= require_min_score)

    # 5) Criteria
    criteria_list = _criteria_for(letter)
    cmap = {c["label"]: c["value"] for c in criteria_list}

    # 6) LLM Explanation via OpenRouter (LangChain)
    explanation = await explain_grade(letter, hits)

    # 7) Label
    meta = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})

    # 8) Save file to MinIO & record to DB
    object_name = f"reports/{uuid4()}_{file.filename}"
    try:
        upload_bytes(settings.minio_bucket, object_name, b, file.content_type)
    except Exception as e:
        logger.error("Failed to upload file to MinIO: %s", e)
        return error_response("UPLOAD_FAILED", f"Failed to upload file: {e}", status_code=500)

    db = SessionLocal()
    try:
        report = models.Report(
            bucket=settings.minio_bucket,
            object_name=object_name,
            filename=file.filename,
            content_type=file.content_type,
            size=len(b),

            grade=letter,
            pol=cmap.get("Pol % (Sukrosa)"),
            brix=cmap.get("Brix %"),
            sugar_yield=cmap.get("Rendemen Gula"),
            fiber=cmap.get("Serat"),
            freshness=cmap.get("Kesegaran"),
            cleanliness=cmap.get("Kebersihan"),
            maturity=cmap.get("Kematangan"),
            sugarcane_stalk=cmap.get("Batang"),
        )
        db.add(report)
        db.commit()
        db.refresh(report)

        file_url = None
        try:
            file_url = presigned_get(
                bucket=report.bucket,
                object_name=report.object_name,
                expires_minutes=60,
                content_type=report.content_type,
                filename=report.filename,
            )
        except Exception:
            file_url = None

    except Exception as e:
        db.rollback()
        logger.error("Failed to save report to database: %s", e)
        return error_response("SAVE_FAILED", f"Failed to save report: {e}", status_code=500)

    finally:
        db.close()

    # 9) Response
    data = {
        "grade": {
            "letter": letter,
            "label": meta["label"],
            "meaning": meta["meaning"],
            "confidence": round(confidence, 4),
            "top1_score": round(top1_score, 4),
            "is_confident": bool(is_confident),
        },
        "criteria": criteria_list,
        "sop_table": {
            "columns": ["Kriteria", "Grade A (Bagus)", "Grade B (Sedang)", "Grade C (Rendah)"],
            "rows": [{"Kriteria": r["label"], "A": r["A"], "B": r["B"], "C": r["C"]} for r in SOP_TABLE],
        },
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
            for h in hits
        ],
        "scores_by_grade": {k: round(v, 4) for k, v in by_grade.items()},
        "llm_explanation": explanation,
        "report": {
            "id": str(report.id),
            "filename": report.filename,
            "grade": report.grade,
            "file_url": file_url,
        },
    }
    return ok_response(data=data, message="Image classified & saved successfully.")

@router.post("/ingest-cctv/scan")
def trigger_scan():
    res = scan_cctv_and_enqueue.delay()
    return ok_response(data={"task_id": res.id}, message="Scan enqueued")