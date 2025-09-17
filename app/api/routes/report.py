from __future__ import annotations

import math
from typing import Optional, Dict, List, Tuple
from fastapi import APIRouter, Query, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder
from sqlalchemy import or_

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models
from app.services.storage import presigned_get
from app.services.vectorstore import search_image_from_bytes, _embed_image_from_bytes
from app.services.llm import explain_grade
from app.utils.http import ok_response, error_response
from app.utils.format import (
    parse_timestamp_info,
    format_timestamp_for_display,
    format_size,
)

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

@router.post("/classify-sugarcane")
async def classify_sugarcane(
    file: UploadFile = File(..., description="Image file to classify (image/*)"),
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
    criteria = _criteria_for(letter)

    # 6) LLM Explanation via OpenRouter (LangChain)
    explanation = await explain_grade(letter, hits)

    # 7) Label
    meta = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})

    # 8) Response
    data = {
        "grade": {
            "letter": letter,
            "label": meta["label"],
            "meaning": meta["meaning"],
            "confidence": round(confidence, 4),
            "top1_score": round(top1_score, 4),
            "is_confident": bool(is_confident),
        },
        "criteria": criteria,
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
    }
    return ok_response(data=data, message="Image classified successfully.")