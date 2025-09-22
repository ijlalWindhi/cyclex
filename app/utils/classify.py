# app/domain/classify_helpers.py
from __future__ import annotations
from typing import Dict, List, Tuple

from app.utils.grading import _aggregate_grade, _criteria_for, GRADE_LABELS

def decide_classification(
    hits: List[dict] | None,
    *,
    require_min_score: float = 0.90,
    require_min_confidence: float = 0.50,
) -> Dict:
    classified = False
    letter = None
    confidence = 0.0
    by_grade: Dict[str, float] = {}
    top1_score = 0.0
    criteria_list: List[Dict] = []
    cmap: Dict[str, str] = {}
    meta = {"label": None, "meaning": None}

    if hits:
        top1_score = float(hits[0]["score"])
        _letter, _confidence, _by_grade = _aggregate_grade(hits)

        if _letter and top1_score >= require_min_score and _confidence >= require_min_confidence:
            classified = True
            letter = _letter
            confidence = float(_confidence)
            by_grade = _by_grade

            criteria_list = _criteria_for(letter)
            cmap = {c["label"]: c["value"] for c in criteria_list}
            meta = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})

    return {
        "classified": classified,
        "letter": letter,
        "confidence": confidence,
        "by_grade": by_grade,
        "top1_score": top1_score if hits else None,
        "criteria_list": criteria_list,
        "cmap": cmap,
        "meta": meta,
        "reason": None if classified else (
            "Image not identified as sugarcane (low similarity/confidence or no neighbors)."
            if hits else "No neighbors found in vector store."
        ),
    }
