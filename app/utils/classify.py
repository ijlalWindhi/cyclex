from __future__ import annotations

from typing import Dict, List, Any, Optional

from app.utils.grading import aggregate_grade, criteria_for, GRADE_LABELS
from app.utils.logger import get_logger

logger = get_logger(__name__)


def decide_classification(
    hits: Optional[List[dict]],
    *,
    require_min_score: float = 0.90,
    require_min_confidence: float = 0.50,
) -> Dict[str, Any]:
    """
    Purpose:
      Decide final grade classification from nearest-neighbor hits.

    Inputs:
      hits: list of { "score": float, "payload": {"grade": "A|B|C", ...}, ... }
      require_min_score: minimum top-1 similarity to accept classification
      require_min_confidence: minimum aggregate confidence ratio to accept

    Output schema:
      {
        "classified": bool,
        "letter": "A|B|C"|None,
        "confidence": float,
        "by_grade": { "A": float, "B": float, "C": float },
        "top1_score": float|None,
        "criteria_list": [ {"label": str, "value": str}, ... ],
        "cmap": {label: value},
        "meta": {"label": str|None, "meaning": str|None},
        "reason": str|None
      }
    """
    classified = False
    letter: Optional[str] = None
    confidence = 0.0
    by_grade: Dict[str, float] = {}
    top1_score: Optional[float] = None
    criteria_list: List[Dict[str, str]] = []
    cmap: Dict[str, str] = {}
    meta: Dict[str, Optional[str]] = {"label": None, "meaning": None}

    if hits:
        # Safe extraction of top-1 score
        top1_score = float(hits[0].get("score", 0.0)) if isinstance(hits[0], dict) else 0.0

        _letter, _confidence, _by_grade = aggregate_grade(hits)

        if _letter and top1_score >= require_min_score and _confidence >= require_min_confidence:
            classified = True
            letter = _letter
            confidence = float(_confidence)
            by_grade = _by_grade

            criteria_list = criteria_for(letter)
            cmap = {c["label"]: c["value"] for c in criteria_list}
            meta = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})

    result = {
        "classified": classified,
        "letter": letter,
        "confidence": confidence,
        "by_grade": by_grade,
        "top1_score": top1_score if hits else None,
        "criteria_list": criteria_list,
        "cmap": cmap,
        "meta": meta,
        "reason": None
        if classified
        else (
            "Image not identified as sugarcane (low similarity/confidence or no neighbors)."
            if hits
            else "No neighbors found in vector store."
        ),
    }

    # Minimal, helpful log for debugging decisions (kept concise)
    logger.debug(
        "decide_classification: classified=%s letter=%s top1=%.3f conf=%.3f",
        result["classified"],
        result["letter"],
        result["top1_score"] or 0.0,
        result["confidence"],
    )

    return result
