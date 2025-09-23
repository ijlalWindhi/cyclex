from __future__ import annotations

from typing import List, Dict, Tuple

from app.utils.logger import get_logger
logger = get_logger(__name__)

# SOP criteria table (display/reference only; business rules live elsewhere)
SOP_TABLE: List[Dict[str, str]] = [
    {"label": "Pol % (Sukrosa)", "A": "≥ 12%",            "B": "10 – 12%",                       "C": "< 10%"},
    {"label": "Brix %",           "A": "≥ 18%",           "B": "16 – 18%",                       "C": "< 16%"},
    {"label": "Rendemen Gula",    "A": "≥ 9%",            "B": "7 – 9%",                         "C": "< 7%"},
    {"label": "Serat",            "A": "12 – 14% (ideal)","B": "14 – 16%",                       "C": "> 16%"},
    {"label": "Kesegaran",        "A": "Digiling ≤ 24 jam setelah panen",
                                   "B": "24 – 48 jam setelah panen",                              "C": "> 48 jam (layu/fermentasi)"},
    {"label": "Kebersihan",       "A": "Bersih, tanpa daun & tanah",
                                   "B": "Ada sedikit daun & tanah",                               "C": "Banyak kotoran (tanah, akar, daun)"},
    {"label": "Kematangan",       "A": "Panen optimal (10–12 bulan)",
                                   "B": "Sedikit muda/tua",                                       "C": "Terlalu muda / terlalu tua"},
    {"label": "Batang",           "A": "Besar, padat, berisi","B": "Sedang",                      "C": "Kecil, kurus"},
]

GRADE_LABELS: Dict[str, Dict[str, str]] = {
    "A": {"label": "Grade A", "meaning": "Bagus"},
    "B": {"label": "Grade B", "meaning": "Sedang"},
    "C": {"label": "Grade C", "meaning": "Rendah"},
}


def criteria_for(letter: str) -> List[Dict[str, str]]:
    """
    Purpose: Return human-readable SOP criteria rows for a given grade letter.
    Falls back to 'C' when the input is invalid.
    """
    ltr = (letter or "").upper()
    if ltr not in ("A", "B", "C"):
        ltr = "C"
    return [{"label": row["label"], "value": row[ltr]} for row in SOP_TABLE]


def get_grade_info(letter: str) -> Dict[str, str]:
    """
    Purpose: Return display info for a grade (label, meaning). Defaults to 'C'.
    """
    ltr = (letter or "").upper()
    return GRADE_LABELS.get(ltr, GRADE_LABELS["C"])


def aggregate_grade(hits: List[dict]) -> Tuple[str, float, Dict[str, float]]:
    """
    Purpose: Aggregate neighbor hits into a single grade guess.
    Input:
      hits: list of dicts with fields:
        - score: float similarity score
        - payload: dict containing 'grade' key with 'A'/'B'/'C'
    Returns:
      (best_letter, confidence, by_grade_scores)
      - best_letter: '', if no valid grade found
      - confidence: best_score / total_score (0 if total=0)
      - by_grade_scores: accumulated scores per letter
    """
    by_grade: Dict[str, float] = {}
    total = 0.0

    for h in hits:
        payload = (h.get("payload") or {}) if isinstance(h, dict) else {}
        g = payload.get("grade")
        s = float(h.get("score") or 0.0) if isinstance(h, dict) else 0.0
        if not g:
            continue
        # Only aggregate known grades
        if g in ("A", "B", "C"):
            by_grade[g] = by_grade.get(g, 0.0) + s
            total += s

    if not by_grade:
        return "", 0.0, {}

    letter = max(by_grade.items(), key=lambda x: x[1])[0]
    confidence = (by_grade[letter] / total) if total > 0 else 0.0
    return letter, float(confidence), by_grade
