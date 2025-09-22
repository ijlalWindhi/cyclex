from typing import List, Dict, Tuple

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
