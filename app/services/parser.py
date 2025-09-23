from __future__ import annotations

import re
from typing import Dict, Any, List
import dateparser

from app.utils.logger import get_logger

logger = get_logger(__name__)

# -------------------------
# Labels & patterns (precompiled)
# -------------------------

# Tolerant label regexes (preserve original tolerance)
LABELS = {
    "No Polisi": re.compile(r"(?i)no\s*pol(i|1)si"),
    "Nilai Mutu": re.compile(r"(?i)nilai\s*mutu"),
    "No SPTA": re.compile(r"(?i)no\s*spta"),
    "Nama Blok": re.compile(r"(?i)nama\s*blok"),
    "Kode Blok": re.compile(r"(?i)kode\s*blok"),
}

PLATE_PAT = re.compile(r"\b[A-Z]{1,2}\s?\d{3,4}\s?[A-Z]{1,3}\b")
GRADE_PAT = re.compile(r"\b([ABC])\s*/\s*(MT[0-9O]{2})\b", re.I)
DIGITS_PAT = re.compile(r"\d+")
DOW_PAT = re.compile(r"(?i)\b(mon|tue|wed|thu|fri|sat|sun)\b")


# -------------------------
# Small utilities
# -------------------------

def _rhs_after_colon(s: str) -> str:
    """Return right-hand-side after first ':', or the entire string if ':' absent."""
    return s.split(":", 1)[1] if ":" in s else s


def _cleanup_value(v: str) -> str:
    """
    Normalize common OCR artifacts:
      - Trim separators/whitespace
      - Fix 'O'→'0' when following 'MT'
      - Fix 'l/I' between digits → '1'
      - Collapse multiple spaces
    """
    v = v.strip(":- ").strip()
    v = re.sub(r"(?<=MT)[Oo]", "0", v)
    v = re.sub(r"(?<=\d)[lI](?=\d)", "1", v)
    v = re.sub(r"[ ]{2,}", " ", v)
    return v


def _format_plate_token(raw: str) -> str:
    """
    Format a matched plate token into 'XX 1234 YYY' (suffix optional).
    Expects `raw` with no internal spaces.
    """
    prefix_m = re.match(r"^[A-Z]{1,2}", raw)
    digits_m = re.search(r"\d{3,4}", raw)
    if not prefix_m or not digits_m:
        return raw
    prefix = prefix_m.group(0)
    digits = digits_m.group(0)
    suffix = raw[len(prefix) + len(digits):]
    return f"{prefix} {digits} {suffix}".strip()


# -------------------------
# Main parsing
# -------------------------

def parse_from_lines(lines: List[str]) -> Dict[str, Any]:
    """
    Purpose: Parse 6 overlay fields from OCR lines.

    Strategy:
      - Scan per line for tolerant labels (No Polisi, Nilai Mutu, No SPTA, Nama Blok, Kode Blok)
      - Extract RHS after ':' (when present), clean with _cleanup_value
      - For complex values, run targeted regex (plate/grade/date)
      - For timestamp, keep raw text and also try to parse isoformat (best-effort)

    Returns:
      Dict with any subset of:
        license_plate, grade_letter, grade_code, grade, spta,
        block_name, block_code, timestamp_raw, timestamp_iso
    """
    fields: Dict[str, Any] = {}

    for ln in lines:
        # Minor normalization to align with source version
        ln_norm = ln.replace(";", ":").replace("—", "-")

        # 1) No Polisi
        if LABELS["No Polisi"].search(ln_norm):
            rhs = _cleanup_value(_rhs_after_colon(ln_norm))
            m = PLATE_PAT.search(rhs.replace(" ", ""))
            if m:
                raw = m.group(0).replace(" ", "")
                rhs = _format_plate_token(raw)
            fields["license_plate"] = rhs
            continue

        # 2) Nilai Mutu
        if LABELS["Nilai Mutu"].search(ln_norm):
            rhs = _cleanup_value(_rhs_after_colon(ln_norm))
            m = GRADE_PAT.search(rhs)
            if m:
                letter = m.group(1).upper()
                code = m.group(2).upper().replace("O", "0")
                fields["grade_letter"] = letter
                fields["grade_code"] = code
                fields["grade"] = letter
            continue

        # 3) No SPTA
        if LABELS["No SPTA"].search(ln_norm):
            rhs = _rhs_after_colon(ln_norm)
            digits = "".join(DIGITS_PAT.findall(rhs))
            if digits:
                fields["spta"] = digits
            continue

        # 4) Nama Blok
        if LABELS["Nama Blok"].search(ln_norm):
            rhs = _rhs_after_colon(ln_norm)
            fields["block_name"] = _cleanup_value(rhs)
            continue

        # 5) Kode Blok
        if LABELS["Kode Blok"].search(ln_norm):
            rhs = _rhs_after_colon(ln_norm)
            rhs = rhs.replace("IIG", "II HG").replace("IHK", "I HG")
            fields["block_code"] = _cleanup_value(rhs)
            continue

        # 6) Timestamp (day-of-week anchored)
        if DOW_PAT.search(ln_norm):
            ts = ln_norm.strip()
            fields["timestamp_raw"] = ts
            try:
                dt = dateparser.parse(ts, languages=["id", "en"])
                fields["timestamp_iso"] = dt.isoformat() if dt else None
            except Exception as exc:
                # Keep raw timestamp; parsing is best-effort
                logger.debug("dateparser error on timestamp line: %s", exc)

    return fields


def canonical_text(fields: Dict[str, Any]) -> str:
    """
    Purpose: Produce a canonical multi-line summary text from parsed fields.
    """
    out: List[str] = []
    out.append(f"No Polisi: {fields.get('license_plate', '-')}")
    if fields.get("grade_letter") and fields.get("grade_code"):
        out.append(f"Nilai Mutu: {fields['grade_letter']} / {fields['grade_code']}")
    else:
        out.append("Nilai Mutu: -")
    out.append(f"No SPTA: {fields.get('spta', '-')}")
    out.append(f"Nama Blok: {fields.get('block_name', '-')}")
    out.append(f"Kode Blok: {fields.get('block_code', '-')}")
    out.append(fields.get("timestamp_raw", "Tanggal: -"))
    return "\n".join(out)
