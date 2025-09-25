from __future__ import annotations

import os
import re
from datetime import timezone, timedelta
from typing import Dict, Any, List, Tuple, Optional
import cv2
import numpy as np
import pytesseract
from PIL import Image
import dateparser

from app.utils.logger import get_logger

logger = get_logger(__name__)

# =========================
# Regex (precompiled)
# =========================
BLK_WORD = r"b[l1i][o0]k"
POLI_LBL = re.compile(r"(?i)\bno[^a-z0-9]{0,6}p?o?l[i1]s[i1]i\b")
SPTA_LBL = re.compile(r"(?i)(no[^a-z0-9]{0,6})?s[^a-z0-9]{0,3}p[^a-z0-9]{0,3}t[^a-z0-9]{0,3}a")
NBLOK_LBL = re.compile(rf"(?i)nama[^a-z0-9]{{0,6}}{BLK_WORD}")
KBLOK_LBL = re.compile(rf"(?i)k[o0]d[e3][^a-z0-9]{{0,6}}{BLK_WORD}")
MUTU_LBL = re.compile(r"(?i)nilai[^a-z0-9]{0,6}mutu")

DOW_SRC = r"(?:mon|tue|wed|thu|fri|sat|sun)"
MONTH_SRC = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
DOW_RE = re.compile(rf"\b{DOW_SRC}\b", re.I)
MONTH_RE = re.compile(rf"\b{MONTH_SRC}\b", re.I)
TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?::?\d{2})?\b")
GMT_RE = re.compile(r"(?i)gmt\s*[+\-]?\s*\d{3,4}")
WAKTU_RE = re.compile(r"(?i)(?:waktu\s+indochina|indochina\s+time)")
PLATE_RE = re.compile(r"[A-Z]{1,2}\s*\d{3,5}\s*[A-Z]{1,3}")
GRADE_RE = re.compile(r"([A-Z])\s*[/\|I]\s*M\s*T\s*[-:\s]*([A-Z0-9]{2})", re.I)
NBLOK_SPAN_RE = re.compile(
    rf"nama\s+{BLK_WORD}\s*:\s*(.+?)(?=\n\s*(?:no\s+p[o0]l[i1]si|nilai\s+mutu|no\s*spta|k[o0]d[e3]\s+{BLK_WORD})\b|$)",
    re.I | re.S,
)
LABEL_GUARD_RE = re.compile(
    rf"(?i)(no\s+p[o0]l[i1]si|nilai\s+mutu|no\s*spta|nama\s+{BLK_WORD}|k[o0]d[e3]\s+{BLK_WORD})"
)

# =========================
# String utilities
# =========================
def _norm_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def _fix_chars(s: str) -> str:
    return (
        s.replace("—", "-").replace("–", "-")
        .replace("丨", "|").replace("∣", "|")
        .replace("；", ":").replace("：", ":")
        .replace("’", "'").replace("`", "'")
        .replace("•", ".")
    )

def _only_an(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())

# =========================
# ROI detection (bottom panel)
# =========================
def _find_overlay_roi(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    rx0 = float(os.getenv("SGN_ROI_X0", "0.45"))
    ry0 = float(os.getenv("SGN_ROI_Y0", "0.70"))
    rx1 = float(os.getenv("SGN_ROI_X1", "0.97"))
    ry1 = float(os.getenv("SGN_ROI_Y1", "0.96"))

    x0, y0 = int(w * rx0), int(h * ry0)
    x1, y1 = int(w * rx1), int(h * ry1)
    x0 = max(0, min(x0, w - 1)); x1 = max(x0 + 1, min(x1, w))
    y0 = max(0, min(y0, h - 1)); y1 = max(y0 + 1, min(y1, h))

    roi = gray[y0:y1, x0:x1]

    try:
        _, th = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv = 255 - th
        k = max(min(w, h) // 300, 3)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        m = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel, iterations=2)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            x, y, ww, hh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            pad = int(min(roi.shape[:2]) * 0.01)
            roi = roi[max(0, y - pad):min(roi.shape[0], y + hh + pad),
                      max(0, x - pad):min(roi.shape[1], x + ww + pad)]
    except Exception:
        pass

    return roi

# =========================
# Preprocess + OCR
# =========================
def _prep_variants(roi_gray: np.ndarray) -> List[np.ndarray]:
    g = cv2.medianBlur(roi_gray, 3)

    # v1: Otsu inverted -> resize 2x
    _, bin_inv = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    v1 = cv2.resize(255 - bin_inv, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # v2: adaptive -> resize 2x
    adp = cv2.adaptiveThreshold(roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 35, 10)
    v2 = cv2.resize(255 - adp, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    # v3: sharpen v1
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    v3 = cv2.filter2D(v1, -1, k)

    # v4: invert gray -> resize 2x
    v4 = cv2.resize(255 - roi_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)

    return [v1, v2, v3, v4]

def _reduce_to_panel_block(lines: List[str]) -> List[str]:
    def is_lp(s: str) -> bool: return bool(POLI_LBL.search(s) or PLATE_RE.search(s.upper()))
    def is_grade(s: str) -> bool: return bool(MUTU_LBL.search(s))
    def is_spta(s: str) -> bool: return bool(SPTA_LBL.search(s))
    def is_nblok(s: str) -> bool: return bool(NBLOK_LBL.search(s))
    def is_kblok(s: str) -> bool: return bool(KBLOK_LBL.search(s))
    def is_timestamp(s: str) -> bool: return bool(DOW_RE.search(s) or GMT_RE.search(s) or WAKTU_RE.search(s) or TIME_RE.search(s))

    out: List[str] = []
    got = {"lp": False, "grade": False, "spta": False, "nblok": False, "kblok": False, "ts": False}

    for s in (ln.strip() for ln in lines):
        if not s or len(s) <= 2 or re.fullmatch(r"\(?[^\w)]{0,3}\)?", s):
            continue
        if not got["lp"] and is_lp(s): out.append(s); got["lp"] = True; continue
        if not got["grade"] and is_grade(s): out.append(s); got["grade"] = True; continue
        if not got["spta"] and is_spta(s): out.append(s); got["spta"] = True; continue
        if not got["nblok"] and is_nblok(s): out.append(s); got["nblok"] = True; continue
        if not got["kblok"] and is_kblok(s): out.append(s); got["kblok"] = True; continue
        if not got["ts"] and is_timestamp(s):
            out.append(s); got["ts"] = True; break

    return out if out else lines

def _ocr_all(variants: List[np.ndarray]) -> str:
    texts: List[str] = []
    for idx, img in enumerate(variants):
        try:
            pil = Image.fromarray(img)
            for psm in (6, 4, 3, 7):
                cfg = f"--oem 3 --psm {psm} -c preserve_interword_spaces=1"
                t = pytesseract.image_to_string(pil, lang="eng+ind", config=cfg)
                t = "\n".join(s.strip() for s in t.splitlines() if s.strip())
                if t:
                    texts.append(t)
        except Exception as exc:
            logger.debug("Tesseract failed on variant %d: %s", idx, exc)

    # unify unique lines (preserve order)
    seen, raw_lines = set(), []
    for ln in "\n".join(texts).splitlines():
        k = re.sub(r"\s+", " ", ln.strip())
        if k and k not in seen:
            seen.add(k)
            raw_lines.append(ln)

    cleaned_lines = _reduce_to_panel_block(raw_lines)
    cleaned_text = "\n".join(cleaned_lines)
    return cleaned_text

# =========================
# Parsers
# =========================
def _parse_plate(part: str) -> Optional[str]:
    up = part.upper()

    m = PLATE_RE.search(up)
    if m:
        raw = _only_an(m.group(0))
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx) + len(dig):]
        return f"{pfx} {dig} {sfx}".strip()

    toks = [re.sub(r"[^A-Z0-9]", "", t) for t in up.split() if t]
    for i in range(len(toks) - 2):
        if toks[i].isalpha() and toks[i+1].isdigit() and toks[i+2].isalpha():
            return f"{toks[i]} {toks[i+1]} {toks[i+2]}"

    comp = _only_an(up)
    m = re.search(r"[A-Z]{1,2}\d{3,5}[A-Z]{1,3}", comp)
    if m:
        raw = m.group(0)
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx) + len(dig):]
        return f"{pfx} {dig} {sfx}"
    return None

def _value_after_colon(lines: List[str], i: int) -> str:
    cur = _fix_chars(lines[i])
    part = cur.split(":", 1)[1] if ":" in cur else cur
    part = part.strip()
    if i + 1 < len(lines):
        nxt = _fix_chars(lines[i + 1])
        if not LABEL_GUARD_RE.search(nxt):
            part = _norm_spaces(f"{part} {nxt}")
    return part

def _clean_block_name(part: str) -> str:
    cut_tokens = [
        r"\bK[o0]DE\s*" + BLK_WORD + r"\b", r"\bT[RS]S\b", r"\bTRT\b", r"\bHG\b", r"\bKD\b",
        r"\bGMT\b", r"\bWAKTU\b", r"\bindochina\b", rf"\b{DOW_SRC}\b", rf"\b{MONTH_SRC}\b",
    ]
    p = _fix_chars(part)
    for tok in cut_tokens:
        p = re.split(tok, p, flags=re.I)[0]

    keep_v = re.search(r"\bV\.?\d{1,2}\b", p, flags=re.I)
    name = re.sub(r"[^A-Za-z0-9 ./_\-]+", " ", p).upper()
    name = _norm_spaces(name)

    m_v = list(re.finditer(r"\bV\.?\d{1,2}\b", name))
    if m_v:
        name = name[: m_v[-1].end()].strip()

    name = re.split(r"\b\d{4,}\b", name)[0].strip()

    if not keep_v:
        toks = name.split()
        if len(toks) >= 2 and toks[-1] in {"I", "V", "X", "A", "N"} and toks[-2].isalpha() and len(toks[-2]) >= 3:
            toks[-2] += toks[-1]; toks.pop()
        if len(toks) >= 3 and toks[-2] in {"I", "V", "X", "A", "N"} and toks[-3].isalpha() and len(toks[-3]) >= 3:
            toks[-3] += toks[-2]; del toks[-2]
        while toks and toks[-1] in {"I", "V", "X", "NE", "NA", "N", "A"}:
            toks.pop()
        name = " ".join(toks)

    return name if name else "-"

def _parse_block_code(part: str, full_text: str) -> str:
    p = (
        part.upper().replace("IIG", "II HG").replace("IHK", "I HG")
        .replace("|", "/").replace("O", "0").replace("TRI", "TRT")
        .replace("—", "-").replace("–", "-")
    )
    roman = r"(?:I{1,3}|1{1,3}|I1|1I)"
    typ = rf"(?:T[RS]S|TRT)\s*[- ]\s*{roman}"
    suf = r"(?:HG|KD)"
    joined = p
    whole = full_text.upper().replace("|", "/").replace("O", "0")

    def _find_num(s: str): return re.search(r"\b\d{6,9}\b", s)
    num = _find_num(joined) or _find_num(whole)
    spat = re.search(rf"{typ}\s*(?:/)?\s*{suf}\b", joined) or re.search(rf"{typ}\s*(?:/)?\s*{suf}\b", whole)
    tpat = re.search(rf"{typ}\b", joined) or re.search(rf"{typ}\b", whole)

    if num:
        if spat:
            rtxt = _norm_spaces(re.sub(r"1", "I", spat.group(0)).replace(" - ", "-").replace(" -", "-").replace("- ", "-"))
            return f"{num.group(0)} / {rtxt}"
        if tpat:
            rtxt = _norm_spaces(re.sub(r"1", "I", tpat.group(0)).replace(" - ", "-").replace(" -", "-").replace("- ", "-"))
            end = re.search(r"\b(HG|KD)\b", joined) or re.search(r"\b(HG|KD)\b", whole)
            tag = end.group(1) if end else "HG"
            return f"{num.group(0)} / {rtxt} {tag}"
        return num.group(0)

    return _norm_spaces(re.sub(r"[^A-Z0-9 /_-]+", " ", joined))

def _cut_from_dow_or_time(s: str) -> str:
    if (m := DOW_RE.search(s)):  return _norm_spaces(s[m.start():])
    if (m := GMT_RE.search(s)):  return _norm_spaces(s[max(0, m.start() - 12):])
    if (m := TIME_RE.search(s)): return _norm_spaces(s[max(0, m.start() - 20):])
    return _norm_spaces(s)

def _hms_from_text(txt: str) -> Tuple[int, int, int]:
    parts = [p for p in re.split(r"[:.]", txt) if p != ""]
    while len(parts) < 3: parts.append("0")
    parts = parts[:3]
    try:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    except Exception:
        h, m, s = 0, 0, 0
    return max(0, min(23, h)), max(0, min(59, m)), max(0, min(59, s))

def _tz_label_from_text(s: str) -> str:
    m = re.search(r"(?i)\(([^)]*indochina[^)]*)\)", s)
    if m:
        inner = _norm_spaces(m.group(1))
        inner = " ".join(w.capitalize() for w in inner.split())
        return f"({inner})"
    if re.search(r"(?i)\bindochina\s+waktu\b", s):
        return "(Waktu Indochina)"
    if re.search(r"(?i)\bwaktu\s+indochina\b", s):
        return "(Waktu Indochina)"
    return "(Indochina Time)"

def _canon_timestamp(ts_line: str) -> str:
    s = _fix_chars(ts_line).replace("|", " ").replace("’", "").replace("‘", "")
    s = _cut_from_dow_or_time(s)
    s = s.replace("GMT+O", "GMT+0").replace("GMT+ 0700", "GMT+0700").replace("GMT +0700", "GMT+0700").replace(".", ":")

    if (hm := TIME_RE.search(s)):
        hh, mm, ss = _hms_from_text(hm.group(0))
        s = s[: hm.start()] + f"{hh:02d}:{mm:02d}:{ss:02d}" + s[hm.end():]

    tz_label = _tz_label_from_text(ts_line)
    dt = dateparser.parse(s, languages=["id", "en"])

    if not dt:
        dow = (DOW_RE.search(s).group(0).title() if DOW_RE.search(s) else "Fri")
        mon = (MONTH_RE.search(s).group(0).title() if MONTH_RE.search(s) else "Aug")
        day_m = re.search(r"\b\d{1,2}\b", s); day = f"{int(day_m.group(0)):02d}" if day_m else "02"
        year_m = re.search(r"\b20\d{2}\b", s); year = year_m.group(0) if year_m else "2024"
        tme = TIME_RE.search(s)
        hms = f"{_hms_from_text(tme.group(0))[0]:02d}:{_hms_from_text(tme.group(0))[1]:02d}:{_hms_from_text(tme.group(0))[2]:02d}" if tme else "00:00:00"
        return f"{dow} {mon} {day} {year} {hms} GMT+0700 {tz_label}"

    if not dt.tzinfo:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=7)))

    off = dt.utcoffset() or timedelta(hours=7)
    total = int(off.total_seconds()); sign = "+" if total >= 0 else "-"
    total = abs(total); oh, om = total // 3600, (total % 3600) // 60
    offset_str = f"GMT{sign}{oh:02d}{om:02d}"
    return f"{dt.strftime('%a %b %d %Y %H:%M:%S')} {offset_str} {tz_label}"

# =========================
# Extraction + Canon text
# =========================
def _extract_fields(full_text: str) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    lines = [ln for ln in full_text.splitlines() if ln.strip()]

    for i, raw_ln in enumerate(lines):
        ln = _fix_chars(raw_ln); up = ln.upper()

        # License plate
        if POLI_LBL.search(up):
            part = up.split(":", 1)[1] if ":" in up else up
            lookahead = " ".join([part] + [lines[j].upper() for j in range(i + 1, min(i + 3, len(lines)))])
            cand = _parse_plate(lookahead) or _parse_plate("\n".join(lines).upper())
            if cand: fields["license_plate"] = cand
            continue

        # Grade
        if MUTU_LBL.search(up):
            m = GRADE_RE.search(up) or (GRADE_RE.search((up + " " + (lines[i + 1].upper() if i + 1 < len(lines) else ""))))
            if m:
                letter = m.group(1).upper()
                suf_norm = m.group(2).upper().translate(str.maketrans({"O": "0", "S": "5", "I": "1", "L": "1"}))
                fields["grade_letter"] = letter
                fields["grade_code"] = f"MT{suf_norm}"
                fields["grade"] = letter
            continue

        # SPTA
        if SPTA_LBL.search(up):
            part = _value_after_colon(lines, i).upper().replace("O", "0")
            m = re.search(r"\b\d{6,}\b", part) or (re.search(r"\b\d{6,}\b", (part + " " + (lines[i + 1] if i + 1 < len(lines) else "")).upper()))
            if m: fields["spta"] = m.group(0)
            continue

        # Nama blok
        if NBLOK_LBL.search(up):
            part = _value_after_colon(lines, i)
            cleaned = _clean_block_name(part)
            if cleaned == "-" or len(cleaned) <= 7:
                fb = NBLOK_SPAN_RE.search("\n".join(lines))
                if fb:
                    alt = _clean_block_name(fb.group(1))
                    if alt and alt != "-": cleaned = alt
            fields["block_name"] = cleaned
            continue

        # Kode blok
        if KBLOK_LBL.search(up):
            part = _value_after_colon(lines, i)
            fields["block_code"] = _parse_block_code(part, "\n".join(lines))
            continue

        if "license_plate" not in fields and PLATE_RE.search(up):
            cand = _parse_plate(up)
            if cand: fields["license_plate"] = cand

        # Timestamp
        if DOW_RE.search(ln) or GMT_RE.search(ln) or WAKTU_RE.search(ln) or TIME_RE.search(ln):
            fields["timestamp_raw"] = _canon_timestamp(ln)
            continue

    # Fallbacks global
    if "license_plate" not in fields:
        cand = _parse_plate("\n".join(lines).upper())
        if cand: fields["license_plate"] = cand

    if "timestamp_raw" not in fields:
        for ln in reversed(lines):
            if DOW_RE.search(ln) or GMT_RE.search(ln) or WAKTU_RE.search(ln) or TIME_RE.search(ln):
                fields["timestamp_raw"] = _canon_timestamp(ln); break

    return fields

def _canonical_text(fields: Dict[str, Any]) -> str:
    lp = fields.get("license_plate", "-")
    gm = f"{fields['grade_letter']} / {fields['grade_code']}" if fields.get("grade_letter") and fields.get("grade_code") else "-"
    sp = fields.get("spta", "-")
    nb = fields.get("block_name", "-")
    kb = fields.get("block_code", "-")
    ts = fields.get("timestamp_raw", "Tanggal: -")
    return "\n".join([
        f"No Polisi: {lp}",
        f"Nilai Mutu: {gm}",
        f"No SPTA: {sp}",
        f"Nama Blok: {nb}",
        f"Kode Blok: {kb}",
        ts,
    ])

# =========================
# Public API
# =========================
def read_overlay_fields(image_bytes: bytes) -> Tuple[Dict[str, Any], str]:
    """
    Purpose: Run OCR on the bottom overlay panel and extract normalized fields.
    Returns:
      (fields_dict, canonical_text)
    Raises:
      ValueError if the image cannot be decoded.
    """
    try:
        arr = np.frombuffer(image_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Invalid image bytes")

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        roi = _find_overlay_roi(gray)
        variants = _prep_variants(roi)
        full_text = _ocr_all(variants)
        fields = _extract_fields(full_text)

        logger.debug("Extracted fields: %s", fields)
        return fields, _canonical_text(fields)

    except Exception as exc:
        logger.exception("read_overlay_fields failed: %s", exc)
        raise
