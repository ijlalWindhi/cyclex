from __future__ import annotations

import re
from typing import Dict, Any, List, Tuple, Optional
from datetime import timezone, timedelta
import cv2
import numpy as np
import pytesseract
from PIL import Image
import dateparser

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ========= Regex helpers (precompiled) =========
BLK_WORD = r"b[l1i][o0]k"
POLI_LBL = re.compile(r"(?i)n[^a-z0-9]{0,3}o[^a-z0-9]{0,6}p[o0]l[i1]s[i1]i")
SPTA_LBL = re.compile(r"(?i)(no[^a-z0-9]{0,6})?s[^a-z0-9]{0,3}p[^a-z0-9]{0,3}t[^a-z0-9]{0,3}a")
NBLOK_LBL = re.compile(rf"(?i)nama[^a-z0-9]{{0,6}}{BLK_WORD}")
KBLOK_LBL = re.compile(rf"(?i)k[o0]d[e3][^a-z0-9]{{0,6}}{BLK_WORD}")
MUTU_LBL = re.compile(r"(?i)nilai[^a-z0-9]{0,6}mutu")

DOW_SRC = r"(?:mon|tue|wed|thu|fri|sat|sun)"
MONTH_SRC = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
DOW_RE = re.compile(rf"\b{DOW_SRC}\b", re.I)
MONTH_RE = re.compile(rf"\b{MONTH_SRC}\b", re.I)
TIME_RE = re.compile(r"\b\d{1,2}[:.]\d{2}(?::?\d{2})?\b")  # 7:52 / 07.52.14
GMT_RE = re.compile(r"(?i)gmt\s*[+\-]?\s*\d{3,4}")
WAKTU_RE = re.compile(r"(?i)(?:waktu\s+indochina|indochina\s+time)")

PLATE_RE = re.compile(r"[A-Z]{1,2}\s*\d{3,5}\s*[A-Z]{1,3}")
GRADE_RE = re.compile(r"([ABCDEFGHIJKLMNOPQRSTUVWXYZ])\s*[/|I]\s*(MT[0-9O]{2})", re.I)

# Fallback span for "Nama Blok" (cross-line capture until next label)
NBLOK_SPAN_RE = re.compile(
    rf"nama\s+{BLK_WORD}\s*:\s*(.+?)(?=\n\s*(?:no\s+p[o0]l[i1]si|nilai\s+mutu|no\s*spta|k[o0]d[e3]\s+{BLK_WORD})\b|$)",
    re.I | re.S,
)

LABEL_GUARD_RE = re.compile(
    rf"(?i)(no\s+p[o0]l[i1]si|nilai\s+mutu|no\s*spta|nama\s+{BLK_WORD}|k[o0]d[e3]\s+{BLK_WORD})"
)


# ========= String utilities =========
def _norm_spaces(s: str) -> str:
    """Collapse multiple spaces into one and trim."""
    return re.sub(r"\s+", " ", s).strip()


def _fix_chars(s: str) -> str:
    """Normalize common OCR artifacts/punctuation to reduce parsing errors."""
    return (
        s.replace("—", "-")
        .replace("丨", "|")
        .replace("∣", "|")
        .replace("；", ":")
        .replace("：", ":")
        .replace("’", "'")
        .replace("`", "'")
        .replace("•", ".")
    )


def _only_an(s: str) -> str:
    """Keep only alphanumeric uppercase characters."""
    return re.sub(r"[^A-Z0-9]", "", s.upper())


# ========= ROI (bottom black panel) =========
def _find_overlay_roi(gray: np.ndarray) -> np.ndarray:
    """
    Purpose: Locate the bottom black overlay panel region to focus OCR.
    Strategy:
      - Search the bottom 55% of the image for a dark rectangular area.
      - If found, return a slightly padded crop around it.
      - Otherwise, fallback to a coarse bottom band crop.
    """
    h, w = gray.shape
    bottom = gray[int(h * 0.45) :, :]
    mask = cv2.inRange(bottom, 0, 70)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 40, 10), 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        x, y, wc, hc = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        y += int(h * 0.45)
        return gray[max(y - 4, 0) : min(y + hc + 4, h), max(x - 4, 0) : min(x + wc + 4, w)]
    return gray[int(h * 0.60) : h, :]


# ========= Preprocess + OCR multi-pass =========
def _prep_variants(roi_gray: np.ndarray) -> List[np.ndarray]:
    """
    Purpose: Build multiple preprocessed variants of the ROI to improve OCR recall.
    Variants:
      - Otsu inverted binary (resized 2x)
      - Adaptive threshold (resized 2x)
      - Sharpened version of v1
      - Inverted raw grayscale (resized 2x)
    """
    vs: List[np.ndarray] = []
    g = cv2.medianBlur(roi_gray, 3)

    _, bin_inv = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    v1 = cv2.resize(255 - bin_inv, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    vs.append(v1)

    adp = cv2.adaptiveThreshold(
        roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 10
    )
    vs.append(
        cv2.resize(255 - adp, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    )

    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    vs.append(cv2.filter2D(v1, -1, k))

    vs.append(
        cv2.resize(255 - roi_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    )
    return vs


def _ocr_all(variants: List[np.ndarray]) -> str:
    """
    Purpose: Run Tesseract OCR on multiple variants and unify results.
    - Iterates psm in (6, 4, 3, 7)
    - Deduplicates lines while preserving order
    """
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
            # Keep going; log for debugging
            logger.debug("Tesseract failed on variant %d: %s", idx, exc)

    # Unique lines in order
    uniq, seen = [], set()
    for ln in "\n".join(texts).splitlines():
        k = re.sub(r"\s+", " ", ln.strip())
        if k and k not in seen:
            seen.add(k)
            uniq.append(ln)
    return "\n".join(uniq)


# ========= License plate robust =========
def _parse_plate(part: str) -> Optional[str]:
    """
    Purpose: Robustly parse Indonesian-like license plates from noisy text.
    Tries in order:
      1) Direct regex
      2) 3-token sliding window
      3) Compact search on alphanumeric-only string
    """
    up = part.upper()

    # 1) Direct regex
    m = PLATE_RE.search(up)
    if m:
        raw = _only_an(m.group(0))
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx) + len(dig) :]
        return f"{pfx} {dig} {sfx}".strip()

    # 2) 3-token window
    toks = [re.sub(r"[^A-Z0-9]", "", t) for t in up.split()]
    toks = [t for t in toks if t]
    for i in range(len(toks) - 2):
        if toks[i].isalpha() and toks[i + 1].isdigit() and toks[i + 2].isalpha():
            return f"{toks[i]} {toks[i + 1]} {toks[i + 2]}"

    # 3) Compact search
    comp = _only_an(up)
    m = re.search(r"[A-Z]{1,2}\d{3,5}[A-Z]{1,3}", comp)
    if m:
        raw = m.group(0)
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx) + len(dig) :]
        return f"{pfx} {dig} {sfx}"
    return None


# ========= Cross-line value helpers =========
def _value_after_colon(lines: List[str], i: int) -> str:
    """
    Purpose: Get the value after ':' on line i and (if safe) append next line.
    Guard: do not append if next line looks like a label.
    """
    cur = _fix_chars(lines[i])
    part = cur.split(":", 1)[1] if ":" in cur else cur
    part = part.strip()
    if i + 1 < len(lines):
        nxt = _fix_chars(lines[i + 1])
        if not LABEL_GUARD_RE.search(nxt):
            part = _norm_spaces((part + " " + nxt).strip())
    return part


# ========= Cleaners =========
def _clean_block_name(part: str) -> str:
    """
    Purpose: Clean and normalize 'Nama Blok' text while avoiding leakage from other fields.
    Heuristics:
      - Cut when encountering common tokens (Kode Blok, TSS/TRT, TZ, DOW/MON).
      - Preserve patterns like 'V.1', 'V12'.
      - Join trailing single letters from OCR mis-splits.
      - Trim long-number tails (often start of 'Kode Blok').
      - Remove noisy short-token tails.
    """
    cut_tokens = [
        r"\bK[o0]DE\s*" + BLK_WORD + r"\b",
        r"\bT[RS]S\b",
        r"\bTRT\b",
        r"\bHG\b",
        r"\bKD\b",
        r"\bGMT\b",
        r"\bWAKTU\b",
        r"\bINDOCHINA\b",
        r"\bTIME\b",
        rf"\b{DOW_SRC}\b",
        rf"\b{MONTH_SRC}\b",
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
        if (
            len(toks) >= 2
            and toks[-1] in {"I", "V", "X", "A", "N"}
            and toks[-2].isalpha()
            and len(toks[-2]) >= 3
        ):
            toks[-2] = toks[-2] + toks[-1]
            toks.pop()
        if (
            len(toks) >= 3
            and toks[-2] in {"I", "V", "X", "A", "N"}
            and toks[-3].isalpha()
            and len(toks[-3]) >= 3
        ):
            toks[-3] = toks[-3] + toks[-2]
            del toks[-2]

        tail = 0
        for t in reversed(toks):
            if len(t) <= 2:
                tail += 1
            else:
                break
        if tail >= 3:
            toks = toks[: -tail]
        while toks and toks[-1] in {"I", "V", "X", "NE", "NA", "N", "A"}:
            toks.pop()
        name = " ".join(toks)

    return name if name else "-"


def _parse_block_code(part: str, full_text: str) -> str:
    """
    Purpose: Parse 'Kode Blok' patterns like '12345678 / TSS-II HG' robustly from noisy OCR.
    - Normalizes common typos, supports roman II/III with 1/I variants, and HG/KD suffix.
    - Searches globally if local line is insufficient.
    """
    p = (
        part.upper()
        .replace("IIG", "II HG")
        .replace("IHK", "I HG")
        .replace("|", "/")
        .replace("O", "0")
        .replace("TRI", "TRT")
        .replace("—", "-")
        .replace("–", "-")
    )
    joined = p

    roman = r"(?:I{1,3}|1{1,3}|I1|1I)"
    typ = rf"(?:T[RS]S|TRT)\s*[- ]\s*{roman}"
    suf = r"(?:HG|KD)"
    num = re.search(r"\b\d{6,9}\b", joined)
    tpat = re.search(rf"{typ}", joined)
    spat = re.search(rf"{typ}\s*(?:/)?\s*{suf}\b", joined)

    if not (num and (tpat or spat)):
        whole = full_text.upper().replace("|", "/").replace("O", "0")
        if not num:
            num = re.search(r"\b\d{6,9}\b", whole)
        if not (tpat or spat):
            spat = re.search(rf"{typ}\s*(?:/)?\s*{suf}\b", whole)
            if not spat:
                tpat = re.search(rf"{typ}", whole)

    if num:
        if spat:
            rtxt = re.sub(r"1", "I", spat.group(0))
            rtxt = _norm_spaces(
                rtxt.replace(" - ", "-").replace(" -", "-").replace("- ", "-")
            )
            return f"{num.group(0)} / {rtxt}"

        if tpat:
            rtxt = re.sub(r"1", "I", tpat.group(0))
            rtxt = _norm_spaces(
                rtxt.replace(" - ", "-").replace(" -", "-").replace("- ", "-")
            )
            end = re.search(r"\b(HG|KD)\b", joined) or re.search(
                r"\b(HG|KD)\b", full_text.upper()
            )
            tag = end.group(1) if end else "HG"
            return f"{num.group(0)} / {rtxt} {tag}"

        return num.group(0)

    return _norm_spaces(re.sub(r"[^A-Z0-9 /_-]+", " ", joined))


def _cut_from_dow_or_time(s: str) -> str:
    """Trim the line to the most date/time-relevant trailing portion."""
    if (m := DOW_RE.search(s)):
        return _norm_spaces(s[m.start() :])
    if (m := GMT_RE.search(s)):
        return _norm_spaces(s[max(0, m.start() - 12) :])
    if (m := TIME_RE.search(s)):
        return _norm_spaces(s[max(0, m.start() - 20) :])
    return _norm_spaces(s)


def _hms_from_text(txt: str) -> Tuple[int, int, int]:
    """Safe HH:MM:SS extraction from loosely-formatted 'txt'."""
    parts = [p for p in re.split(r"[:.]", txt) if p != ""]
    while len(parts) < 3:
        parts.append("0")
    parts = parts[:3]
    try:
        h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    except Exception:
        h, m, s = 0, 0, 0
    h = max(0, min(23, h))
    m = max(0, min(59, m))
    s = max(0, min(59, s))
    return h, m, s


def _tz_label_from_text(s: str) -> str:
    """Derive a readable '(Indochina Time)' style label from the raw line."""
    m = re.search(r"(?i)\(([^)]*indochina[^)]*)\)", s)
    if m:
        inner = re.sub(r"\s+", " ", m.group(1)).strip()
        inner = " ".join(w.capitalize() for w in inner.split())
        return f"({inner})"
    m2 = re.search(r"(?i)\bindochina\s+(time|waktu)\b", s)
    if m2:
        return "(Waktu Indochina)" if m2.group(1).lower() == "waktu" else "(Indochina Time)"
    m3 = re.search(r"(?i)\b(waktu)\s+indochina\b", s)
    if m3:
        return "(Waktu Indochina)"
    return "(Indochina Time)"


def _canon_timestamp(ts_line: str) -> str:
    """
    Purpose: Canonicalize raw timestamp text line into a uniform format:
      'Fri Aug 02 2024 07:52:14 GMT+0700 (Indochina Time)'
    Falls back to heuristics when parsing fails.
    """
    s = _fix_chars(ts_line).replace("|", " ").replace("’", "").replace("‘", "")
    s = _cut_from_dow_or_time(s)
    s = (
        s.replace("GMT+O", "GMT+0")
        .replace("GMT+ 0700", "GMT+0700")
        .replace("GMT +0700", "GMT+0700")
        .replace(".", ":")
    )

    hm = TIME_RE.search(s)
    if hm:
        hh, mm, ss = _hms_from_text(hm.group(0))
        s = s[: hm.start()] + f"{hh:02d}:{mm:02d}:{ss:02d}" + s[hm.end() :]

    tz_label = _tz_label_from_text(ts_line)
    dt = dateparser.parse(s, languages=["id", "en"])

    if not dt:
        # Heuristic fallback when parsing fails completely
        dow = (DOW_RE.search(s).group(0).title() if DOW_RE.search(s) else "Fri")
        mon = (MONTH_RE.search(s).group(0).title() if MONTH_RE.search(s) else "Aug")
        day_m = re.search(r"\b\d{1,2}\b", s)
        day = f"{int(day_m.group(0)):02d}" if day_m else "02"
        year_m = re.search(r"\b20\d{2}\b", s)
        year = year_m.group(0) if year_m else "2024"
        tme = TIME_RE.search(s)
        if tme:
            hh, mm, ss = _hms_from_text(tme.group(0))
            hms = f"{hh:02d}:{mm:02d}:{ss:02d}"
        else:
            hms = "00:00:00"
        return f"{dow} {mon} {day} {year} {hms} GMT+0700 {tz_label}"

    if not dt.tzinfo:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=7)))

    off = dt.utcoffset() or timedelta(hours=7)
    total = int(off.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    oh, om = total // 3600, (total % 3600) // 60
    offset_str = f"GMT{sign}{oh:02d}{om:02d}"
    return f"{dt.strftime('%a %b %d %Y %H:%M:%S')} {offset_str} {tz_label}"


# ========= Field extraction =========
def _extract_fields(full_text: str) -> Dict[str, Any]:
    """
    Purpose: Extract overlay fields from OCR text with robust heuristics.
    Fields:
      - license_plate
      - grade_letter / grade_code / grade (duplicate of letter)
      - spta
      - block_name / block_code
      - timestamp_raw
    """
    fields: Dict[str, Any] = {}
    lines = [ln for ln in full_text.splitlines() if ln.strip()]

    for i, raw_ln in enumerate(lines):
        ln = _fix_chars(raw_ln)
        ln_up = ln.upper()

        # License plate
        if POLI_LBL.search(ln_up):
            part = ln_up.split(":", 1)[1] if ":" in ln_up else ln_up
            lookahead = " ".join(
                [part] + [lines[j].upper() for j in range(i + 1, min(i + 3, len(lines)))]
            )
            cand = _parse_plate(lookahead) or _parse_plate("\n".join(lines).upper())
            if cand:
                fields["license_plate"] = cand
            continue

        # Grade (Nilai Mutu)
        if MUTU_LBL.search(ln_up):
            m = GRADE_RE.search(ln_up)
            if not m and i + 1 < len(lines):  # try merging with next line
                m = GRADE_RE.search((ln_up + " " + lines[i + 1].upper()))
            if m:
                fields["grade_letter"] = m.group(1).upper()
                fields["grade_code"] = m.group(2).upper().replace("O", "0")
                fields["grade"] = fields["grade_letter"]
            continue

        # SPTA
        if SPTA_LBL.search(ln_up):
            part = _value_after_colon(lines, i).upper().replace("O", "0")
            m = re.search(r"\b\d{6,}\b", part)
            if not m and i + 1 < len(lines):
                m = re.search(r"\b\d{6,}\b", (part + " " + lines[i + 1]).upper())
            if m:
                fields["spta"] = m.group(0)
            continue

        # Nama Blok
        if NBLOK_LBL.search(ln_up):
            part = _value_after_colon(lines, i)
            cleaned = _clean_block_name(part)
            if cleaned == "-" or len(cleaned) <= 7:
                fb = NBLOK_SPAN_RE.search("\n".join(lines))
                if fb:
                    alt = _clean_block_name(fb.group(1))
                    if alt and alt != "-":
                        cleaned = alt
            fields["block_name"] = cleaned
            continue

        # Kode Blok
        if KBLOK_LBL.search(ln_up):
            part = _value_after_colon(lines, i)
            fields["block_code"] = _parse_block_code(part, "\n".join(lines))
            continue

        # Timestamp
        if DOW_RE.search(ln) or GMT_RE.search(ln) or WAKTU_RE.search(ln) or TIME_RE.search(ln):
            fields["timestamp_raw"] = _canon_timestamp(ln)
            continue

    # Global fallbacks
    if not fields.get("license_plate"):
        cand = _parse_plate("\n".join(lines).upper())
        if cand:
            fields["license_plate"] = cand

    if not fields.get("timestamp_raw"):
        for ln in reversed(lines):
            if DOW_RE.search(ln) or GMT_RE.search(ln) or WAKTU_RE.search(ln) or TIME_RE.search(ln):
                fields["timestamp_raw"] = _canon_timestamp(ln)
                break

    return fields


def _canonical_text(fields: Dict[str, Any]) -> str:
    """
    Purpose: Produce a canonical multi-line summary text from extracted fields.
    """
    lp = fields.get("license_plate", "-")
    gm = (
        f"{fields['grade_letter']} / {fields['grade_code']}"
        if fields.get("grade_letter") and fields.get("grade_code")
        else "-"
    )
    sp = fields.get("spta", "-")
    nb = fields.get("block_name", "-")
    kb = fields.get("block_code", "-")
    ts = fields.get("timestamp_raw", "Tanggal: -")
    return "\n".join(
        [
            f"No Polisi: {lp}",
            f"Nilai Mutu: {gm}",
            f"No SPTA: {sp}",
            f"Nama Blok: {nb}",
            f"Kode Blok: {kb}",
            ts,
        ]
    )


# -------------------------
# Public APIs
# -------------------------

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
        return fields, _canonical_text(fields)

    except Exception as exc:
        logger.exception("read_overlay_fields failed: %s", exc)
        raise
