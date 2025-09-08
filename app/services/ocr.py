from __future__ import annotations
import cv2, numpy as np, pytesseract, re
from PIL import Image
from typing import Dict, Any, List, Tuple
import dateparser
from datetime import timezone, timedelta

# ========= ROI (bottom black panel) =========
def _find_overlay_roi(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    bottom = gray[int(h * 0.45):, :]
    mask = cv2.inRange(bottom, 0, 70)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 40, 10), 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        x, y, wc, hc = cv2.boundingRect(max(cnts, key=cv2.contourArea))
        y += int(h * 0.45)
        return gray[max(y-4,0):min(y+hc+4,h), max(x-4,0):min(x+wc+4,w)]
    return gray[int(h*0.60):h, :]

# ========= Preprocess + OCR multi-pass =========
def _prep_variants(roi_gray: np.ndarray) -> List[np.ndarray]:
    vs: List[np.ndarray] = []
    g = cv2.medianBlur(roi_gray, 3)
    _, bin_inv = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    v1 = cv2.resize(255 - bin_inv, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    vs.append(v1)
    adp = cv2.adaptiveThreshold(roi_gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,35,10)
    vs.append(cv2.resize(255-adp, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    vs.append(cv2.filter2D(v1, -1, k))
    vs.append(cv2.resize(255-roi_gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC))
    return vs

def _ocr_all(variants: List[np.ndarray]) -> str:
    texts: List[str] = []
    for img in variants:
        pil = Image.fromarray(img)
        for psm in (6,4,3,7):
            cfg = f"--oem 3 --psm {psm} -c preserve_interword_spaces=1"
            t = pytesseract.image_to_string(pil, lang="eng+ind", config=cfg)
            t = "\n".join(s.strip() for s in t.splitlines() if s.strip())
            if t: texts.append(t)
    # unique lines
    uniq, seen = [], set()
    for ln in "\n".join(texts).splitlines():
        k = re.sub(r"\s+"," ", ln.strip())
        if k and k not in seen:
            seen.add(k); uniq.append(ln)
    return "\n".join(uniq)

# ========= Regex helpers =========
POLI_LBL    = re.compile(r"(?i)n[^a-z0-9]{0,3}o[^a-z0-9]{0,6}p[o0]l[i1]s[i1]i")
SPTA_LBL    = re.compile(r"(?i)(no[^a-z0-9]{0,6})?s[^a-z0-9]{0,3}p[^a-z0-9]{0,3}t[^a-z0-9]{0,3}a")
NBLOK_LBL   = re.compile(r"(?i)nama[^a-z0-9]{0,6}blok")
KBLOK_LBL   = re.compile(r"(?i)kode[^a-z0-9]{0,6}blok")
MUTU_LBL    = re.compile(r"(?i)nilai[^a-z0-9]{0,6}mutu")
DOW_SRC     = r"(?:mon|tue|wed|thu|fri|sat|sun)"
MONTH_SRC   = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
DOW_RE      = re.compile(rf"\b{DOW_SRC}\b", re.I)
MONTH_RE    = re.compile(rf"\b{MONTH_SRC}\b", re.I)
PLATE_RE    = re.compile(r"[A-Z]{1,2}\s*\d{3,5}\s*[A-Z]{1,3}")
GRADE_RE    = re.compile(r"([ABC])\s*[/|I]\s*(MT[0-9O]{2})", re.I)

def _norm_spaces(s: str) -> str: return re.sub(r"\s+"," ", s).strip()
def _fix_chars(s: str) -> str:
    return (s.replace("—","-").replace("丨","|").replace("∣","|")
             .replace("；",":").replace("：",":").replace("’","'").replace("`","'"))

def _only_an(s: str) -> str: return re.sub(r"[^A-Z0-9]","", s.upper())

# ========= License plate robust =========
def _parse_plate(part: str) -> str | None:
    up = part.upper()
    # 1) direct regex
    m = PLATE_RE.search(up)
    if m:
        raw = _only_an(m.group(0))
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx)+len(dig):]
        return f"{pfx} {dig} {sfx}".strip()
    # 2) 3-token window
    toks = [re.sub(r"[^A-Z0-9]","", t) for t in up.split()]
    toks = [t for t in toks if t]
    for i in range(len(toks)-2):
        if toks[i].isalpha() and toks[i+1].isdigit() and toks[i+2].isalpha():
            return f"{toks[i]} {toks[i+1]} {toks[i+2]}"
    # 3) compact search
    comp = _only_an(up)
    m = re.search(r"[A-Z]{1,2}\d{3,5}[A-Z]{1,3}", comp)
    if m:
        raw = m.group(0)
        pfx = re.match(r"^[A-Z]{1,2}", raw).group(0)
        dig = re.search(r"\d{3,5}", raw).group(0)
        sfx = raw[len(pfx)+len(dig):]
        return f"{pfx} {dig} {sfx}"
    return None

# ========= Cleaners =========
def _clean_block_name(part: str) -> str:
    cut_tokens = [
        r"\bKODE\s*BLOK\b", r"\bT[RS]S\b", r"\bTRT\b", r"\bHG\b", r"\bKD\b",
        r"\bGMT\b", r"\bWAKTU\b",
        rf"\b{DOW_SRC}\b", rf"\b{MONTH_SRC}\b",
    ]
    p = part
    for tok in cut_tokens:
        p = re.split(tok, p, flags=re.I)[0]
    name = re.sub(r'[^A-Za-z0-9 ./_\-]+',' ', p).upper()
    name = _norm_spaces(name)
    toks = name.split()
    while toks and toks[-1] in {"I","V","X","NE","NA","N","A"}:
        toks.pop()
    return " ".join(toks) if toks else "-"

def _parse_block_code(part: str, full_text: str) -> str:
    p = (part.upper().replace("IIG","II HG").replace("IHK","I HG")
                  .replace("|","/").replace("O","0").replace("TRI","TRT"))
    p = re.split(rf"\b(GMT|WAKTU|INDOCHINA|{DOW_SRC}|{MONTH_SRC})\b", p, flags=re.I)[0]
    num = re.search(r"\b\d{6,9}\b", p)
    typ = re.search(r"\b(T[RS]S|TRT)\s*[- ]\s*[I1]{1,3}\b", p)
    suf = re.search(r"\b(HG|KD)\b", p)
    if num and (typ or suf):
        roman = re.sub(r"1","I", typ.group(0), flags=re.I).replace(" ", "") if typ else "TSS-II"
        tag = suf.group(1) if suf else "HG"
        return f"{num.group(0)} / {roman} {tag}".strip()

    gtyp = re.search(r"\b(T[RS]S|TRT)\s*[- ]\s*[I1]{1,3}\s*(HG|KD)\b", full_text.upper())
    if num and gtyp:
        roman = re.sub(r"1","I", gtyp.group(0), flags=re.I)
        return f"{num.group(0)} / {_norm_spaces(roman)}"
    if num:
        return num.group(0)
    return _norm_spaces(re.sub(r'[^A-Z0-9 /_-]+',' ', p))

def _cut_from_dow(s: str) -> str:
    m = DOW_RE.search(s)
    return _norm_spaces(s[m.start():]) if m else _norm_spaces(s)

def _canon_timestamp(ts_line: str) -> str:
    s = ts_line.replace("|"," ").replace("’","").replace("‘","").replace("`","")
    s = _cut_from_dow(s)
    m = re.search(r"\b(\d{1,2})\D+(\d{2})(?:\D+(\d{2}))?\b", s)
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        s = re.sub(r"\b(\d{1,2})\D+(\d{2})(?:\D+(\d{2}))?\b", f"{hh:02d}:{mm:02d}:{ss:02d}", s, count=1)
    dt = dateparser.parse(s, languages=["id","en"])
    if not dt:
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
            dow = (DOW_RE.search(s).group(0).title() if DOW_RE.search(s) else "Fri")
            mon = (MONTH_RE.search(s).group(0).title() if MONTH_RE.search(s) else "Aug")
            day = re.search(r"\b\d{1,2}\b", s).group(0) if re.search(r"\b\d{1,2}\b", s) else "02"
            y   = re.search(r"\b20\d{2}\b", s)
            y   = y.group(0) if y else "2024"
            return f"{dow} {mon} {int(day):02d} {y} {hh:02d}:{mm:02d}:{ss:02d} GMT+0700 (Waktu Indochina)"
        return _norm_spaces(s)
    if not dt.tzinfo:
        dt = dt.replace(tzinfo=timezone(timedelta(hours=7)))
    dow = dt.strftime("%a"); mon = dt.strftime("%b"); day = dt.strftime("%d")
    y = dt.strftime("%Y"); hms = dt.strftime("%H:%M:%S")
    off = dt.utcoffset().total_seconds(); sign = "+" if off>=0 else "-"
    off = abs(int(off)); hh_off = off//3600; mm_off=(off%3600)//60
    return f"{dow} {mon} {day} {y} {hms} GMT{sign}{hh_off:02d}{mm_off:02d} (Waktu Indochina)"

# ========= Extract fields =========
def _extract_fields(full_text: str) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    lines = full_text.splitlines()

    for i, raw_ln in enumerate(lines):
        if not raw_ln.strip(): continue
        ln = _fix_chars(raw_ln); ln_up = ln.upper()

        # No Polisi
        if POLI_LBL.search(ln_up):
            part = ln_up.split(":",1)[1] if ":" in ln_up else ln_up
            lookahead = " ".join([part] + [lines[j].upper() for j in range(i+1, min(i+3,len(lines)))])
            cand = _parse_plate(lookahead) or _parse_plate("\n".join(lines).upper())
            if cand: fields["license_plate"] = cand
            continue

        # Nilai Mutu
        if MUTU_LBL.search(ln_up):
            m = GRADE_RE.search(ln_up)
            if m:
                fields["grade_letter"] = m.group(1).upper()
                fields["grade_code"]   = m.group(2).upper().replace("O","0")
                fields["grade"]        = fields["grade_letter"]
            continue

        # No SPTA
        if SPTA_LBL.search(ln_up):
            part = ln_up.split(":",1)[1] if ":" in ln_up else ln_up
            part = part.replace("O","0")
            m = re.search(r"\b\d{6,}\b", part)
            if m: fields["spta"] = m.group(0)
            continue

        # Nama Blok
        if NBLOK_LBL.search(ln_up):
            part = ln.split(":",1)[1] if ":" in ln else ln
            fields["block_name"] = _clean_block_name(part)
            continue

        # Kode Blok
        if KBLOK_LBL.search(ln_up):
            part = ln.split(":",1)[1] if ":" in ln else ln
            fields["block_code"] = _parse_block_code(part, "\n".join(lines))
            continue

        # Timestamp
        if DOW_RE.search(ln):
            fields["timestamp_raw"] = _canon_timestamp(ln)
            continue

    # global fallback: when license_plate is still empty, scan entire block
    if not fields.get("license_plate"):
        cand = _parse_plate("\n".join(lines).upper())
        if cand: fields["license_plate"] = cand

    # timestamp fallback: get from last line containing day name
    if not fields.get("timestamp_raw"):
        for ln in reversed(lines):
            if DOW_RE.search(ln):
                fields["timestamp_raw"] = _canon_timestamp(ln)
                break

    return fields

def _canonical_text(fields: Dict[str, Any]) -> str:
    lp = fields.get("license_plate","-")
    gm = f"{fields['grade_letter']} / {fields['grade_code']}" if fields.get("grade_letter") and fields.get("grade_code") else "-"
    sp = fields.get("spta","-")
    nb = fields.get("block_name","-")
    kb = fields.get("block_code","-")
    ts = fields.get("timestamp_raw","Tanggal: -")
    return "\n".join([
        f"No Polisi: {lp}",
        f"Nilai Mutu: {gm}",
        f"No SPTA: {sp}",
        f"Nama Blok: {nb}",
        f"Kode Blok: {kb}",
        ts,
    ])

# ========= Public API =========
def read_overlay_fields(image_bytes: bytes) -> Tuple[Dict[str, Any], str]:
    arr = np.frombuffer(image_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError("Invalid image bytes")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    roi = _find_overlay_roi(gray)
    variants = _prep_variants(roi)
    full_text = _ocr_all(variants)
    fields = _extract_fields(full_text)
    return fields, _canonical_text(fields)
