import re
from typing import Dict, Any, List
import dateparser

# consistent label token
LABELS = {
    "No Polisi": r"(?i)no\s*pol(i|1)si",
    "Nilai Mutu": r"(?i)nilai\s*mutu",
    "No SPTA": r"(?i)no\s*spta",
    "Nama Blok": r"(?i)nama\s*blok",
    "Kode Blok": r"(?i)kode\s*blok",
}

PLATE_PAT = re.compile(r"\b[A-Z]{1,2}\s?\d{3,4}\s?[A-Z]{1,3}\b")
GRADE_PAT = re.compile(r"\b([ABC])\s*/\s*(MT[0-9O]{2})\b", re.I)
DIGITS_PAT = re.compile(r"\d+")

def _cleanup_value(v: str) -> str:
    v = v.strip(":- ").strip()
    # change O to 0 if in numeric context
    v = re.sub(r"(?<=MT)[Oo]", "0", v)
    v = re.sub(r"(?<=\d)[lI](?=\d)", "1", v)
    v = re.sub(r"[ ]{2,}", " ", v)
    return v

def parse_from_lines(lines: List[str]) -> Dict[str, Any]:
    """
    Take only 6 fields from the overlay row.
    Strategy:
    - Look for rows containing a specific label (regex is tolerant of spaces/typos).
    - Take the right side after ':' if present, then clean it.
    - For complex values, run a custom regex (plate/grade/date).
    """
    fields: Dict[str, Any] = {}
    for ln in lines:
        ln_norm = ln.replace(";",":").replace("—","-")
        # 1) No Polisi
        if re.search(LABELS["No Polisi"], ln_norm):
            rhs = ln_norm.split(":",1)[1] if ":" in ln_norm else ln_norm
            rhs = _cleanup_value(rhs)
            m = PLATE_PAT.search(rhs.replace(" ",""))
            if m:
                raw = m.group(0)
                raw = raw.replace(" ","")
                prefix = re.match(r"^[A-Z]{1,2}", raw).group(0)
                digits = re.search(r"\d{3,4}", raw).group(0)
                suffix = raw[len(prefix)+len(digits):]
                rhs = f"{prefix} {digits} {suffix}" if suffix else f"{prefix} {digits}"
            fields["license_plate"] = rhs
            continue

        # 2) Nilai Mutu
        if re.search(LABELS["Nilai Mutu"], ln_norm):
            rhs = ln_norm.split(":",1)[1] if ":" in ln_norm else ln_norm
            rhs = _cleanup_value(rhs)
            m = GRADE_PAT.search(rhs)
            if m:
                letter = m.group(1).upper()
                code = m.group(2).upper().replace("O","0")
                fields["grade_letter"] = letter
                fields["grade_code"] = code
                fields["grade"] = letter
            continue

        # 3) No SPTA
        if re.search(LABELS["No SPTA"], ln_norm):
            rhs = ln_norm.split(":",1)[1] if ":" in ln_norm else ln_norm
            digits = "".join(DIGITS_PAT.findall(rhs))
            if digits:
                fields["spta"] = digits
            continue

        # 4) Nama Blok
        if re.search(LABELS["Nama Blok"], ln_norm):
            rhs = ln_norm.split(":",1)[1] if ":" in ln_norm else ln_norm
            fields["block_name"] = _cleanup_value(rhs)
            continue

        # 5) Kode Blok
        if re.search(LABELS["Kode Blok"], ln_norm):
            rhs = ln_norm.split(":",1)[1] if ":" in ln_norm else ln_norm
            rhs = rhs.replace("IIG","II HG").replace("IHK","I HG")
            fields["block_code"] = _cleanup_value(rhs)
            continue

        # 6) Timestamp
        if re.search(r"(?i)\b(mon|tue|wed|thu|fri|sat|sun)\b", ln_norm):
            ts = ln_norm.strip()
            fields["timestamp_raw"] = ts
            dt = dateparser.parse(ts, languages=["id","en"])
            fields["timestamp_iso"] = dt.isoformat() if dt else None

    return fields

def canonical_text(fields: Dict[str, Any]) -> str:
    out = []
    out.append(f"No Polisi: {fields.get('license_plate','-')}")
    if fields.get("grade_letter") and fields.get("grade_code"):
        out.append(f"Nilai Mutu: {fields['grade_letter']} / {fields['grade_code']}")
    else:
        out.append("Nilai Mutu: -")
    out.append(f"No SPTA: {fields.get('spta','-')}")
    out.append(f"Nama Blok: {fields.get('block_name','-')}")
    out.append(f"Kode Blok: {fields.get('block_code','-')}")
    out.append(fields.get("timestamp_raw","Tanggal: -"))
    return "\n".join(out)
