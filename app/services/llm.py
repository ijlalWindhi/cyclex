from __future__ import annotations

from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI
from base64 import b64encode
import json, re, httpx
from typing import Optional, Tuple, Dict, Any

from app.core.config import get_settings

settings = get_settings()

def _make_llm() -> Optional[ChatOpenAI]:
    """
    Prepare LLM OpenRouter (OpenAI-compatible) via LangChain.
    Return None if API key is not available.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        return None
    base_url = settings.openrouter_base_url
    model = settings.openrouter_model
    site_url = settings.openrouter_site_url
    app_title = settings.openrouter_app_name

    # ChatOpenAI (langchain-openai)
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        default_headers={
            "HTTP-Referer": site_url,
            "X-Title": app_title,
        },
        temperature=0.2,
        timeout=30.0,
        max_retries=1,
        max_tokens=160,
    )
    return llm

async def explain_grade(letter: str, neighbors: List[dict]) -> Optional[str]:
    """
    Get explanation based on top 3 neighbors only.
    Return None if LLM is not configured.
    """
    llm = _make_llm()
    if llm is None:
        return None

    # resume top 3 neighbors for prompt
    tops = [
        {
            "score": round(float(n.get("score", 0.0)), 4),
            "grade": (n.get("payload") or {}).get("grade"),
            "file_id": (n.get("payload") or {}).get("file_id"),
            "block_name": (n.get("payload") or {}).get("block_name"),
        }
        for n in neighbors[:3]
    ]

    prompt = (
        "Anda adalah asisten QC tebu. Jelaskan singkat (maksimal 3 kalimat) "
        f"mengapa gambar diklasifikasikan sebagai Grade {letter} "
        "berdasarkan kemiripan visual dengan arsip."
        f"\nTetangga teratas: {tops}"
        "\nJawab dalam bahasa Indonesia."
    )

    messages = [
        SystemMessage(content="Jawab ringkas, teknis, dan akurat."),
        HumanMessage(content=prompt),
    ]

    try:
        # LangChain async call
        resp = await llm.ainvoke(messages)
        return resp.content if isinstance(resp.content, str) else str(resp.content)
    except Exception:
        return None

async def judge_is_sugarcane(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Tuple[bool, Optional[str]]]:
    """
    Putuskan apakah gambar adalah tebu
    Return:
      (True, reason)  -> tebu
      (False, reason) -> bukan tebu
      None            -> LLM tidak tersedia / error
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        return None

    base_url = settings.openrouter_base_url or "https://openrouter.ai/api/v1"
    model = (
        settings.openrouter_vision_model or "google/gemini-2.0-flash-001"
    )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    site_url = settings.openrouter_site_url
    app_title = settings.openrouter_app_name
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_title:
        headers["X-Title"] = app_title

    data_url = f"data:{content_type or 'image/jpeg'};base64,{b64encode(image_bytes).decode()}"

    system_prompt = (
        "You are a strict binary image auditor for sugarcane (tebu). "
        "Decide if the image primarily shows sugarcane plants/stalks/leaves/field/harvest. "
        "Reply ONLY valid JSON: {\"is_sugarcane\": true|false, \"reason\": \"short\"}."
    )
    user_prompt = (
        "Determine if this image is sugarcane or not. "
        "Answer strictly in JSON: {\"is_sugarcane\": true|false, \"reason\": \"...\"}."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]

    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 120}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            text = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
        else:
            text = content or ""

        if not text.strip():
            return None

        text = text.strip().strip("`").replace("json\n", "").strip()
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        raw_json = m.group(0) if m else text

        parsed = json.loads(raw_json)
        return (bool(parsed.get("is_sugarcane")), parsed.get("reason"))
    except Exception:
        return None

async def choose_grade(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Tuple[str, str]]:
    """
    Pilih grade_letter ∈ {A,B,C} untuk gambar tebu.
    Tidak meminta kriteria ke LLM; kriteria akan diisi dari SOP_TABLE di server.
    Return:
      ("A"|"B"|"C", reason) atau None bila gagal.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        return None

    base_url = settings.openrouter_base_url or "https://openrouter.ai/api/v1"
    # Model vision gratis & stabil:
    model = settings.openrouter_vision_model or "google/gemini-2.0-flash-001"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        headers["X-Title"] = settings.openrouter_app_name

    data_url = f"data:{content_type or 'image/jpeg'};base64,{b64encode(image_bytes).decode()}"

    # Instruksi ringkas & keras agar hanya A/B/C
    system_prompt = (
        "You are a sugarcane (tebu) grading assistant. "
        "Based on visual cues (stalk thickness/straightness, cleanliness, maturity signs), "
        "choose a single grade_letter from {A,B,C}. "
        "If uncertain, choose the most conservative lower grade. "
        "Output strict JSON only: {\"grade_letter\":\"A|B|C\",\"reason\":\"short\"}."
    )
    user_prompt = (
        "Select grade_letter for this sugarcane image. "
        "Respond strictly in JSON: {\"grade_letter\":\"A|B|C\",\"reason\":\"...\"}."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 120}

    try:
        async with httpx.AsyncClient(timeout=35) as client:
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            text = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
        else:
            text = content or ""
        if not text.strip():
            return None

        text = text.strip().strip("`").replace("json\n", "").strip()
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        raw = m.group(0) if m else text
        js = json.loads(raw)

        letter = str(js.get("grade_letter", "")).strip().upper()
        reason = js.get("reason")
        if letter in ("A", "B", "C"):
            return (letter, reason or "")
        return None
    except Exception:
        return None
    
async def extract_overlay_fields(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Dict[str, str]]:
    """
    Ekstrak field overlay dari gambar via OpenRouter (model vision gratis).
    Mengembalikan dict dengan key yang SELALU sama dengan pipeline OCR:
      - license_plate
      - grade_letter
      - grade_code
      - grade            (duplikasi grade_letter)
      - spta
      - block_name
      - block_code
      - timestamp_raw
    Nilai yang tidak ditemukan: "" (string kosong).
    Return None jika LLM tidak tersedia / error HTTP.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        return None

    base_url = settings.openrouter_base_url or "https://openrouter.ai/api/v1"
    # Model vision gratis & multimodal yang stabil untuk /chat/completions
    model = settings.openrouter_vision_model or "google/gemini-2.0-flash-001"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        headers["X-Title"] = settings.openrouter_app_name

    data_url = f"data:{content_type or 'image/jpeg'};base64,{b64encode(image_bytes).decode()}"

    system_prompt = (
        "You are an OCR post-processing assistant for a fixed overlay (black panel) on sugarcane weighbridge photos. "
        "Extract ONLY these fields and normalize them. If a field is missing, return an empty string."
    )
    user_prompt = (
        "Fields to extract as strict JSON keys (strings only):\n"
        "- license_plate: Indonesian plate format like 'B 1234 ABC' (letters-upper, spaces normalized)\n"
        "- grade_letter: one of A, B, C (single letter)\n"
        "- grade_code: e.g., 'MT02' (MT + two digits, use '0' not 'O')\n"
        "- grade: duplicate of grade_letter\n"
        "- spta: numeric SPTA id (6+ digits), digits only\n"
        "- block_name: cleaned text for block name\n"
        "- block_code: like '12345678 / TSS-II HG' (or similar); keep roman II/III etc.\n"
        "- timestamp_raw: a single human-readable timestamp line you see on the panel\n\n"
        "Return STRICT JSON ONLY with exactly those keys. Do not include explanations."
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 220,
    }

    try:
        async with httpx.AsyncClient(timeout=35) as client:
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code >= 400:
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")

        if isinstance(content, list):
            text = "".join([c.get("text", "") for c in content if isinstance(c, dict)])
        else:
            text = content or ""
        if not text.strip():
            return None

        text = text.strip().strip("`").replace("json\n", "").replace("\n", " ").strip()
        m = re.search(r"\{.*\}", text)
        raw = m.group(0) if m else text
        js = json.loads(raw)

        out = {
            "license_plate": str(js.get("license_plate") or "").upper().strip(),
            "grade_letter":  (str(js.get("grade_letter") or "").upper().strip()[:1] if js.get("grade_letter") else ""),
            "grade_code":    str(js.get("grade_code") or "").upper().replace("O","0").strip(),
            "grade":         "",
            "spta":          re.sub(r"[^0-9]","", str(js.get("spta") or "")),
            "block_name":    str(js.get("block_name") or "").strip(),
            "block_code":    str(js.get("block_code") or "").upper().replace("|","/").replace("—","-").replace("–","-").strip(),
            "timestamp_raw": str(js.get("timestamp_raw") or "").strip(),
        }
        if out["grade_letter"] in ("A","B","C"):
            out["grade"] = out["grade_letter"]
        return out
    except Exception:
        return None