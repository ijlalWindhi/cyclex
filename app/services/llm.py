from __future__ import annotations

from typing import List, Optional, Tuple, Dict
import json
import re
from base64 import b64encode
import httpx
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from hashlib import sha256

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

_VISION_CACHE: Dict[str, dict] = {}

# -------------------------
# Internal helpers
# -------------------------

def _make_llm() -> Optional[ChatOpenAI]:
    """
    Prepare a LangChain ChatOpenAI client for OpenRouter (OpenAI-compatible).
    Returns None if no API key is configured.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        logger.warning("OpenRouter API key not found; LLM is disabled.")
        return None

    try:
        return ChatOpenAI(
            model=settings.openrouter_model,
            api_key=api_key,
            base_url=settings.openrouter_base_url,
            default_headers={
                "HTTP-Referer": settings.openrouter_site_url,
                "X-Title": settings.openrouter_app_name,
            },
            temperature=0.2,
            timeout=30.0,
            max_retries=1,
            max_tokens=160,
        )
    except Exception as exc:
        logger.exception("Failed to initialize ChatOpenAI: %s", exc)
        return None


def _get_base_url() -> str:
    """Resolve OpenRouter base URL with a safe default."""
    return settings.openrouter_base_url or "https://openrouter.ai/api/v1"


def _get_vision_model() -> str:
    """Resolve default vision model (keep compatibility with existing behavior)."""
    return settings.openrouter_vision_model or "google/gemini-2.0-flash-001"


def _build_openrouter_headers() -> Optional[Dict[str, str]]:
    """
    Build common OpenRouter headers. Returns None if API key is missing.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        logger.warning("OpenRouter API key not found; vision endpoints are disabled.")
        return None

    headers: Dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        headers["X-Title"] = settings.openrouter_app_name
    return headers


def _image_bytes_to_data_url(image_bytes: bytes, content_type: Optional[str]) -> str:
    """Convert raw image bytes to a data URL for OpenRouter vision messages."""
    ct = content_type or "image/jpeg"
    return f"data:{ct};base64,{b64encode(image_bytes).decode()}"


def _extract_text_from_content(content) -> str:
    """
    OpenRouter may return message.content as str or list of segments.
    Normalize into a plain string.
    """
    if isinstance(content, list):
        return "".join((c.get("text", "") for c in content if isinstance(c, dict))).strip()
    if isinstance(content, str):
        return content.strip()
    return ""


def _strip_json_fences(s: str) -> str:
    """
    Remove common markdown fences and leading 'json' language tags.
    """
    s = s.strip().strip("`")
    s = s.replace("json\n", "").replace("\n", " ").strip()
    return s


def _extract_json_object(s: str) -> Optional[str]:
    """
    Try to extract a JSON object substring from a text blob.
    """
    s = _strip_json_fences(s)
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    return (m.group(0) if m else s) or None


async def _vision_chatcall(
    system_prompt: str,
    user_prompt: str,
    image_data_url: str,
    temperature: float = 0.0,
    max_tokens: int = 220,
    timeout_s: float = 35.0,
) -> Optional[dict]:
    """
    Call OpenRouter /chat/completions with a vision model and return parsed JSON (dict).
    Returns None on HTTP errors, empty content, or JSON parsing failures.
    """
    headers = _build_openrouter_headers()
    if not headers:
        return None

    payload = {
        "model": _get_vision_model(),
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    url = f"{_get_base_url()}/chat/completions"

    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            resp = await client.post(url, headers=headers, json=payload)

        if resp.status_code >= 400:
            logger.error("OpenRouter HTTP %s: %s", resp.status_code, resp.text[:500])
            return None

        data = resp.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        text = _extract_text_from_content(content)
        if not text:
            logger.warning("OpenRouter response contained empty content.")
            return None

        raw_json = _extract_json_object(text)
        if not raw_json:
            logger.error("Failed to locate JSON object in response: %s", text[:200])
            return None

        try:
            return json.loads(raw_json)
        except Exception as exc:
            logger.error("JSON parse error: %s | raw: %s", exc, raw_json[:200])
            return None

    except httpx.RequestError as exc:
        logger.error("OpenRouter request error: %s", exc)
        return None
    except Exception as exc:
        logger.exception("Unexpected error during OpenRouter call: %s", exc)
        return None


def _hash_bytes(b: bytes) -> str:
    return sha256(b).hexdigest()

# -------------------------
# Public APIs
# -------------------------

async def judge_and_grade(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Dict[str, object]]:
    """
    SINGLE CALL:
      - Decide whether the image is sugarcane
      - If sugarcane, determine grade {A|B|C} (conservative when in doubt)
    Return (dict) with keys:
      {
        "is_sugarcane": bool,
        "reason": str,                # reason for is_sugarcane
        "grade_letter": "A|B|C"|"",   # "" if not sugarcane / uncertain
        "grade_reason": str           # reason for grade, "" if none
      }
    """
    try:
        key = _hash_bytes(image_bytes) + "|" + (content_type or "image/jpeg")
        if key in _VISION_CACHE:
            return _VISION_CACHE[key]

        data_url = _image_bytes_to_data_url(image_bytes, content_type)

        system_prompt = (
            "You are a strict auditor and grader for sugarcane (tebu). "
            "First, decide if the image primarily shows sugarcane plants/stalks/leaves/field/harvest. "
            "If and only if it is sugarcane, choose a single grade_letter from {A,B,C} "
            "based on visual cues (stalk thickness/straightness, cleanliness, maturity). "
            "If uncertain about grade, choose the most conservative lower grade. "
            'Output STRICT JSON ONLY with keys: '
            '{"is_sugarcane":true|false,'
            '"reason":"...",'
            '"grade_letter":"A"|"B"|"C"|"",'
            '"grade_reason":"..."} '
            "Use empty string for grade_letter and grade_reason when not sugarcane."
        )
        user_prompt = (
            "Evaluate the provided image. Respond ONLY valid JSON with exactly the keys described. "
            "Language for reasons: Indonesian (singkat, teknis)."
        )

        js = await _vision_chatcall(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_data_url=data_url,
            temperature=0.0,
            max_tokens=220,
            timeout_s=35.0,
        )
        if js is None:
            return None

        out = {
            "is_sugarcane": bool(js.get("is_sugarcane")),
            "reason": str(js.get("reason") or "").strip(),
            "grade_letter": str(js.get("grade_letter") or "").strip().upper(),
            "grade_reason": str(js.get("grade_reason") or "").strip(),
        }
        if out["grade_letter"] not in {"A", "B", "C"}:
            out["grade_letter"] = ""

        _VISION_CACHE[key] = out
        return out
    except Exception as exc:
        logger.exception("judge_and_grade failed: %s", exc)
        return None


async def explain_grade(letter: str, neighbors: List[dict]) -> Optional[str]:
    """
    Purpose: Provide a short explanation (max ~3 sentences) why the image
    is classified as Grade {letter}, based on top-3 nearest neighbors.
    Returns None if LLM is not configured or on error.
    """
    llm = _make_llm()
    if llm is None:
        return None

    # summarize top-3 neighbors for the prompt (keep existing fields/shape)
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
        "You are a sugarcane quality control assistant. Provide a concise explanation (maximum 3 sentences) "
        f"explaining why this image is classified as Grade {letter} "
        "based on its visual similarity to archived reference samples.\n\n"
        f"Top nearest neighbors from database:\n{tops}\n\n"
        "Focus on the specific visual characteristics and quality indicators that led to this grade classification. "
        "Be technical and precise in your analysis."
        "\nAnswer in Indonesian."
    )

    messages = [
        SystemMessage(content="You are an expert in sugarcane quality assessment. Provide concise, technical, and accurate explanations based on visual analysis and similarity matching."),
        HumanMessage(content=prompt),
    ]

    try:
        resp = await llm.ainvoke(messages)
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        return content
    except Exception as exc:
        logger.exception("explain_grade failed: %s", exc)
        return None


async def judge_is_sugarcane(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Tuple[bool, Optional[str]]]:
    """
    Purpose: Strict binary decision whether an image primarily shows sugarcane.
    Returns:
      (True, reason)   -> sugarcane
      (False, reason)  -> not sugarcane
      None             -> LLM not available or error
    """
    try:
        res = await judge_and_grade(image_bytes, content_type)
        if res is None:
            return None
        return (bool(res["is_sugarcane"]), res.get("reason") or "")
    except Exception as exc:
        logger.exception("judge_is_sugarcane failed: %s", exc)
        return None


async def choose_grade(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Tuple[str, str]]:
    """
    Purpose: Choose a discrete grade_letter in {A, B, C} for a sugarcane image.
    Note: Criteria are enforced by prompt; server-side SOP_TABLE will provide
    the actual business rules. Returns ("A"|"B"|"C", reason) or None on failure.
    """
    try:
        res = await judge_and_grade(image_bytes, content_type)
        if res is None:
            return None
        letter = res.get("grade_letter") or ""
        if letter in {"A", "B", "C"}:
            return (letter, res.get("grade_reason") or res.get("reason") or "")
        return None
    except Exception as exc:
        logger.exception("choose_grade failed: %s", exc)
        return None


async def extract_overlay_fields(
    image_bytes: bytes,
    content_type: str = "image/jpeg",
) -> Optional[Dict[str, str]]:
    """
    Purpose: Extract overlay fields from weighbridge photo (black panel).
    Always returns the same keys as the OCR pipeline; missing values are "".

    Keys:
      - license_plate
      - grade_letter
      - grade_code
      - grade            (duplicate of grade_letter)
      - spta
      - block_name
      - block_code
      - timestamp_raw
    """
    try:
        data_url = _image_bytes_to_data_url(image_bytes, content_type)

        system_prompt = (
            "You are an OCR post-processing assistant for a fixed overlay "
            "(black panel) on sugarcane weighbridge photos. "
            "Extract ONLY these fields and normalize them. "
            "If a field is missing, return an empty string."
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

        js = await _vision_chatcall(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_data_url=data_url,
            temperature=0.0,
            max_tokens=220,
            timeout_s=35.0,
        )
        if js is None:
            return None

        out = {
            "license_plate": str(js.get("license_plate") or "").upper().strip(),
            "grade_letter": (str(js.get("grade_letter") or "").upper().strip()[:1] if js.get("grade_letter") else ""),
            "grade_code": str(js.get("grade_code") or "").upper().replace("O", "0").strip(),
            "grade": "",
            "spta": re.sub(r"[^0-9]", "", str(js.get("spta") or "")),
            "block_name": str(js.get("block_name") or "").strip(),
            "block_code": str(js.get("block_code") or "").upper().replace("|", "/").replace("—", "-").replace("–", "-").strip(),
            "timestamp_raw": str(js.get("timestamp_raw") or "").strip(),
        }
        if out["grade_letter"] in {"A", "B", "C"}:
            out["grade"] = out["grade_letter"]

        return out
    except Exception as exc:
        logger.exception("extract_overlay_fields failed: %s", exc)
        return None
