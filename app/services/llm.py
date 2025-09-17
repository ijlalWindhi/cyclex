from __future__ import annotations

from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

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
