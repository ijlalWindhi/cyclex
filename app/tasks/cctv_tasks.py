from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Dict, Optional
from celery.schedules import crontab
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from psycopg.errors import Error as PsycopgError

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.db import models

from app.services.storage import list_objects, get_object_bytes_with_meta
from app.services.vectorstore import search_image_from_bytes, _embed_image_from_bytes
from app.services.llm import explain_grade, judge_is_sugarcane, choose_grade
from app.utils.grading import criteria_for, GRADE_LABELS
from app.tasks.celery_app import celery_app
from app.utils.classify import decide_classification
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# ---- Celery beat: daily ingest schedule
celery_app.conf.beat_schedule = {
    "ingest-cctv-daily-1am": {
        "task": "app.tasks.cctv_tasks.scan_cctv_and_enqueue",
        "schedule": crontab(minute=0, hour=1),
        "args": (),
    },
}

CCTV_BUCKET = getattr(settings, "cctv_bucket", settings.minio_bucket)
CCTV_PREFIX = getattr(settings, "cctv_prefix", "cctv/")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _is_image_key(key: str) -> bool:
    """Return True if object key has an image-like extension."""
    return key.lower().endswith(IMAGE_EXTS)


@contextmanager
def _db_session():
    """
    Context-managed SQLAlchemy session with commit/rollback semantics.
    Note: uses synchronous SessionLocal (intended for worker context).
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _save_processed(
    status: str,
    object_name: str,
    *,
    etag: Optional[str] = None,
    content_type: Optional[str] = None,
    size: Optional[int] = None,
    error: Optional[str] = None,
    report_id: Optional[str] = None,
) -> None:
    """
    Insert ProcessedFile record once per object (idempotent by bucket+object_name).
    """
    with _db_session() as db:
        exists_q = (
            db.query(models.ProcessedFile.id)
            .filter(
                models.ProcessedFile.bucket == CCTV_BUCKET,
                models.ProcessedFile.object_name == object_name,
            )
            .first()
        )
        if exists_q:
            return
        pf = models.ProcessedFile(
            source="cctv",
            bucket=CCTV_BUCKET,
            object_name=object_name,
            etag=etag,
            content_type=content_type,
            size=size,
            status=status,
            error_message=error,
            report_id=report_id,
        )
        db.add(pf)


def _run_async(coro_func, *args, **kwargs):
    """
    Run an async coroutine from a Celery worker (which is sync).
    Tries asyncio.run; if a loop is already running, creates a new loop temporarily.
    Safe for: judge_is_sugarcane / choose_grade / explain_grade.
    """
    try:
        return asyncio.run(coro_func(*args, **kwargs))
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(coro_func(*args, **kwargs))
        finally:
            asyncio.set_event_loop(None)
            loop.close()


@celery_app.task(
    name="app.tasks.cctv_tasks.scan_cctv_and_enqueue",
    bind=True,
    max_retries=5,
    autoretry_for=(OperationalError, PsycopgError),
    retry_backoff=True,
    retry_jitter=True,
)
def scan_cctv_and_enqueue(self, limit: int = 500) -> Dict[str, int]:
    """
    Scan MinIO for CCTV images under the configured prefix and enqueue classification tasks.
    Returns:
      { "enqueued": int, "checked": int }
    """
    logger.info("[CCTV:SCAN] bucket=%s prefix=%s", CCTV_BUCKET, CCTV_PREFIX)
    objects = list_objects(CCTV_BUCKET, CCTV_PREFIX, limit=limit)
    enqueued = 0

    with _db_session() as db:
        for key, meta in objects:
            if not _is_image_key(key):
                continue
            exists_q = (
                db.query(models.ProcessedFile.id)
                .filter(
                    models.ProcessedFile.bucket == CCTV_BUCKET,
                    models.ProcessedFile.object_name == key,
                )
                .first()
            )
            if exists_q:
                continue
            classify_cctv_object.delay(key)
            enqueued += 1

    logger.info("[CCTV:SCAN] enqueued=%d checked=%d", enqueued, len(objects))
    return {"enqueued": enqueued, "checked": len(objects)}


@celery_app.task(
    name="app.tasks.cctv_tasks.classify_cctv_object",
    bind=True,
    max_retries=5,
    autoretry_for=(OperationalError, PsycopgError),
    retry_backoff=True,
    retry_jitter=True,
)
def classify_cctv_object(self, object_name: str) -> Dict[str, object]:
    """
    End-to-end classification for one CCTV object:
      1) Fetch bytes & metadata
      2) Sanity-check embedding shape (expects CLIP 512-d)
      3) Vector search for neighbors
      4) Decide classification (thresholds)
      5) If not classified → LLM gate (is it sugarcane?)
      6) If classified but no grade → ask LLM to choose grade
      7) Optional neighbor-based explanation
      8) Persist Report + ProcessedFile
    """
    top_k = 5
    require_min_score = 0.90
    require_min_confidence = 0.50

    # 1) Fetch bytes + meta
    try:
        b, meta = get_object_bytes_with_meta(CCTV_BUCKET, object_name)
        content_type = (meta.get("content_type") or "image/jpeg")
        etag = meta.get("etag")
        size = meta.get("size")
        filename = object_name.split("/")[-1]
    except Exception as e:
        _save_processed("failed", object_name, error=f"get_object_bytes: {e}")
        logger.exception("[CCTV:CLASSIFY] get_object_bytes failed: %s", e)
        return {"status": "failed", "error": str(e)}

    # 2) Embed sanity check (expect CLIP 512-d when FastEmbed is available)
    vec = _embed_image_from_bytes(b)
    if tuple(getattr(vec, "shape", ())) != (512,):
        msg = f"Embedder returned dimensions {getattr(vec, 'shape', None)}"
        _save_processed(
            "failed",
            object_name,
            etag=etag,
            content_type=content_type,
            size=size,
            error=msg,
        )
        return {"status": "failed", "error": msg}

    # 3) Vector search
    hits = search_image_from_bytes(b, top_k=top_k)

    # 4) Vector-based decision
    info = decide_classification(
        hits,
        require_min_score=require_min_score,
        require_min_confidence=require_min_confidence,
    )

    classified = bool(info["classified"])
    letter = info["letter"]
    confidence = float(info["confidence"] or 0.0)
    by_grade = info["by_grade"] or {}
    top1_score = float(info["top1_score"] or 0.0)
    criteria_list = info["criteria_list"] or []
    cmap = info["cmap"] or {}
    meta_grade = info.get("meta") or {"label": None, "meaning": None}
    explanation: Optional[str] = None

    # 5) LLM gate: ask if it's sugarcane when vector decision says "not classified"
    if not classified:
        try:
            verdict = _run_async(judge_is_sugarcane, b, content_type or "image/jpeg")
        except Exception as e:
            logger.warning("LLM gate failed, skip: %s", e)
            verdict = None

        if verdict is not None:
            is_cane, llm_reason = verdict
            if is_cane:
                classified = True
                logger.info("LLM gate: classified as sugarcane (no grade). reason=%s", llm_reason)

    # 6) Already sugarcane but no grade → ask LLM to choose grade
    if classified and not letter:
        try:
            choose = _run_async(choose_grade, b, content_type or "image/jpeg")
        except Exception:
            choose = None

        if choose:
            letter, llm_reason = choose
            # keep consistent with SOP table
            criteria_list = criteria_for(letter)
            cmap = {c["label"]: c["value"] for c in criteria_list}
            meta_grade = GRADE_LABELS.get(letter, {"label": f"Grade {letter}", "meaning": ""})
            if not explanation:
                explanation = llm_reason

    # 7) Optional explanation based on neighbors (only if grade is known)
    if classified and letter:
        try:
            explanation = _run_async(explain_grade, letter, hits)
        except Exception:
            pass

    # 8) Persist Report and ProcessedFile trail
    report_id: Optional[str] = None
    try:
        # Insert report
        with _db_session() as db:
            report = models.Report(
                bucket=CCTV_BUCKET,
                object_name=object_name,
                filename=filename,
                content_type=content_type,
                size=size,
                grade=letter if (classified and letter) else None,
                pol=cmap.get("Pol % (Sukrosa)") if (classified and letter) else None,
                brix=cmap.get("Brix %") if (classified and letter) else None,
                sugar_yield=cmap.get("Rendemen Gula") if (classified and letter) else None,
                fiber=cmap.get("Serat") if (classified and letter) else None,
                freshness=cmap.get("Kesegaran") if (classified and letter) else None,
                cleanliness=cmap.get("Kebersihan") if (classified and letter) else None,
                maturity=cmap.get("Kematangan") if (classified and letter) else None,
                sugarcane_stalk=cmap.get("Batang") if (classified and letter) else None,
                classified=bool(classified),
                llm_explanation=explanation if (classified and letter and explanation) else None,
            )
            db.add(report)

        # Fetch back the latest report id for this object (same as original flow)
        with _db_session() as db:
            last = (
                db.query(models.Report)
                .filter(
                    models.Report.object_name == object_name,
                    models.Report.bucket == CCTV_BUCKET,
                )
                .order_by(models.Report.created_at.desc())
                .first()
            )
            report_id = str(last.id) if last else None

        _save_processed(
            "done",
            object_name,
            etag=etag,
            content_type=content_type,
            size=size,
            report_id=report_id,
        )
    except (OperationalError, PsycopgError):
        raise
    except SQLAlchemyError as e:
        logger.exception("[CCTV:CLASSIFY] DB save failed: %s", e)
        _save_processed(
            "failed",
            object_name,
            etag=etag,
            content_type=content_type,
            size=size,
            error=str(e),
        )
        raise

    return {
        "status": "ok",
        "report_id": report_id,
        "classified": classified,
        "grade": letter,
        "confidence": round(confidence, 4) if (classified and letter) else None,
        "top1_score": round(top1_score, 4) if hits else None,
        "scores_by_grade": {k: round(v, 4) for k, v in by_grade.items()} if (classified and letter) else {},
        "reason": None if classified else info["reason"],
    }
