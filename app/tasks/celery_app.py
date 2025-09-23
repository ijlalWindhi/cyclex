from __future__ import annotations

from celery import Celery

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Celery application bootstrap
# -----------------------------------------------------------------------------
# Purpose:
#   - Central Celery instance used by all workers and beat scheduler.
#   - Configuration uses app settings; JSON-only serialization for safety.
#   - Timezone pinned to Asia/Jakarta; UTC disabled.
#
# Notes:
#   - Imports are explicit to ensure task registration on worker startup.
#   - `task_acks_late=True` + `worker_prefetch_multiplier=1` for fair dispatch.
#   - `task_time_limit`/`task_soft_time_limit` kept as in original.
# -----------------------------------------------------------------------------

celery_app = Celery("sgn")

celery_app.conf.update(
    broker_url=settings.celery_broker,
    result_backend=settings.celery_backend,
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    task_time_limit=360,         # hard limit
    task_soft_time_limit=300,    # soft limit for graceful cancellation
    timezone="Asia/Jakarta",
    enable_utc=False,
    imports=("app.tasks.ocr_tasks", "app.tasks.cctv_tasks"),
)

# Explicit routing rules (queues)
celery_app.conf.task_routes = {
    "app.tasks.ocr_tasks.process_job": {"queue": "ocr"},
    "app.tasks.cctv_tasks.scan_cctv_and_enqueue": {"queue": "cctv"},
    "app.tasks.cctv_tasks.classify_cctv_object": {"queue": "cctv"},
}

# Minimal init log (useful in container logs to confirm config at runtime)
logger.info(
    "Celery configured: broker=%s backend=%s tz=%s imports=%s",
    settings.celery_broker,
    settings.celery_backend,
    "Asia/Jakarta",
    "app.tasks.ocr_tasks, app.tasks.cctv_tasks",
)
