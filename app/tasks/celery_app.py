from __future__ import annotations

from celery import Celery
from app.core.config import get_settings

settings = get_settings()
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
    task_time_limit=360,
    task_soft_time_limit=300,
    timezone="Asia/Jakarta",
    enable_utc=False,
    imports=("app.tasks.ocr_tasks", "app.tasks.cctv_tasks"),
)

celery_app.conf.task_routes = {
    "app.tasks.ocr_tasks.process_job": {"queue": "ocr"},
    "app.tasks.cctv_tasks.scan_cctv_and_enqueue": {"queue": "cctv"},
    "app.tasks.cctv_tasks.classify_cctv_object": {"queue": "cctv"},
}
