from __future__ import annotations
import logging, os

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s"

def setup_logging(level: str | int | None = None) -> None:
    """
    Idempotent: safe to call multiple times. Also synchronizes the uvicorn logger.
    """
    if getattr(setup_logging, "_configured", False):
        return

    log_level = level or os.getenv("LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=log_level,
        format=_DEFAULT_FORMAT
    )

    root_handlers = logging.getLogger().handlers
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = root_handlers
        lg.setLevel(log_level)
        lg.propagate = True

    setup_logging._configured = True  # flag internal

def get_logger(name: str = "app") -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)
