from __future__ import annotations

import logging
import os
from typing import Union

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)s | %(name)s:%(lineno)d | %(message)s"


def _coerce_level(level: Union[str, int, None]) -> int:
    """
    Coerce a level given as int/string/env into a logging level int.
    Accepts: "INFO", "20", 20, None (defaults to INFO).
    """
    if level is None:
        level = os.getenv("LOG_LEVEL", "INFO")

    if isinstance(level, int):
        return level

    if isinstance(level, str):
        s = level.strip().upper()
        # numeric string
        if s.isdigit():
            try:
                return int(s)
            except ValueError:
                pass
        # named level
        if hasattr(logging, s):
            val = getattr(logging, s)
            if isinstance(val, int):
                return val

    # fallback
    return logging.INFO


def setup_logging(level: Union[str, int, None] = None, fmt: str | None = None) -> None:
    """
    Idempotent setup of root logging and sync of uvicorn loggers.
    Safe to call multiple times.

    Args:
      level: logging level name/int (e.g., "INFO", 20). Defaults to env LOG_LEVEL or INFO.
      fmt: log format string. Defaults to _DEFAULT_FORMAT.
    """
    if getattr(setup_logging, "_configured", False):
        return

    log_level = _coerce_level(level)
    log_format = fmt or os.getenv("LOG_FORMAT", _DEFAULT_FORMAT)

    # Prevent duplicate handlers if something configured basicConfig already.
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(level=log_level, format=log_format)
    else:
        root_logger.setLevel(log_level)
        for h in root_logger.handlers:
            # only adjust format if not set
            if getattr(h, "setFormatter", None) and not getattr(h.formatter, "_from_app", False):
                formatter = logging.Formatter(log_format)
                # mark so we don't override again
                setattr(formatter, "_from_app", True)
                h.setFormatter(formatter)

    # Mirror root handlers & level to uvicorn family
    root_handlers = logging.getLogger().handlers
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers = root_handlers
        lg.setLevel(log_level)
        lg.propagate = True

    setup_logging._configured = True  # type: ignore[attr-defined]


def get_logger(name: str = "app") -> logging.Logger:
    """
    Get a namespaced logger after ensuring global setup.
    """
    setup_logging()
    return logging.getLogger(name)
