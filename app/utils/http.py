from __future__ import annotations

from typing import Any, Mapping, Optional, Dict
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

from app.utils.logger import get_logger

logger = get_logger(__name__)


def ok_response(
    data: Any = None,
    message: str = "OK",
    status_code: int = 200,
    pagination: Optional[Dict[str, Any]] = None,
) -> JSONResponse:
    """
    Purpose: Produce a standard success response.
    Shape:
      {
        "success": True,
        "data": ...,
        "message": "..."
      }
    Notes:
      - `data` is encoded via jsonable_encoder.
    """
    content: Dict[str, Any] = {
        "success": True,
        "data": jsonable_encoder(data) if data is not None else None,
        "message": message,
        "pagination": pagination,
    }
    # Single encoding pass for the whole payload
    return JSONResponse(status_code=status_code, content=jsonable_encoder(content))


def error_response(
    code: str,
    message: str,
    status_code: int = 400,
    description: Optional[str] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> JSONResponse:
    """
    Purpose: Produce a standard error response.
    Shape:
      {
        "success": False,
        "message": "...",           # user-facing message
        "error": {
          "code": "...",            # machine-readable error code
          "message": "...",         # detailed description (defaults to `message`)
          ...extra                  # optional structured metadata
        }
      }
    """
    err: Dict[str, Any] = {
        "code": code,
        "message": description or message,
    }
    if extra:
        # Ensure extra values are JSON-serializable
        err.update({k: jsonable_encoder(v) for k, v in extra.items()})

    content: Dict[str, Any] = {
        "success": False,
        "message": message,
        "error": err,
    }

    # Log the error in a structured manner (avoid re-encoding here)
    logger.error("Error response emitted", extra={"error_content": content})

    return JSONResponse(status_code=status_code, content=jsonable_encoder(content))
