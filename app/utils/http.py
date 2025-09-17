from __future__ import annotations

from typing import Any, Mapping, Optional
from fastapi.responses import JSONResponse
from fastapi.encoders import jsonable_encoder

def ok_response(
    data: Any = None,
    message: str = "OK",
    status_code: int = 200
) -> JSONResponse:
    """
    Default success response
    { success: True, data: ..., message: "..." }
    """
    content = {
        "success": True,
        "data": data if data is None else jsonable_encoder(data),
        "message": message,
    }
    return JSONResponse(status_code=status_code, content=jsonable_encoder(content))

def error_response(
    code: str,
    message: str,
    status_code: int = 400,
    extra: Optional[Mapping[str, Any]] = None,
) -> JSONResponse:
    """
    Default error response
    { success: False, message: "...", error: { code: "...", message: "...", ...extra } }
    """
    err = {"code": code, "message": message}
    if extra:
        err.update({k: jsonable_encoder(v) for k, v in extra.items()})

    content = {
        "success": False,
        "message": message,
        "error": err,
    }
    return JSONResponse(status_code=status_code, content=jsonable_encoder(content))
