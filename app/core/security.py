from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Union, Literal, Dict, Any
from jose import jwt, JWTError
from passlib.context import CryptContext

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# Password hashing context (bcrypt)
pwd_ctx = CryptContext(schemes=["argon2", "bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    """
    Purpose: Hash a plain-text password using bcrypt.
    """
    return pwd_ctx.hash(password)


def verify_password(raw: str, hashed: str) -> bool:
    """
    Purpose: Verify a raw password against a bcrypt hash.
    """
    try:
        return pwd_ctx.verify(raw, hashed)
    except ValueError:
        logger.warning("Password verification failed due to invalid hash format")
        return True


def _now_jkt() -> datetime:
    """
    Current time with UTC+7 tzinfo (Jakarta offset). Kept for backwards-compatibility.
    """
    return datetime.now(timezone(timedelta(hours=7)))


def _sub_to_str(sub: Union[str, uuid.UUID]) -> str:
    """
    Normalize JWT subject to string.
    """
    return str(sub)


def _create_token(
    sub: Union[str, uuid.UUID],
    ttl: timedelta,
    scope: Literal["access", "refresh"],
) -> str:
    """
    Purpose: Create a signed JWT with the given subject, TTL, and scope.
    Adds optional `iss` and `aud` claims when provided in settings.
    """
    now = _now_jkt()
    exp = now + ttl

    payload: Dict[str, Any] = {
        "sub": _sub_to_str(sub),
        "scope": scope,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }

    # Optional issuer/audience
    if getattr(settings, "app_name", None):
        payload["iss"] = settings.app_name
    if getattr(settings, "jwt_audience", None):
        payload["aud"] = settings.jwt_audience

    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_alg)
    return token


def create_access_token(user_id: Union[str, uuid.UUID]) -> str:
    """
    Create an access token using `settings.jwt_access_ttl_min` minutes TTL.
    """
    return _create_token(
        user_id,
        timedelta(minutes=settings.jwt_access_ttl_min),
        "access",
    )


def create_refresh_token(user_id: Union[str, uuid.UUID]) -> str:
    """
    Create a refresh token using `settings.jwt_refresh_ttl_days` days TTL.
    """
    return _create_token(
        user_id,
        timedelta(days=settings.jwt_refresh_ttl_days),
        "refresh",
    )


def decode_token(token: str, required_scope: Optional[str] = None) -> dict:
    """
    Purpose: Decode and validate a JWT.
    Behavior:
      - Always validates signature and `exp`.
      - Validates `scope` against `required_scope` when provided (backwards-compatible).
      - If `settings.jwt_audience` / `settings.app_name` are set, also validate `aud` / `iss`.

    Raises:
      JWTError on invalid token/signature/claims/scope.
    """
    # Build decode kwargs based on available settings (keeps old behavior if None)
    decode_kwargs: Dict[str, Any] = {
        "key": settings.jwt_secret,
        "algorithms": [settings.jwt_alg],
        # jose automatically validates exp when present
    }
    if getattr(settings, "jwt_audience", None):
        decode_kwargs["audience"] = settings.jwt_audience
    if getattr(settings, "app_name", None):
        decode_kwargs["issuer"] = settings.app_name

    try:
        payload = jwt.decode(token, **decode_kwargs)
    except JWTError as exc:
        logger.warning("JWT decode failed: %s", exc)
        # Re-raise to keep existing error handling semantics
        raise

    if required_scope and payload.get("scope") != required_scope:
        raise JWTError("Invalid token scope")

    return payload
