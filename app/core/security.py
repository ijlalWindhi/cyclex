import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Union, Literal
from jose import jwt, JWTError
from passlib.context import CryptContext
from app.core.config import get_settings
settings = get_settings()

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")

def hash_password(password: str) -> str:
    return pwd_ctx.hash(password)

def verify_password(raw: str, hashed: str) -> bool:
    return pwd_ctx.verify(raw, hashed)

def _utcnow() -> datetime:
    return datetime.now(timezone(timedelta(hours=7)))

def _sub_to_str(sub: Union[str, uuid.UUID]) -> str:
    if isinstance(sub, uuid.UUID):
        return str(sub)
    return str(sub)

def _create_token(
    sub: Union[str, uuid.UUID],
    ttl: timedelta,
    scope: Literal["access", "refresh"],
) -> str:
    now = _utcnow()
    exp = now + ttl

    payload = {
        "sub": _sub_to_str(sub),
        "scope": scope,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }

    if getattr(settings, "app_name", None):
        payload["iss"] = settings.app_name
    if getattr(settings, "jwt_audience", None):
        payload["aud"] = settings.jwt_audience

    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_alg)

def create_access_token(user_id: Union[str, uuid.UUID]) -> str:
    return _create_token(
        user_id,
        timedelta(minutes=settings.jwt_access_ttl_min),
        "access",
    )

def create_refresh_token(user_id: Union[str, uuid.UUID]) -> str:
    return _create_token(
        user_id,
        timedelta(days=settings.jwt_refresh_ttl_days),
        "refresh",
    )

def decode_token(token: str, required_scope: Optional[str] = None) -> dict:
    payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_alg])
    if required_scope and payload.get("scope") != required_scope:
        raise JWTError("Invalid token scope")
    return payload
