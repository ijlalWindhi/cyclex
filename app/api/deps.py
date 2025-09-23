from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import decode_token
from app.db.models import User
from app.db.session import get_db

bearer = HTTPBearer(auto_error=False)


async def get_current_user(
    cred: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """
    Purpose: Extract and validate the current user from a Bearer token.
    Behavior:
      - Requires a valid access token (scope='access').
      - Ensures the user exists and is active.
    Raises:
      HTTPException(401/403) with consistent error body.
    """
    if not cred:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "message": "Not authenticated",
                "error": {"code": "NOT_AUTHENTICATED", "message": "Not authenticated"},
            },
        )

    # Validate token & scope
    try:
        payload = decode_token(cred.credentials, required_scope="access")
        user_id = payload.get("sub")
        if not user_id:
            raise ValueError("missing sub")
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "message": "Invalid token",
                "error": {"code": "INVALID_TOKEN", "message": "Invalid token"},
            },
        )

    # Fetch user
    user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if not user or not getattr(user, "is_active", False):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "success": False,
                "message": "Inactive user",
                "error": {"code": "INACTIVE_USER", "message": "Inactive user"},
            },
        )

    return user


async def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    """
    Purpose: Ensure the current user has admin role.
    Raises:
      HTTPException(403) if the user is not an admin.
    """
    if getattr(user, "role", None) != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "success": False,
                "message": "Admin only",
                "error": {"code": "ADMIN_ONLY", "message": "Admin only"},
            },
        )
    return user
