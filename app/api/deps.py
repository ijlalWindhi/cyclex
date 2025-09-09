from fastapi import Depends, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from sqlalchemy import select
from app.core.security import decode_token
from app.db.session import get_db
from app.db.models import User

bearer = HTTPBearer(auto_error=False)

async def get_current_user(
    cred: HTTPAuthorizationCredentials = Depends(bearer),
    db: Session = Depends(get_db),
) -> User:
    if not cred:
        return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "message": "Not authenticated",
                    "error": {
                        "code": "NOT_AUTHENTICATED",
                        "message": "Not authenticated"
                    }
                }
            )
    try:
        payload = decode_token(cred.credentials)
        if payload.get("scope") != "access":
            raise ValueError("invalid scope")
        user_id = payload.get("sub")
    except Exception:
        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Invalid token",
                "error": {
                    "code": "INVALID_TOKEN",
                    "message": "Invalid token"
                }
            }
        )

    user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
    if not user or not user.is_active:
        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Inactive user",
                "error": {
                    "code": "INACTIVE_USER",
                    "message": "Inactive user"
                }
            }
        )
    return user

async def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "message": "Admin only",
                "error": {
                    "code": "ADMIN_ONLY",
                    "message": "Admin only"
                }
            }
        )
    return user
