from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, Query
from sqlalchemy import or_

from app.api.deps import get_current_user, require_admin
from app.core.security import hash_password
from app.db.models import User
from app.db.session import SessionLocal
from app.schemas.schemas import UserCreate, UserOut, UserUpdate
from app.utils.http import error_response, ok_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/users", tags=["users"])


@router.get("/me")
async def me(user: User = Depends(get_current_user)):
    """
    Return the authenticated user's profile.
    Note: get_current_user may return a JSONResponse on auth errors,
    so we keep the isinstance(User) guard.
    """
    try:
        if not isinstance(user, User):
            return user  # passthrough JSONResponse from dependency

        return ok_response(
            data=UserOut.from_orm(user).dict(),
            message="User data retrieved successfully",
        )
    except Exception as e:
        logger.error("Failed to retrieve user data: %s", e)
        return error_response(
            "USER_DATA_ERROR",
            "Failed to retrieve user data",
            status_code=500,
            description=f"Failed to retrieve user data: {str(e)}",
        )


@router.get("/", dependencies=[Depends(require_admin)])
def list_users(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=10, ge=1, le=100),
    src: Optional[str] = Query(default=None),
):
    """
    Admin: List users with basic pagination and optional search over name/email.
    """
    db = SessionLocal()
    try:
        offset = (page - 1) * limit
        q = db.query(User)

        if src:
            pattern = f"%{src.lower()}%"
            q = q.filter(or_(User.name.ilike(pattern), User.email.ilike(pattern)))

        total_count = q.count()
        users = q.offset(offset).limit(limit).all()

        total_pages = (total_count + limit - 1) // limit
        has_next = page < total_pages
        has_prev = page > 1

        return ok_response(
            data={
                "users": [UserOut.from_orm(u).dict() for u in users],
                "pagination": {
                    "page": page,
                    "limit": limit,
                    "total": total_count,
                    "total_pages": total_pages,
                    "has_next": has_next,
                    "has_prev": has_prev,
                },
            },
            message="Users list retrieved successfully",
        )
    except Exception as e:
        logger.error("Failed to retrieve users list: %s", e)
        return error_response(
            "USERS_LIST_ERROR",
            "Failed to retrieve users list",
            status_code=500,
            description=f"Failed to retrieve users list: {str(e)}",
        )
    finally:
        db.close()


@router.post("/", dependencies=[Depends(require_admin)])
def create_user(payload: UserCreate):
    """
    Admin: Create a new user (default role=user, active).
    """
    db = SessionLocal()
    try:
        exists = db.query(User).filter(User.email == payload.email.lower()).first()
        if exists:
            return error_response("EMAIL_EXISTS", "Email already registered", status_code=400)

        user = User(
            email=payload.email.lower(),
            password_hash=hash_password(payload.password),
            name=payload.name,
            role="user",
            is_active=True,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        return ok_response(
            data=UserOut.from_orm(user).dict(),
            message="User created successfully",
            status_code=201,
        )
    except Exception as e:
        db.rollback()
        logger.error("Failed to create user: %s", e)
        return error_response(
            "USER_CREATE_ERROR",
            "Failed to create user",
            status_code=500,
            description=f"Failed to create user: {str(e)}",
        )
    finally:
        db.close()


@router.get("/{user_id}", dependencies=[Depends(require_admin)])
def get_user(user_id: str):
    """
    Admin: Get a single user by id.
    """
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        return ok_response(
            data=UserOut.from_orm(user).dict(),
            message="User data retrieved successfully",
        )
    except Exception as e:
        logger.error("Failed to retrieve user data: %s", e)
        return error_response(
            "USER_GET_ERROR",
            "Failed to retrieve user data",
            status_code=500,
            description=f"Failed to retrieve user data: {str(e)}",
        )
    finally:
        db.close()


@router.patch("/{user_id}", dependencies=[Depends(require_admin)])
def update_user(user_id: str, payload: UserUpdate):
    """
    Admin: Patch mutable fields; hash password if provided.
    """
    db = SessionLocal()
    try:
        existing = db.query(User).filter(User.id == user_id).first()
        if not existing:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        values = {}
        if payload.name is not None:
            values["name"] = payload.name
        if payload.role is not None:
            values["role"] = payload.role
        if payload.is_active is not None:
            values["is_active"] = payload.is_active
        if payload.password:
            values["password_hash"] = hash_password(payload.password)

        if values:
            db.query(User).filter(User.id == user_id).update(values)
            db.commit()

        user = db.query(User).filter(User.id == user_id).first()

        return ok_response(
            data=UserOut.from_orm(user).dict(),
            message="User updated successfully",
        )
    except Exception as e:
        logger.error("Failed to update user: %s", e)
        db.rollback()
        return error_response(
            "USER_UPDATE_ERROR",
            "Failed to update user",
            status_code=500,
            description=f"Failed to update user: {str(e)}",
        )
    finally:
        db.close()


@router.delete("/{user_id}", dependencies=[Depends(require_admin)])
def delete_user(user_id: str):
    """
    Admin: Delete user by id.
    """
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        db.query(User).filter(User.id == user_id).delete()
        db.commit()

        return ok_response(data={"status": "deleted"}, message="User deleted successfully")
    except Exception as e:
        logger.error("Failed to delete user: %s", e)
        db.rollback()
        return error_response(
            "USER_DELETE_ERROR",
            "Failed to delete user",
            status_code=500,
            description=f"Failed to delete user: {str(e)}",
        )
    finally:
        db.close()
