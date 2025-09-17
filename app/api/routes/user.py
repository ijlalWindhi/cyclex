from fastapi import APIRouter, Depends
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import select, update, delete
from app.db.session import get_db
from app.db.models import User
from app.schemas.schemas import UserOut, UserCreate, UserUpdate
from app.core.security import hash_password
from app.api.deps import get_current_user, require_admin

router = APIRouter(prefix="/users", tags=["users"])

@router.get("/me")
async def me(user: User = Depends(get_current_user)):
    try:
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": UserOut.from_orm(user).dict(),
                "message": "User data retrieved successfully"
            })
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve user data",
                "error": {
                    "code": "USER_DATA_ERROR",
                    "message": f"Failed to retrieve user data: {str(e)}"
                }
            }
        )

@router.get("/", dependencies=[Depends(require_admin)])
async def list_users(
    page: int = 1, 
    limit: int = 10,
    src: str = None,
    db: Session = Depends(get_db)
):
    try:
        if page < 1:
            page = 1
        if limit < 1:
            limit = 10
        if limit > 100:
            limit = 100
        offset = (page - 1) * limit
        query = select(User)

        if src:
            search_term = f"%{src.lower()}%"
            query = query.where(
                (User.name.ilike(search_term)) | 
                (User.email.ilike(search_term))
            )
        total_count = db.execute(query).scalars().all()
        total = len(total_count)        
        users = db.execute(
            query.offset(offset).limit(limit)
        ).scalars().all()
        
        total_pages = (total + limit - 1) // limit
        has_next = page < total_pages
        has_prev = page > 1
        
        return JSONResponse(
            status_code=200,
            content=jsonable_encoder({
                "success": True,
                "data": [UserOut.from_orm(user).dict() for user in users],
                "meta": {
                    "pagination": {
                        "page": page,
                        "limit": limit,
                        "total": total,
                        "total_pages": total_pages,
                        "has_next": has_next,
                        "has_prev": has_prev
                    }
                },
                "message": "Users list retrieved successfully"
            })
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve users list",
                "error": {
                    "code": "USERS_LIST_ERROR",
                    "message": f"Failed to retrieve users list: {str(e)}"
                }
            }
        )

@router.post("/", dependencies=[Depends(require_admin)])
async def create_user(payload: UserCreate, db: Session = Depends(get_db)):
    try:
        exists = db.execute(select(User).where(User.email == payload.email.lower())).scalar_one_or_none()
        if exists:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "message": "Email already registered",
                    "error": {
                        "code": "EMAIL_EXISTS",
                        "message": "Email already registered"
                    }
                }
            )
        
        user = User(
            email=payload.email.lower(),
            password_hash=hash_password(payload.password),
            name=payload.name,
            role="user",
            is_active=True
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        
        return JSONResponse(
            status_code=201,
            content={
                "success": True,
                "data": UserOut.from_orm(user).dict(),
                "message": "User created successfully"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to create user",
                "error": {
                    "code": "USER_CREATE_ERROR",
                    "message": f"Failed to create user: {str(e)}"
                }
            }
        )

@router.get("/{user_id}", dependencies=[Depends(require_admin)])
async def get_user(user_id: str, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if not user:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "User not found",
                    "error": {
                        "code": "USER_NOT_FOUND",
                        "message": "User not found"
                    }
                }
            )
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": UserOut.from_orm(user).dict(),
                "message": "User data retrieved successfully"
            }
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to retrieve user data",
                "error": {
                    "code": "USER_GET_ERROR",
                    "message": f"Failed to retrieve user data: {str(e)}"
                }
            }
        )

@router.patch("/{user_id}", dependencies=[Depends(require_admin)])
async def update_user(user_id: str, payload: UserUpdate, db: Session = Depends(get_db)):
    try:
        # Check if user exists first
        existing_user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if not existing_user:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "User not found",
                    "error": {
                        "code": "USER_NOT_FOUND",
                        "message": "User not found"
                    }
                }
            )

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
            db.execute(update(User).where(User.id == user_id).values(**values))
            db.commit()
        
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": UserOut.from_orm(user).dict(),
                "message": "User updated successfully"
            }
        )
    except Exception as e:
        print(e)
        db.rollback()
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to update user",
                "error": {
                    "code": "USER_UPDATE_ERROR",
                    "message": f"Failed to update user: {str(e)}"
                }
            }
        )

@router.delete("/{user_id}", dependencies=[Depends(require_admin)])
async def delete_user(user_id: str, db: Session = Depends(get_db)):
    try:
        # Check if user exists first
        user = db.execute(select(User).where(User.id == user_id)).scalar_one_or_none()
        if not user:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "message": "User not found",
                    "error": {
                        "code": "USER_NOT_FOUND",
                        "message": "User not found"
                    }
                }
            )
        
        db.execute(delete(User).where(User.id == user_id))
        db.commit()
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {"status": "deleted"},
                "message": "User deleted successfully"
            }
        )
    except Exception as e:
        print(e)
        db.rollback()
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to delete user",
                "error": {
                    "code": "USER_DELETE_ERROR",
                    "message": f"Failed to delete user: {str(e)}"
                }
            }
        )