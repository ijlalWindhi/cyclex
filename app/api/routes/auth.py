from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import select, update
from app.db.session import get_db
from app.db.models import User
from app.schemas.schemas import *
from app.core.security import hash_password, verify_password, create_access_token, create_refresh_token, decode_token
from app.services.otp import create_and_send_otp, verify_otp
from app.core.config import get_settings

settings = get_settings()

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/register")
async def register(payload: UserCreate, db: Session = Depends(get_db)):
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
            is_active=True,
            is_verified=False,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        return JSONResponse(
            status_code=201,
            content={
                "success": True,
                "data": UserOut.from_orm(user).dict(),
                "message": "User registered successfully"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to register user",
                "error": {
                    "code": "REGISTRATION_ERROR",
                    "message": f"Failed to register user: {str(e)}"
                }
            }
        )

@router.post("/login")
async def login(data: LoginIn, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.email == data.email.lower())).scalar_one_or_none()
        if not user or not verify_password(data.password, user.password_hash):
            return JSONResponse(
                status_code=401,
                content={
                "success": False,
                "message": "Invalid credentials",
                "error": {
                    "code": "INVALID_CREDENTIALS",
                    "message": "Invalid credentials"
                }
            })
        
        if not user.is_active:
            return JSONResponse(
                status_code=403,
                content={
                    "success": False,
                    "message": "User account is disabled",
                    "error": {
                        "code": "USER_DISABLED",
                        "message": "User disabled"
                    }
            })

        try:
            await create_and_send_otp(db, user, purpose="login")
            db.commit()
        except ValueError as e:
            db.rollback()
            return JSONResponse(
                status_code=429,
                content={
                "success": False,
                "message": "OTP limit exceeded",
                "error": {
                    "code": "OTP_LIMIT_EXCEEDED",
                    "message": str(e)
                }
            })
        
        return JSONResponse(
            status_code=200,
            content={
            "success": True,
            "data": {"status": "otp_sent"},
            "message": "OTP sent successfully"
        })
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
            "success": False,
            "message": "Failed to process login",
            "error": {
                "code": "LOGIN_ERROR",
                "message": f"Failed to process login: {str(e)}"
            }
        })

@router.post("/verify-otp")
async def verify_otp_login(data: OTPVerifyIn, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.email == data.email.lower())).scalar_one_or_none()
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

        ok = await verify_otp(db, user, data.code, purpose=data.purpose)
        if not ok:
            db.commit()
            return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "message": "Invalid or expired OTP",
                    "error": {
                        "code": "INVALID_OTP",
                        "message": "Invalid or expired OTP"
                    }
                }
            )

        if not user.is_verified:
            db.execute(update(User).where(User.id == user.id).values(is_verified=True))
        db.commit()

        token_pair = TokenPair(
            access_token=create_access_token(user.id),
            refresh_token=create_refresh_token(user.id),
        )

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": token_pair.dict(),
                "message": "OTP verified successfully"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
            "success": False,
            "message": "Failed to verify OTP",
            "error": {
                "code": "OTP_VERIFICATION_ERROR",
                "message": f"Failed to verify OTP: {str(e)}"
            }
        })

@router.post("/resend-otp")
async def resend_otp(data: ResendOTPIn, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.email == data.email.lower())).scalar_one_or_none()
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
            })
        
        try:
            await create_and_send_otp(db, user, purpose=data.purpose)
            db.commit()
        except ValueError as e:
            db.rollback()
            return JSONResponse(
                status_code=429,
                content={
                "success": False,
                "message": "OTP limit exceeded",
                "error": {
                    "code": "OTP_LIMIT_EXCEEDED",
                    "message": str(e)
                }
            })

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {"status": "sent"},
                "message": "OTP resent successfully"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to resend OTP",
                "error": {
                    "code": "RESEND_OTP_ERROR",
                    "message": f"Failed to resend OTP: {str(e)}"
                }
            }
        )

@router.post("/forgot-password")
async def forgot_password(data: ForgotPasswordIn, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.email == data.email.lower())).scalar_one_or_none()
        if not user:
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "data": {"status": "sent"},
                    "message": "If email exists, OTP has been sent"
                }
            )

        try:
            await create_and_send_otp(db, user, purpose="reset_password")
            db.commit()
        except ValueError:
            db.rollback()
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "data": {"status": "sent"},
                    "message": "If email exists, OTP has been sent"
                }
            )

        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {"status": "sent"},
                "message": "If email exists, OTP has been sent"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to process forgot password request",
                "error": {
                    "code": "FORGOT_PASSWORD_ERROR",
                    "message": f"Failed to process forgot password request: {str(e)}"
                }
            }
        )

@router.post("/reset-password")
async def reset_password(data: ResetPasswordIn, db: Session = Depends(get_db)):
    try:
        user = db.execute(select(User).where(User.email == data.email.lower())).scalar_one_or_none()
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

        ok = await verify_otp(db, user, data.code, purpose="reset_password")
        if not ok:
            db.commit()
            return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "message": "Invalid or expired OTP",
                    "error": {
                        "code": "INVALID_OTP",
                        "message": "Invalid or expired OTP"
                    }
                }
            )

        user.password_hash = hash_password(data.new_password)
        db.add(user)
        db.commit()
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": {"status": "password_updated"},
                "message": "Password updated successfully"
            }
        )
    except Exception as e:
        db.rollback()
        print(e)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Failed to reset password",
                "error": {
                    "code": "RESET_PASSWORD_ERROR",
                    "message": f"Failed to reset password: {str(e)}"
                }
            }
        )

@router.post("/refresh")
async def refresh_token(refresh_token: str):
    try:
        payload = decode_token(refresh_token)
        if payload.get("scope") != "refresh":
            return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "message": "Invalid refresh token scope",
                    "error": {
                        "code": "INVALID_TOKEN_SCOPE",
                        "message": "Invalid refresh token scope"
                    }
                }
            )
        uid = payload["sub"]
        
        token_pair = TokenPair(access_token=create_access_token(uid), refresh_token=refresh_token)
        
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "data": token_pair.dict(),
                "message": "Token refreshed successfully"
            }
        )
    except Exception as e:
        print(e)
        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Invalid refresh token",
                "error": {
                    "code": "INVALID_REFRESH_TOKEN",
                    "message": f"Invalid refresh token: {str(e)}"
                }
            }
        )