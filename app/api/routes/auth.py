from __future__ import annotations

from fastapi import APIRouter

from app.db.session import SessionLocal
from app.db.models import User
from app.schemas.schemas import *
from app.core.security import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_token,
)
from app.services.otp import create_and_send_otp, verify_otp
from app.core.config import get_settings
from app.utils.http import ok_response, error_response
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter(prefix="/auth", tags=["auth"])


# -------------------------
# Helpers (small, non-breaking)
# -------------------------

def _normalize_email(email: str) -> str:
    """Lowercase & strip spaces to normalize email comparisons/storage."""
    return (email or "").strip().lower()


def _get_user_by_email(db: SessionLocal, email: str) -> User | None:
    """Fetch user by normalized email."""
    return db.query(User).filter(User.email == _normalize_email(email)).first()


# -------------------------
# Routes
# -------------------------

@router.post("/register")
def register(payload: UserCreate):
    """
    Purpose: Create a new user (role=user, active, not verified).
    Behavior: 409-like error when email already exists (kept 400 for compatibility).
    """
    db = SessionLocal()
    try:
        if _get_user_by_email(db, payload.email):
            return error_response("EMAIL_EXISTS", "Email already registered", status_code=400)

        user = User(
            email=_normalize_email(payload.email),
            password_hash=hash_password(payload.password),
            name=payload.name,
            role="user",
            is_active=True,
            is_verified=False,
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        return ok_response(
            data=UserOut.from_orm(user).dict(),
            message="User registered successfully",
            status_code=201,
        )
    except Exception as e:
        db.rollback()
        logger.error("Failed to register user: %s", e)
        return error_response(
            "REGISTRATION_ERROR",
            "Failed to register user",
            status_code=500,
            description=f"Failed to register user: {str(e)}",
        )
    finally:
        db.close()


@router.post("/login")
async def login(data: LoginIn):
    """
    Purpose: Verify credentials, then send OTP for login.
    Returns: {status: "otp_sent"} on success.
    """
    db = SessionLocal()
    try:
        user = _get_user_by_email(db, data.email)
        if not user or not verify_password(data.password, user.password_hash):
            return error_response("INVALID_CREDENTIALS", "Invalid credentials", status_code=401)

        if not user.is_active:
            return error_response("USER_DISABLED", "User account is disabled", status_code=403)

        try:
            await create_and_send_otp(db, user, purpose="login")
            db.commit()
        except ValueError as e:
            db.rollback()
            return error_response(
                "OTP_LIMIT_EXCEEDED",
                "OTP limit exceeded",
                status_code=429,
                description=str(e),
            )

        return ok_response(data={"status": "otp_sent"}, message="OTP sent successfully")
    except Exception as e:
        db.rollback()
        logger.error("Failed to process login: %s", e)
        return error_response(
            "LOGIN_ERROR",
            "Failed to process login",
            status_code=500,
            description=f"Failed to process login: {str(e)}",
        )
    finally:
        db.close()


@router.post("/verify-otp")
async def verify_otp_login(data: OTPVerifyIn):
    """
    Purpose: Verify OTP for login and issue token pair.
    """
    db = SessionLocal()
    try:
        user = _get_user_by_email(db, data.email)
        if not user:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        ok = await verify_otp(db, user, data.code, purpose=data.purpose)
        if not ok:
            db.commit()  # commit fail_count increment if any
            return error_response("INVALID_OTP", "Invalid or expired OTP", status_code=401)

        if not user.is_verified:
            db.query(User).filter(User.id == user.id).update({"is_verified": True})
        db.commit()

        token_pair = TokenPair(
            access_token=create_access_token(user.id),
            refresh_token=create_refresh_token(user.id),
        )

        return ok_response(data=token_pair.dict(), message="OTP verified successfully")
    except Exception as e:
        db.rollback()
        logger.error("Failed to verify OTP: %s", e)
        return error_response(
            "OTP_VERIFICATION_ERROR",
            "Failed to verify OTP",
            status_code=500,
            description=f"Failed to verify OTP: {str(e)}",
        )
    finally:
        db.close()


@router.post("/resend-otp")
async def resend_otp(data: ResendOTPIn):
    """
    Purpose: Resend OTP for a given purpose (e.g., login, reset_password).
    """
    db = SessionLocal()
    try:
        user = _get_user_by_email(db, data.email)
        if not user:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        try:
            await create_and_send_otp(db, user, purpose=data.purpose)
            db.commit()
        except ValueError as e:
            db.rollback()
            return error_response(
                "OTP_LIMIT_EXCEEDED",
                "OTP limit exceeded",
                status_code=429,
                description=str(e),
            )

        return ok_response(data={"status": "sent"}, message="OTP resent successfully")
    except Exception as e:
        db.rollback()
        logger.error("Failed to resend OTP: %s", e)
        return error_response(
            "RESEND_OTP_ERROR",
            "Failed to resend OTP",
            status_code=500,
            description=f"Failed to resend OTP: {str(e)}",
        )
    finally:
        db.close()


@router.post("/forgot-password")
async def forgot_password(data: ForgotPasswordIn):
    """
    Purpose: Start password reset flow by sending an OTP if the email exists.
    Always returns a generic success to avoid account enumeration.
    """
    db = SessionLocal()
    try:
        user = _get_user_by_email(db, data.email)
        if not user:
            # Same response regardless of existence
            return ok_response(data={"status": "sent"}, message="If email exists, OTP has been sent")

        try:
            await create_and_send_otp(db, user, purpose="reset_password")
            db.commit()
        except ValueError:
            db.rollback()
            # Still return generic success (anti-enumeration)
            return ok_response(data={"status": "sent"}, message="If email exists, OTP has been sent")

        return ok_response(data={"status": "sent"}, message="If email exists, OTP has been sent")
    except Exception as e:
        db.rollback()
        logger.error("Failed to process forgot password request: %s", e)
        return error_response(
            "FORGOT_PASSWORD_ERROR",
            "Failed to process forgot password request",
            status_code=500,
            description=f"Failed to process forgot password request: {str(e)}",
        )
    finally:
        db.close()


@router.post("/reset-password")
async def reset_password(data: ResetPasswordIn):
    """
    Purpose: Verify OTP and set a new password.
    """
    db = SessionLocal()
    try:
        user = _get_user_by_email(db, data.email)
        if not user:
            return error_response("USER_NOT_FOUND", "User not found", status_code=404)

        ok = await verify_otp(db, user, data.code, purpose="reset_password")
        if not ok:
            db.commit()  # commit fail_count increment if any
            return error_response("INVALID_OTP", "Invalid or expired OTP", status_code=401)

        user.password_hash = hash_password(data.new_password)
        db.add(user)
        db.commit()

        return ok_response(data={"status": "password_updated"}, message="Password updated successfully")
    except Exception as e:
        db.rollback()
        logger.error("Failed to reset password: %s", e)
        return error_response(
            "RESET_PASSWORD_ERROR",
            "Failed to reset password",
            status_code=500,
            description=f"Failed to reset password: {str(e)}",
        )
    finally:
        db.close()


@router.post("/refresh")
def refresh_token(refresh_token: str):
    """
    Purpose: Exchange a valid refresh token for a new access token.
    Behavior: Keeps the incoming refresh token; returns a new access token.
    """
    try:
        payload = decode_token(refresh_token, required_scope="refresh")
        uid = payload.get("sub")
        if not uid:
            raise ValueError("Invalid token subject")

        token_pair = TokenPair(
            access_token=create_access_token(uid),
            refresh_token=refresh_token,  # keep original refresh
        )

        return ok_response(data=token_pair.dict(), message="Token refreshed successfully")
    except Exception as e:
        logger.error("Invalid refresh token: %s", e)
        return error_response(
            "INVALID_REFRESH_TOKEN",
            "Invalid refresh token",
            status_code=401,
            description=f"Invalid refresh token: {str(e)}",
        )
