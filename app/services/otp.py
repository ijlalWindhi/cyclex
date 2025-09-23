from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional, Union
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.db.models import User, UserOTP
from app.core.security import hash_password, verify_password
from app.core.config import get_settings
from app.services.emailer import send_email
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


def _gen_otp(n: int) -> str:
    """
    Generate a numeric OTP of length n using cryptographically secure randomness.
    """
    return "".join(secrets.choice("0123456789") for _ in range(n))


def _utcnow() -> datetime:
    """
    Return current app time (configured as UTC+7).
    Note: name kept for compatibility although timezone is +7.
    """
    return datetime.now(timezone(timedelta(hours=7)))


# ---------------- internal helpers (support sync & async sessions) ----------------

async def _get_last_otp(
    db: Union[AsyncSession, Session],
    user_id,
    purpose: str,
) -> Optional[UserOTP]:
    if isinstance(db, AsyncSession):
        stmt = (
            select(UserOTP)
            .where(UserOTP.user_id == user_id, UserOTP.purpose == purpose)
            .order_by(UserOTP.created_at.desc())
            .limit(1)
        )
        res = await db.execute(stmt)
        return res.scalars().first()
    # sync Session
    return (
        db.query(UserOTP)
        .filter(UserOTP.user_id == user_id, UserOTP.purpose == purpose)
        .order_by(UserOTP.created_at.desc())
        .limit(1)
        .first()
    )


async def _inc_fail_count(db: Union[AsyncSession, Session], otp: UserOTP) -> None:
    if isinstance(db, AsyncSession):
        await db.execute(
            update(UserOTP).where(UserOTP.id == otp.id).values(fail_count=otp.fail_count + 1)
        )
    else:
        db.query(UserOTP).filter(UserOTP.id == otp.id).update(
            {"fail_count": otp.fail_count + 1}
        )


async def _mark_used(db: Union[AsyncSession, Session], otp: UserOTP, when: datetime) -> None:
    if isinstance(db, AsyncSession):
        await db.execute(update(UserOTP).where(UserOTP.id == otp.id).values(used_at=when))
    else:
        db.query(UserOTP).filter(UserOTP.id == otp.id).update({"used_at": when})


# ----------------------------------- public APIs -----------------------------------

async def create_and_send_otp(
    db: Union[AsyncSession, Session],
    user: User,
    purpose: str = "login",
) -> UserOTP:
    """
    Purpose: Create a new OTP for `user` and send it via email.
    Anti-spam: enforce resend cooldown based on the latest OTP for the same purpose.
    Returns: persisted UserOTP (not committed; caller controls transaction).
    Raises:
      ValueError when within resend cooldown window.
    """
    now = _utcnow()

    try:
        # Fetch latest OTP for anti-spam cooldown
        last: UserOTP | None = await _get_last_otp(db, user.id, purpose)

        if (
            last
            and last.last_sent_at
            and (now - last.last_sent_at).total_seconds() < settings.otp_resend_cooldown_sec
        ):
            logger.info(
                "OTP resend blocked by cooldown: user_id=%s purpose=%s",
                user.id,
                purpose,
            )
            raise ValueError("Please wait before requesting another OTP")

        # Create new OTP
        code = _gen_otp(settings.otp_length)
        otp = UserOTP(
            user_id=user.id,
            purpose=purpose,
            code_hash=hash_password(code),
            expires_at=now + timedelta(minutes=settings.otp_ttl_min),
            last_sent_at=now,
        )
        db.add(otp)
        # ensure `otp.id` available if needed downstream
        if isinstance(db, AsyncSession):
            await db.flush()
        else:
            db.flush()

        # Compose and send email (Indonesian text preserved as user-facing copy)
        subject = f"{settings.app_name} OTP"
        body = (
            f"Hai {user.name},\n\n"
            f"Kode OTP {purpose.replace('_',' ')} kamu adalah: {code}\n"
            f"Berlaku {settings.otp_ttl_min} menit. Jangan bagikan kode ini.\n\n"
            f"– {settings.app_name}"
        )

        await send_email(user.email, subject, body)
        logger.info("OTP created & email sent: user_id=%s purpose=%s otp_id=%s", user.id, purpose, getattr(otp, "id", None))
        return otp

    except Exception as exc:
        logger.exception("create_and_send_otp failed: user_id=%s purpose=%s error=%s", user.id, purpose, exc)
        raise


async def verify_otp(
    db: Union[AsyncSession, Session],
    user: User,
    code: str,
    purpose: str,
) -> bool:
    """
    Purpose: Verify the latest OTP for `user` and `purpose`.
    Rules:
      - OTP must exist, not used, and not expired.
      - Fail attempts increment `fail_count` (up to max attempts).
      - On success, mark `used_at` with current time.
    Returns:
      True on successful verification; False otherwise.
    """
    now = _utcnow()

    try:
        # Fetch latest OTP
        otp: UserOTP | None = await _get_last_otp(db, user.id, purpose)

        if not otp:
            logger.info("verify_otp: no OTP found (user_id=%s purpose=%s)", user.id, purpose)
            return False
        if otp.used_at:
            logger.info("verify_otp: OTP already used (otp_id=%s)", otp.id)
            return False
        if otp.expires_at < now:
            logger.info("verify_otp: OTP expired (otp_id=%s)", otp.id)
            return False
        if otp.fail_count >= settings.otp_max_attempts:
            logger.warning("verify_otp: OTP max attempts reached (otp_id=%s)", otp.id)
            return False

        # Check code
        if not verify_password(code, otp.code_hash):
            await _inc_fail_count(db, otp)
            logger.info("verify_otp: wrong code (otp_id=%s) fail_count=%s", otp.id, otp.fail_count + 1)
            return False

        # Mark as used
        await _mark_used(db, otp, now)
        logger.info("verify_otp: success (otp_id=%s)", otp.id)
        return True

    except Exception as exc:
        logger.exception("verify_otp failed: user_id=%s purpose=%s error=%s", user.id, purpose, exc)
        # Do not raise; verification failure should not crash the caller.
        return False
