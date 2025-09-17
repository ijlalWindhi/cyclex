import secrets, time
from datetime import datetime, timedelta, timezone
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update
from app.db.models import User, UserOTP
from app.core.security import hash_password, verify_password
from app.core.config import get_settings
from app.services.emailer import send_email

settings = get_settings()

def _gen_otp(n: int) -> str:
    return "".join(secrets.choice("0123456789") for _ in range(n))

def _utcnow() -> datetime:
    return datetime.now(timezone(timedelta(hours=7)))

async def create_and_send_otp(db: AsyncSession, user: User, purpose: str = "login") -> UserOTP:
    now = _utcnow()
    # anti spam
    last = (db.execute(
        select(UserOTP).where(UserOTP.user_id==user.id, UserOTP.purpose==purpose)
        .order_by(UserOTP.created_at.desc()).limit(1)
    )).scalar_one_or_none()
    if last and last.last_sent_at and (now - last.last_sent_at).total_seconds() < settings.otp_resend_cooldown_sec:
        raise ValueError("Please wait before requesting another OTP")

    code = _gen_otp(settings.otp_length)
    otp = UserOTP(
        user_id=user.id,
        purpose=purpose,
        code_hash=hash_password(code),
        expires_at=now + timedelta(minutes=settings.otp_ttl_min),
        last_sent_at=now,
    )
    db.add(otp)
    db.flush()

    subject = f"{settings.app_name} OTP"
    body = (
        f"Hai {user.name},\n\n"
        f"Kode OTP {purpose.replace('_',' ')} kamu adalah: {code}\n"
        f"Berlaku {settings.otp_ttl_min} menit. Jangan bagikan kode ini.\n\n"
        f"– {settings.app_name}"
    )
    await send_email(user.email, subject, body)
    return otp

async def verify_otp(db: AsyncSession, user: User, code: str, purpose: str) -> bool:
    now = _utcnow()
    otp = (db.execute(
        select(UserOTP)
        .where(UserOTP.user_id==user.id, UserOTP.purpose==purpose)
        .order_by(UserOTP.created_at.desc()).limit(1)
    )).scalar_one_or_none()

    if not otp or otp.used_at or otp.expires_at < now:
        return False
    if otp.fail_count >= settings.otp_max_attempts:
        return False
    if not verify_password(code, otp.code_hash):
        db.execute(update(UserOTP).where(UserOTP.id==otp.id).values(fail_count=otp.fail_count+1))
        return False

    db.execute(update(UserOTP).where(UserOTP.id==otp.id).values(used_at=now))
    return True
