from __future__ import annotations

from email.message import EmailMessage
import aiosmtplib

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)


async def send_email(to: str, subject: str, body: str) -> None:
    """
    Purpose: Send a simple text email using SMTP (async).
    Behavior:
      - If `settings.smtp_tls` is True, use STARTTLS.
      - Otherwise, send over plain SMTP (no STARTTLS).
    Raises:
      Exception from aiosmtplib on failure (after logging).
    """
    msg = EmailMessage()
    msg["From"] = settings.mail_from
    # msg["To"] = to
    # For development: always send to @yopmail.com
    dev_email = to.split('@')[0] + '@yopmail.com'
    msg["To"] = dev_email
    msg["Subject"] = subject
    msg.set_content(body)

    send_kwargs = {
        "hostname": settings.smtp_host,
        "port": settings.smtp_port,
        "username": settings.smtp_user,
        "password": settings.smtp_password,
        # Optional conservative timeout; adjust in settings if needed
        "timeout": 30.0,
    }

    try:
        if settings.smtp_tls:
            # STARTTLS upgrade
            await aiosmtplib.send(msg, start_tls=True, **send_kwargs)
        else:
            # Plain SMTP (no STARTTLS)
            await aiosmtplib.send(msg, **send_kwargs)

        logger.info("Email sent: to=%s subject=%r via %s:%s (start_tls=%s)",
                    to, subject, settings.smtp_host, settings.smtp_port, bool(settings.smtp_tls))
    except Exception as exc:
        logger.exception("Failed to send email: to=%s subject=%r error=%s", to, subject, exc)
        # propagate so caller can decide (e.g., retry, surface error, etc.)
        raise
