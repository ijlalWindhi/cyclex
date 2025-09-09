import aiosmtplib
from email.message import EmailMessage
from app.core.config import get_settings

settings = get_settings()

async def send_email(to: str, subject: str, body: str):
    msg = EmailMessage()
    msg["From"] = settings.mail_from
    msg["To"] = to
    msg["Subject"] = subject
    msg.set_content(body)

    tls = settings.smtp_tls
    if tls:
        await aiosmtplib.send(
            msg, hostname=settings.smtp_host, port=settings.smtp_port,
            start_tls=True, username=settings.smtp_user, password=settings.smtp_password
        )
    else:
        await aiosmtplib.send(
            msg, hostname=settings.smtp_host, port=settings.smtp_port,
            username=settings.smtp_user, password=settings.smtp_password
        )
