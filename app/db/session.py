from __future__ import annotations

from typing import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings
from app.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Engine & Session factory (synchronous SQLAlchemy)
# -----------------------------------------------------------------------------
# Notes:
# - pool_pre_ping=True to avoid stale connections
# - pool_recycle=1800s (30m) to mitigate long-lived connection drops
# - expire_on_commit=False keeps objects usable after commit inside request scope
# -----------------------------------------------------------------------------
engine = create_engine(
    settings.sqlalchemy_database_uri,
    pool_pre_ping=True,
    pool_recycle=1800,
)

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    """Declarative base for ORM models."""
    pass


def init_db() -> None:
    """
    Create database tables based on metadata (idempotent).
    Safe to call on startup; logs and re-raises on failure.
    """
    try:
        # Import models to ensure mappers are registered
        from app.db import models  # noqa: F401
        Base.metadata.create_all(bind=engine)
        logger.info("Database schema ensured (create_all).")
    except Exception as exc:
        logger.exception("init_db failed: %s", exc)
        raise


def get_db() -> Generator[Session, None, None]:
    """
    Yield a SQLAlchemy Session (sync) with proper teardown.
    Typical FastAPI dependency usage:
        def endpoint(db: Session = Depends(get_db)): ...
    """
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()
