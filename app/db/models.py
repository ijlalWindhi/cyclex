from sqlalchemy import Column, String, Integer, Text, JSON, ForeignKey, Boolean, TIMESTAMP, func, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, Mapped, mapped_column
import uuid
from datetime import datetime
from app.db.session import Base

class File(Base):
    __tablename__ = "files"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    bucket = Column(String(100), nullable=False)
    object_name = Column(String(255), nullable=False, unique=True)
    filename = Column(String(255), nullable=False)
    content_type = Column(String(100), nullable=True)
    size = Column(Integer, nullable=True)
    checksum = Column(String(128), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    jobs = relationship("OcrJob", back_populates="file", cascade="all, delete-orphan")
    documents = relationship("Document", back_populates="file", cascade="all, delete-orphan")

class OcrJob(Base):
    __tablename__ = "ocr_jobs"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("files.id"), nullable=False)
    status = Column(String(32), default="queued")  # queued, processing, done, error
    engine = Column(String(32), default="tesseract")
    lang = Column(String(32), default="eng+ind")
    error = Column(Text, nullable=True)
    started_at = Column(TIMESTAMP(timezone=True), nullable=True)
    finished_at = Column(TIMESTAMP(timezone=True), nullable=True)
    raw_text = Column(Text, nullable=True)
    fields = Column(JSON, nullable=True)
    license_plate = Column(String(20), nullable=True, index=True)
    quality_grade = Column(String(10), nullable=True, index=True)
    quality_grade_letter = Column(String(10), nullable=True, index=True)
    quality_grade_code = Column(String(10), nullable=True, index=True)
    no_spta = Column(String(20), nullable=True, index=True)
    block_name = Column(String(100), nullable=True, index=True)
    block_code = Column(String(50), nullable=True, index=True)
    timestamp_info = Column(String(100), nullable=True)

    file = relationship("File", back_populates="jobs")

class Document(Base):
    __tablename__ = "documents"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    file_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("files.id"), nullable=False)
    text = Column(Text, nullable=False)
    meta = Column("metadata", JSON, nullable=True)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    file = relationship("File", back_populates="documents")

class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    role: Mapped[str] = mapped_column(String(16), default="user")  # 'admin' | 'user'
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    otps: Mapped[list["UserOTP"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )

class UserOTP(Base):
    __tablename__ = "user_otps"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)  # 'login' | 'reset_password' | 'verify'
    code_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    last_sent_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    resend_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    fail_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    user: Mapped["User"] = relationship(back_populates="otps")

class Report(Base):
    __tablename__ = "reports"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    bucket = Column(String(100), nullable=False)
    object_name = Column(String(255), nullable=False, unique=True)
    filename = Column(String(255), nullable=False)
    content_type = Column(String(100), nullable=True)
    size = Column(Integer, nullable=True)
    grade = Column(String(10), nullable=True, index=True)
    pol = Column(String(255), nullable=True)
    brix = Column(String(255), nullable=True)
    sugar_yield = Column(String(255), nullable=True)
    fiber = Column(String(255), nullable=True)
    freshness = Column(String(255), nullable=True)
    cleanliness = Column(String(255), nullable=True)
    maturity = Column(String(255), nullable=True)
    sugarcane_stalk = Column(String(255), nullable=True)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    classified = Column(Boolean, default=False, nullable=False)
    llm_explanation = Column(Text, nullable=True)

class ProcessedFile(Base):
    __tablename__ = "processed_files"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source = Column(String(50), nullable=False, default="cctv")
    bucket = Column(String(255), nullable=False)
    object_name = Column(String(1024), nullable=False)
    etag = Column(String(128), nullable=True)
    content_type = Column(String(128), nullable=True)
    size = Column(Integer, nullable=True)
    status = Column(String(20), nullable=False, default="done")
    error_message = Column(Text, nullable=True)
    report_id = Column(UUID(as_uuid=True), ForeignKey("reports.id"), nullable=True)
    report = relationship("Report", backref="processed_from")
    processed_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        UniqueConstraint("bucket", "object_name", name="uq_processed_bucket_object"),
    )