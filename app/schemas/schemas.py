from pydantic import BaseModel, Field, EmailStr
from typing import Optional, Any
from uuid import UUID
from typing import List

class UploadResponse(BaseModel):
    file_id: UUID
    job_id: UUID
    object_name: str
    bucket: str

class JobStatus(BaseModel):
    job_id: UUID
    status: str
    error: Optional[str] = None
    fields: Optional[dict[str, Any]] = None
    raw_text: Optional[str] = None
    license_plate: Optional[str] = None
    quality_grade: Optional[str] = None
    no_spta: Optional[str] = None
    block_name: Optional[str] = None
    block_code: Optional[str] = None
    timestamp_info: Optional[str] = None

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2)
    top_k: int = Field(default=5, ge=1, le=50)

class ClassifyNeighbor(BaseModel):
    score: float
    grade: str
    license_plate: str | None = None
    block_name: str | None = None

class ClassifyResponse(BaseModel):
    predicted_grade: str
    confidence: float
    neighbors: List[ClassifyNeighbor]

class FileListResponse(BaseModel):
    file_name: str
    file_url: Optional[str] = None
    no_spta: Optional[str] = None
    quality_grade: Optional[str] = None
    timestamp: Optional[str] = None
    status: str
    id: UUID
    job_id: Optional[UUID] = None
    file_size: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_seconds: Optional[int] = None
    error: Optional[str] = None

class FileDetailResponse(BaseModel):
    id: UUID
    file_name: str
    file_size: Optional[str] = None
    file_format: Optional[str] = None
    file_url: Optional[str] = None
    license_plate: Optional[str] = None
    quality_grade: Optional[str] = None
    no_spta: Optional[str] = None
    block_name: Optional[str] = None
    block_code: Optional[str] = None
    timestamp: Optional[str] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    duration_seconds: Optional[int] = None
    error: Optional[str] = None

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8)
    name: str

class UserOut(BaseModel):
    id: UUID
    email: EmailStr
    name: str
    role: str
    is_active: bool
    is_verified: bool
    class Config: from_attributes = True

class UserUpdate(BaseModel):
    name: str | None = None
    password: str | None = Field(default=None, min_length=8)
    role: str | None = None
    is_active: bool | None = None

class LoginIn(BaseModel):
    email: EmailStr
    password: str

class OTPVerifyIn(BaseModel):
    email: EmailStr
    code: str
    purpose: str = "login"

class ResendOTPIn(BaseModel):
    email: EmailStr
    purpose: str = "login"

class ForgotPasswordIn(BaseModel):
    email: EmailStr

class ResetPasswordIn(BaseModel):
    email: EmailStr
    code: str
    new_password: str = Field(min_length=8)

class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"

class ReportListItem(BaseModel):
    id: UUID
    filename: str
    grade: Optional[str] = None
    pol: Optional[str] = None
    brix: Optional[str] = None
    sugar_yield: Optional[str] = None
    maturity: Optional[str] = None
    file_url: Optional[str] = None
    classified: bool = False

class ReportDetailResponse(BaseModel):
    id: UUID
    file_name: str
    file_size: Optional[str] = None
    file_format: Optional[str] = None
    file_url: Optional[str] = None
    grade_letter: Optional[str] = None
    grade_label: Optional[str] = None
    grade_meaning: Optional[str] = None
    pol: Optional[str] = None
    brix: Optional[str] = None
    sugar_yield: Optional[str] = None
    fiber: Optional[str] = None
    freshness: Optional[str] = None
    cleanliness: Optional[str] = None
    maturity: Optional[str] = None
    sugarcane_stalk: Optional[str] = None
    classified: bool = False
    llm_explanation: Optional[str] = None