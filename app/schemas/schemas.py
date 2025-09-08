from pydantic import BaseModel, Field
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
