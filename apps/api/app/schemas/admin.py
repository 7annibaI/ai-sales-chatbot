"""Admin schemas for authentication and management."""
from typing import List, Optional
from pydantic import BaseModel, Field, EmailStr
from datetime import datetime


class LoginRequest(BaseModel):
    """Admin login request."""
    email: EmailStr = Field(..., description="Admin email")
    password: str = Field(..., min_length=6, max_length=100, description="Admin password")
    
    class Config:
        json_schema_extra = {
            "example": {
                "email": "admin@futwa.ai",
                "password": "secure_password"
            }
        }


class LoginResponse(BaseModel):
    """Admin login response."""
    token: str = Field(..., description="JWT access token")
    token_type: str = "bearer"
    expires_in: int = Field(..., description="Token expiration in seconds")


class UploadResponse(BaseModel):
    """File upload response."""
    job_id: str = Field(..., description="Job ID for tracking")
    status: str = Field(..., description="Upload status")
    message: str


class ReindexResponse(BaseModel):
    """Reindex response."""
    status: str
    message: str
    chunks_count: Optional[int] = None


class FatwaChunkResponse(BaseModel):
    """Fatwa chunk response."""
    id: int
    chunk_index: int
    content: str
    vector_id: Optional[str]
    
    class Config:
        from_attributes = True


class FatwaListItem(BaseModel):
    """Fatwa list item for admin view."""
    id: int
    title: str
    title_ar: Optional[str]
    category: str
    source_name: str
    source_type: str
    created_at: datetime
    chunks_count: int = 0
    
    class Config:
        from_attributes = True


class FatwaDetail(BaseModel):
    """Detailed fatwa view with chunks."""
    id: int
    title: str
    title_ar: Optional[str]
    content: str
    category: str
    source_name: str
    source_type: str
    url: Optional[str]
    page_or_time: Optional[str]
    created_at: datetime
    updated_at: datetime
    chunks: List[FatwaChunkResponse]
    
    class Config:
        from_attributes = True


class FatwaCreate(BaseModel):
    """Create fatwa request."""
    title: str = Field(..., min_length=1, max_length=500)
    title_ar: Optional[str] = Field(None, max_length=500)
    content: str = Field(..., min_length=1)
    category: str = Field(default="general")
    source_name: str = Field(..., min_length=1, max_length=255)
    source_type: str = Field(default="text")
    url: Optional[str] = Field(None, max_length=1000)
    page_or_time: Optional[str] = Field(None, max_length=100)
