"""Admin panel schemas."""
from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class FatwaCreate(BaseModel):
    """Schema for creating a fatwa."""
    title: str
    category: Optional[str] = None
    source_name: str
    url: Optional[str] = None
    original_text: str
    metadata: Optional[str] = None


class ChunkResponse(BaseModel):
    """Chunk detail response."""
    id: int
    chunk_text: str
    chunk_index: int
    page_or_time: Optional[str]
    embedding_id: Optional[str]
    
    class Config:
        from_attributes = True


class FatwaResponse(BaseModel):
    """Basic fatwa response."""
    id: int
    title: str
    category: Optional[str]
    source_name: str
    url: Optional[str]
    created_at: datetime
    chunks_count: int = 0
    
    class Config:
        from_attributes = True


class FatwaDetail(BaseModel):
    """Detailed fatwa response with chunks."""
    id: int
    title: str
    category: Optional[str]
    source_name: str
    url: Optional[str]
    original_text: str
    metadata: Optional[str]
    created_at: datetime
    chunks: List[ChunkResponse]
    
    class Config:
        from_attributes = True


class UploadResponse(BaseModel):
    """Upload job response."""
    job_id: str
    status: str = "processing"
    message: str


class ReindexResponse(BaseModel):
    """Reindex response."""
    status: str
    message: str
    fatwas_processed: int = 0


class FailedQuestionResponse(BaseModel):
    """Failed/refused question response."""
    id: int
    session_id: str
    user_message: str
    confidence: str
    was_refused: bool
    refusal_reason: Optional[str]
    created_at: datetime
    
    class Config:
        from_attributes = True
