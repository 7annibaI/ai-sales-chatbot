"""Shared types across backend and frontend."""
from typing import List, Optional
from pydantic import BaseModel
from enum import Enum


class ConfidenceLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Source(BaseModel):
    title: str
    source_name: str
    url: Optional[str] = None
    page_or_time: Optional[str] = None
    excerpt: str


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    answer_ar: str
    sources: List[Source]
    confidence: ConfidenceLevel
    disclaimer: str
    refusal_reason: Optional[str] = None


class FeedbackRequest(BaseModel):
    session_id: Optional[str] = None
    message: str
    rating: int  # 1 for 👍, -1 for 👎
    note: Optional[str] = None


class AdminLoginRequest(BaseModel):
    email: str
    password: str


class AdminLoginResponse(BaseModel):
    token: str


class FatwaMetadata(BaseModel):
    fatwa_id: str
    title: str
    category: Optional[str] = None
    source_name: str
    url: Optional[str] = None
    page_or_time: Optional[str] = None
    created_at: str


class ChunkMetadata(BaseModel):
    chunk_id: str
    fatwa_id: str
    content: str
    metadata: dict

