"""Chat request and response schemas."""
from pydantic import BaseModel, Field
from typing import List, Optional
from enum import Enum


class ConfidenceLevel(str, Enum):
    """Confidence level for answer."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Source(BaseModel):
    """Source citation for an answer."""
    title: str
    source_name: str
    url: Optional[str] = None
    page_or_time: Optional[str] = None
    excerpt: str


class ChatRequest(BaseModel):
    """Chat request from user."""
    message: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Chat response with answer and sources."""
    answer_ar: str
    sources: List[Source]
    confidence: ConfidenceLevel
    refusal_reason: Optional[str] = None
    disclaimer: str = "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."
    session_id: str
