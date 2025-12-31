"""Chat schemas for request/response validation."""
from typing import List, Optional
from pydantic import BaseModel, Field
from enum import Enum


class ConfidenceLevel(str, Enum):
    """Confidence levels for RAG responses."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Source(BaseModel):
    """Source citation in response."""
    title: str
    source_name: str
    url: Optional[str] = None
    page_or_time: Optional[str] = None
    excerpt: str
    relevance_score: Optional[float] = None


class ChatRequest(BaseModel):
    """Chat endpoint request."""
    message: str = Field(..., min_length=1, max_length=2000, description="User question in Arabic")
    session_id: Optional[str] = Field(None, max_length=100, description="Session ID for tracking")
    
    class Config:
        json_schema_extra = {
            "example": {
                "message": "ما حكم الصلاة في السفر؟",
                "session_id": "user-123-session-456"
            }
        }


class ChatResponse(BaseModel):
    """Chat endpoint response."""
    answer_ar: str = Field(..., description="Answer in Arabic")
    sources: List[Source] = Field(default_factory=list, description="List of sources")
    confidence: ConfidenceLevel = Field(..., description="Confidence level")
    disclaimer: str = Field(
        default="تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.",
        description="Disclaimer text"
    )
    refusal_reason: Optional[str] = Field(None, description="Reason if refusing to answer")
    session_id: Optional[str] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "answer_ar": "حكم الصلاة في السفر هو القصر...",
                "sources": [
                    {
                        "title": "فتاوى الصلاة",
                        "source_name": "كتاب الفتاوى",
                        "url": None,
                        "page_or_time": "ص 45",
                        "excerpt": "نص الفتوى..."
                    }
                ],
                "confidence": "HIGH",
                "disclaimer": "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."
            }
        }
