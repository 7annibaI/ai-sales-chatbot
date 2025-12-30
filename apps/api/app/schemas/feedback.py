"""Feedback schemas."""
from typing import Optional
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


class RatingEnum(str, Enum):
    """Rating enum for feedback."""
    POSITIVE = "positive"
    NEGATIVE = "negative"


class FeedbackRequest(BaseModel):
    """Feedback submission request."""
    session_id: Optional[str] = Field(None, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000, description="Original user message")
    rating: RatingEnum = Field(..., description="User rating")
    note: Optional[str] = Field(None, max_length=1000, description="Optional feedback note")
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "user-123-session-456",
                "message": "ما حكم الصلاة في السفر؟",
                "rating": "positive",
                "note": "إجابة مفيدة وشاملة"
            }
        }


class FeedbackResponse(BaseModel):
    """Feedback submission response."""
    success: bool
    message: str


class FailedQuestionResponse(BaseModel):
    """Failed question item for admin view."""
    id: int
    session_id: Optional[str]
    question: str
    reason: str
    confidence_score: Optional[float]
    created_at: datetime
    resolved: Optional[datetime]
    resolution_note: Optional[str]
    
    class Config:
        from_attributes = True
