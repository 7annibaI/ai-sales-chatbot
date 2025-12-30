"""Feedback schemas."""
from pydantic import BaseModel, Field
from typing import Optional


class FeedbackRequest(BaseModel):
    """User feedback request."""
    session_id: str
    rating: int = Field(..., ge=-1, le=1, description="1 for thumbs up, -1 for thumbs down")
    note: Optional[str] = Field(None, max_length=1000)


class FeedbackResponse(BaseModel):
    """Feedback response."""
    message: str = "Feedback received"
    feedback_id: int
