"""Feedback and failed questions models."""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Enum as SQLEnum, Float
import enum

from app.core.database import Base


class Rating(str, enum.Enum):
    """Feedback rating."""
    POSITIVE = "positive"
    NEGATIVE = "negative"


class Feedback(Base):
    """User feedback on chat responses."""
    
    __tablename__ = "feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), nullable=True, index=True)
    message = Column(Text, nullable=False)
    response = Column(Text, nullable=True)
    rating = Column(SQLEnum(Rating), nullable=False)
    note = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<Feedback(id={self.id}, rating={self.rating})>"


class FailedQuestion(Base):
    """Questions that resulted in refusal or low confidence."""
    
    __tablename__ = "failed_questions"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(100), nullable=True, index=True)
    question = Column(Text, nullable=False)
    reason = Column(String(255), nullable=False)  # no_match, low_confidence, safety_filter, etc.
    confidence_score = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    resolved = Column(DateTime, nullable=True)
    resolution_note = Column(Text, nullable=True)
    
    def __repr__(self):
        return f"<FailedQuestion(id={self.id}, reason='{self.reason}')>"
