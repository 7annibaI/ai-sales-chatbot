"""Chat session and feedback models."""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean, Enum as SQLEnum
from sqlalchemy.sql import func
import enum
from app.core.database import Base


class ConfidenceLevel(str, enum.Enum):
    """Confidence level for answers."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class ChatSession(Base):
    """Chat session for tracking conversations."""
    
    __tablename__ = "chat_sessions"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, unique=True, index=True, nullable=False)
    user_message = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    confidence = Column(SQLEnum(ConfidenceLevel), nullable=False)
    was_refused = Column(Boolean, default=False, nullable=False)
    refusal_reason = Column(String, nullable=True)
    sources_count = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Feedback(Base):
    """User feedback on chat responses."""
    
    __tablename__ = "feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("chat_sessions.session_id"), nullable=False, index=True)
    rating = Column(Integer, nullable=False)  # 1 for 👍, -1 for 👎
    note = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
