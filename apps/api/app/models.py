"""Database models."""
from sqlalchemy import Column, String, Text, DateTime, Integer, ForeignKey, JSON
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from app.database import Base
import uuid


class AdminUser(Base):
    __tablename__ = "admin_users"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Fatwa(Base):
    __tablename__ = "fatwas"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    fatwa_id = Column(String(255), unique=True, nullable=False, index=True)
    title = Column(String(500), nullable=False)
    category = Column(String(255))
    source_name = Column(String(255), nullable=False)
    url = Column(Text)
    page_or_time = Column(String(100))
    content = Column(Text, nullable=False)
    metadata = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())


class Chunk(Base):
    __tablename__ = "chunks"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chunk_id = Column(String(255), unique=True, nullable=False, index=True)
    fatwa_id = Column(String(255), ForeignKey("fatwas.fatwa_id"), nullable=False)
    content = Column(Text, nullable=False)
    metadata = Column(JSON)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Feedback(Base):
    __tablename__ = "feedback"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String(255), index=True)
    message = Column(Text, nullable=False)
    rating = Column(Integer, nullable=False)  # 1 for 👍, -1 for 👎
    note = Column(Text)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class FailedQuestion(Base):
    __tablename__ = "failed_questions"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String(255), index=True)
    message = Column(Text, nullable=False)
    refusal_reason = Column(Text)
    confidence = Column(String(50))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
