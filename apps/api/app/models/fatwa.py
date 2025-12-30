"""Fatwa and chunk models for content storage."""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Float
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.core.database import Base


class Fatwa(Base):
    """Fatwa source document."""
    
    __tablename__ = "fatwas"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False, index=True)
    category = Column(String, nullable=True, index=True)
    source_name = Column(String, nullable=False)  # e.g., "كتاب الفتاوى - الجزء الأول"
    url = Column(String, nullable=True)
    original_text = Column(Text, nullable=False)
    metadata = Column(Text, nullable=True)  # JSON string for additional metadata
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationship
    chunks = relationship("FatwaChunk", back_populates="fatwa", cascade="all, delete-orphan")


class FatwaChunk(Base):
    """Chunked text from fatwa for vector storage."""
    
    __tablename__ = "fatwa_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    fatwa_id = Column(Integer, ForeignKey("fatwas.id"), nullable=False, index=True)
    chunk_text = Column(Text, nullable=False)
    chunk_index = Column(Integer, nullable=False)  # Order within fatwa
    page_or_time = Column(String, nullable=True)  # e.g., "ص 45" or "00:12:30"
    embedding_id = Column(String, nullable=True, index=True)  # ID in Chroma
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationship
    fatwa = relationship("Fatwa", back_populates="chunks")
