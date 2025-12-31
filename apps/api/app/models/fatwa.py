"""Fatwa database model."""
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Enum as SQLEnum
from sqlalchemy.orm import relationship
import enum

from app.core.database import Base


class FatwaCategory(str, enum.Enum):
    """Fatwa categories."""
    WORSHIP = "worship"  # العبادات
    TRANSACTIONS = "transactions"  # المعاملات
    FAMILY = "family"  # الأسرة
    ETHICS = "ethics"  # الأخلاق
    BELIEFS = "beliefs"  # العقيدة
    GENERAL = "general"  # عام


class Fatwa(Base):
    """Fatwa model for storing fatwa sources."""
    
    __tablename__ = "fatwas"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(500), nullable=False)
    title_ar = Column(String(500), nullable=True)
    content = Column(Text, nullable=False)
    category = Column(SQLEnum(FatwaCategory), default=FatwaCategory.GENERAL)
    source_name = Column(String(255), nullable=False)  # Book name, video title, etc.
    source_type = Column(String(50), default="text")  # pdf, json, text, video
    url = Column(String(1000), nullable=True)
    page_or_time = Column(String(100), nullable=True)  # Page number or timestamp
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationship to chunks
    chunks = relationship("FatwaChunk", back_populates="fatwa", cascade="all, delete-orphan")
    
    def __repr__(self):
        return f"<Fatwa(id={self.id}, title='{self.title[:50]}...')>"


class FatwaChunk(Base):
    """Chunks of fatwas stored in vector database."""
    
    __tablename__ = "fatwa_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    fatwa_id = Column(Integer, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    vector_id = Column(String(100), nullable=True)  # ID in Chroma
    start_char = Column(Integer, nullable=True)
    end_char = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship to fatwa
    fatwa = relationship("Fatwa", back_populates="chunks")
    
    def __repr__(self):
        return f"<FatwaChunk(id={self.id}, fatwa_id={self.fatwa_id}, index={self.chunk_index})>"
