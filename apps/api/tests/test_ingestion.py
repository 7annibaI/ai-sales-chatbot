"""Tests for ingestion functionality."""
import os
import json
import tempfile
import pytest
from sqlalchemy.orm import Session

from app.services.ingestion_service import IngestionService
from app.models.fatwa import Fatwa, FatwaChunk


def test_chunk_text(db):
    """Test text chunking."""
    ingestion = IngestionService(db)
    
    # Create sample text with many words
    text = " ".join(["word"] * 1000)
    chunks = ingestion.chunk_text(text, chunk_size=100, overlap=10)
    
    assert len(chunks) > 1
    # Each chunk should be a tuple of (text, start, end)
    assert all(len(chunk) == 3 for chunk in chunks)


def test_ingest_text(db):
    """Test ingesting plain text."""
    ingestion = IngestionService(db)
    
    content = "هذا نص اختبار للفتوى. " * 100  # Make it long enough
    
    fatwa = ingestion.ingest_text(
        content=content,
        title="فتوى اختبار",
        source_name="مصدر اختبار",
        category="general"
    )
    
    assert fatwa.id is not None
    assert fatwa.title == "فتوى اختبار"
    
    # Check chunks were created
    chunks = db.query(FatwaChunk).filter(FatwaChunk.fatwa_id == fatwa.id).all()
    assert len(chunks) > 0


def test_ingest_json_file(db):
    """Test ingesting JSON file."""
    ingestion = IngestionService(db)
    
    # Create temp JSON file
    fatwas_data = [
        {
            "title": "فتوى الصلاة",
            "content": "حكم الصلاة واجب على كل مسلم بالغ عاقل. " * 50,
            "source_name": "كتاب الفتاوى",
            "category": "worship"
        },
        {
            "title": "فتوى الزكاة",
            "content": "الزكاة ركن من أركان الإسلام الخمسة. " * 50,
            "source_name": "كتاب الفتاوى",
            "category": "worship"
        }
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(fatwas_data, f, ensure_ascii=False)
        temp_path = f.name
    
    try:
        fatwas = ingestion.ingest_json_file(temp_path)
        
        assert len(fatwas) == 2
        assert fatwas[0].title == "فتوى الصلاة"
        assert fatwas[1].title == "فتوى الزكاة"
        
        # Check chunks were created for both
        for fatwa in fatwas:
            chunks = db.query(FatwaChunk).filter(FatwaChunk.fatwa_id == fatwa.id).all()
            assert len(chunks) > 0
    finally:
        os.unlink(temp_path)


def test_ingest_text_file(db):
    """Test ingesting text file."""
    ingestion = IngestionService(db)
    
    content = "محتوى الفتوى النصية. " * 100
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
        f.write(content)
        temp_path = f.name
    
    try:
        fatwa = ingestion.ingest_text_file(temp_path, source_name="ملف نصي")
        
        assert fatwa.id is not None
        assert fatwa.source_type == "text"
        
        chunks = db.query(FatwaChunk).filter(FatwaChunk.fatwa_id == fatwa.id).all()
        assert len(chunks) > 0
    finally:
        os.unlink(temp_path)


def test_delete_fatwa(db):
    """Test deleting fatwa."""
    ingestion = IngestionService(db)
    
    # Create a fatwa
    fatwa = ingestion.ingest_text(
        content="محتوى للحذف. " * 100,
        title="فتوى للحذف",
        source_name="مصدر"
    )
    fatwa_id = fatwa.id
    
    # Delete it
    deleted = ingestion.delete_fatwa(fatwa_id)
    assert deleted is True
    
    # Verify it's gone
    fatwa = db.query(Fatwa).filter(Fatwa.id == fatwa_id).first()
    assert fatwa is None
    
    # Verify chunks are gone
    chunks = db.query(FatwaChunk).filter(FatwaChunk.fatwa_id == fatwa_id).all()
    assert len(chunks) == 0


def test_delete_nonexistent_fatwa(db):
    """Test deleting non-existent fatwa."""
    ingestion = IngestionService(db)
    deleted = ingestion.delete_fatwa(999)
    assert deleted is False
