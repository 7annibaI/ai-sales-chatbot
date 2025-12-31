"""Ingestion service for processing and indexing fatwas."""
import os
import json
import re
import logging
import uuid
from typing import List, Optional, Tuple
from datetime import datetime

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.models.fatwa import Fatwa, FatwaChunk, FatwaCategory
from app.services.rag_service import get_rag_service

logger = logging.getLogger(__name__)
settings = get_settings()


class IngestionService:
    """Service for ingesting and processing fatwa sources."""
    
    def __init__(self, db: Session):
        self.db = db
        self.rag_service = get_rag_service()
    
    def chunk_text(
        self,
        text: str,
        chunk_size: int = None,
        overlap: int = None
    ) -> List[Tuple[str, int, int]]:
        """Split text into overlapping chunks.
        
        Returns list of (chunk_text, start_char, end_char) tuples.
        """
        if chunk_size is None:
            chunk_size = settings.RAG_CHUNK_SIZE
        if overlap is None:
            overlap = settings.RAG_CHUNK_OVERLAP
        
        # Split by words to maintain word boundaries
        words = text.split()
        chunks = []
        
        i = 0
        while i < len(words):
            # Get chunk words
            chunk_words = words[i:i + chunk_size]
            chunk_text = " ".join(chunk_words)
            
            # Calculate character positions (approximate)
            start_char = len(" ".join(words[:i])) + (1 if i > 0 else 0)
            end_char = start_char + len(chunk_text)
            
            chunks.append((chunk_text, start_char, end_char))
            
            # Move forward by chunk_size - overlap
            i += chunk_size - overlap
            
            # Ensure we don't create tiny trailing chunks
            if i + overlap >= len(words) and i < len(words):
                remaining = " ".join(words[i:])
                if remaining.strip():
                    start_char = len(" ".join(words[:i])) + 1
                    end_char = start_char + len(remaining)
                    chunks.append((remaining, start_char, end_char))
                break
        
        return chunks
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            import pypdf
            
            text_parts = []
            with open(file_path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            
            return "\n\n".join(text_parts)
        except ImportError:
            logger.error("pypdf not installed. Install with: pip install pypdf")
            raise
        except Exception as e:
            logger.error(f"Error extracting PDF text: {e}")
            raise
    
    def parse_json_fatwas(self, file_path: str) -> List[dict]:
        """Parse JSON file containing fatwas."""
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Handle both list and dict with 'fatwas' key
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "fatwas" in data:
            return data["fatwas"]
        else:
            return [data]
    
    def ingest_text(
        self,
        content: str,
        title: str,
        source_name: str,
        category: str = "general",
        url: Optional[str] = None,
        page_or_time: Optional[str] = None,
        title_ar: Optional[str] = None
    ) -> Fatwa:
        """Ingest a single text fatwa."""
        # Create fatwa record
        fatwa = Fatwa(
            title=title,
            title_ar=title_ar,
            content=content,
            category=FatwaCategory(category) if category in [c.value for c in FatwaCategory] else FatwaCategory.GENERAL,
            source_name=source_name,
            source_type="text",
            url=url,
            page_or_time=page_or_time
        )
        self.db.add(fatwa)
        self.db.flush()  # Get the ID
        
        # Create chunks
        chunks_data = self.chunk_text(content)
        chunk_records = []
        vector_chunks = []
        vector_metadatas = []
        vector_ids = []
        
        for i, (chunk_text, start_char, end_char) in enumerate(chunks_data):
            vector_id = f"fatwa_{fatwa.id}_chunk_{i}"
            
            chunk = FatwaChunk(
                fatwa_id=fatwa.id,
                chunk_index=i,
                content=chunk_text,
                vector_id=vector_id,
                start_char=start_char,
                end_char=end_char
            )
            chunk_records.append(chunk)
            
            vector_chunks.append(chunk_text)
            vector_metadatas.append({
                "fatwa_id": fatwa.id,
                "title": title,
                "title_ar": title_ar or title,
                "category": category,
                "source_name": source_name,
                "url": url or "",
                "page_or_time": page_or_time or "",
                "chunk_index": i
            })
            vector_ids.append(vector_id)
        
        # Add chunks to database
        self.db.bulk_save_objects(chunk_records)
        
        # Add to vector database
        self.rag_service.add_chunks(vector_chunks, vector_metadatas, vector_ids)
        
        self.db.commit()
        logger.info(f"Ingested fatwa '{title}' with {len(chunk_records)} chunks")
        
        return fatwa
    
    def ingest_json_file(self, file_path: str) -> List[Fatwa]:
        """Ingest fatwas from JSON file."""
        fatwas_data = self.parse_json_fatwas(file_path)
        ingested = []
        
        for fatwa_data in fatwas_data:
            fatwa = self.ingest_text(
                content=fatwa_data.get("content", ""),
                title=fatwa_data.get("title", "فتوى"),
                title_ar=fatwa_data.get("title_ar"),
                source_name=fatwa_data.get("source_name", os.path.basename(file_path)),
                category=fatwa_data.get("category", "general"),
                url=fatwa_data.get("url"),
                page_or_time=fatwa_data.get("page_or_time")
            )
            ingested.append(fatwa)
        
        return ingested
    
    def ingest_pdf_file(
        self,
        file_path: str,
        source_name: Optional[str] = None,
        category: str = "general"
    ) -> Fatwa:
        """Ingest fatwa from PDF file."""
        content = self.extract_text_from_pdf(file_path)
        title = os.path.splitext(os.path.basename(file_path))[0]
        
        return self.ingest_text(
            content=content,
            title=title,
            source_name=source_name or title,
            category=category
        )
    
    def ingest_text_file(
        self,
        file_path: str,
        source_name: Optional[str] = None,
        category: str = "general"
    ) -> Fatwa:
        """Ingest fatwa from plain text file."""
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
        
        title = os.path.splitext(os.path.basename(file_path))[0]
        
        return self.ingest_text(
            content=content,
            title=title,
            source_name=source_name or title,
            category=category
        )
    
    def ingest_file(self, file_path: str, **kwargs) -> List[Fatwa]:
        """Ingest file based on extension."""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == ".json":
            return self.ingest_json_file(file_path)
        elif ext == ".pdf":
            return [self.ingest_pdf_file(file_path, **kwargs)]
        elif ext in [".txt", ".md"]:
            return [self.ingest_text_file(file_path, **kwargs)]
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    
    def ingest_folder(self, folder_path: str, **kwargs) -> List[Fatwa]:
        """Ingest all supported files from a folder."""
        ingested = []
        supported_extensions = [".json", ".pdf", ".txt", ".md"]
        
        for filename in os.listdir(folder_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_extensions:
                file_path = os.path.join(folder_path, filename)
                try:
                    fatwas = self.ingest_file(file_path, **kwargs)
                    ingested.extend(fatwas)
                    logger.info(f"Successfully ingested: {filename}")
                except Exception as e:
                    logger.error(f"Failed to ingest {filename}: {e}")
        
        return ingested
    
    def reindex_all(self) -> int:
        """Reindex all fatwas in the vector database."""
        # Clear vector database
        self.rag_service.clear_collection()
        
        # Get all fatwas
        fatwas = self.db.query(Fatwa).all()
        total_chunks = 0
        
        for fatwa in fatwas:
            # Get chunks
            chunks = self.db.query(FatwaChunk).filter(
                FatwaChunk.fatwa_id == fatwa.id
            ).order_by(FatwaChunk.chunk_index).all()
            
            if not chunks:
                continue
            
            vector_chunks = []
            vector_metadatas = []
            vector_ids = []
            
            for chunk in chunks:
                vector_chunks.append(chunk.content)
                vector_metadatas.append({
                    "fatwa_id": fatwa.id,
                    "title": fatwa.title,
                    "title_ar": fatwa.title_ar or fatwa.title,
                    "category": fatwa.category.value if fatwa.category else "general",
                    "source_name": fatwa.source_name,
                    "url": fatwa.url or "",
                    "page_or_time": fatwa.page_or_time or "",
                    "chunk_index": chunk.chunk_index
                })
                vector_ids.append(chunk.vector_id)
            
            self.rag_service.add_chunks(vector_chunks, vector_metadatas, vector_ids)
            total_chunks += len(chunks)
        
        logger.info(f"Reindexed {len(fatwas)} fatwas with {total_chunks} chunks")
        return total_chunks
    
    def delete_fatwa(self, fatwa_id: int) -> bool:
        """Delete a fatwa and its chunks."""
        fatwa = self.db.query(Fatwa).filter(Fatwa.id == fatwa_id).first()
        if not fatwa:
            return False
        
        # Delete from vector database
        self.rag_service.delete_by_fatwa_id(fatwa_id)
        
        # Delete from database (cascades to chunks)
        self.db.delete(fatwa)
        self.db.commit()
        
        logger.info(f"Deleted fatwa {fatwa_id}")
        return True
