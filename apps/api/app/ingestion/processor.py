"""Document ingestion processor."""
import json
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path
import PyPDF2
from pypdf import PdfReader
from sqlalchemy.orm import Session
from app.models import Fatwa, Chunk
from app.rag.vector_store import vector_store


class DocumentProcessor:
    """Process documents for ingestion."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def extract_text_from_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file."""
        try:
            reader = PdfReader(str(file_path))
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            raise ValueError(f"Error extracting PDF: {str(e)}")
    
    def extract_text_from_json(self, file_path: Path) -> List[Dict[str, Any]]:
        """Extract fatwas from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle both single fatwa and list of fatwas
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            return [data]
        else:
            raise ValueError("Invalid JSON format")
    
    def extract_text_from_txt(self, file_path: Path) -> str:
        """Extract text from plain text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap."""
        words = text.split()
        chunks = []
        
        i = 0
        while i < len(words):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            chunks.append(chunk_text)
            i += self.chunk_size - self.chunk_overlap
        
        return chunks
    
    def process_pdf(
        self,
        file_path: Path,
        source_name: str,
        category: Optional[str] = None,
        url: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Process PDF file and return fatwa data."""
        text = self.extract_text_from_pdf(file_path)
        fatwa_id = f"pdf_{file_path.stem}_{uuid.uuid4().hex[:8]}"
        
        return [{
            "fatwa_id": fatwa_id,
            "title": file_path.stem,
            "category": category,
            "source_name": source_name,
            "url": url,
            "content": text,
            "page_or_time": None
        }]
    
    def process_json(
        self,
        file_path: Path,
        source_name: str
    ) -> List[Dict[str, Any]]:
        """Process JSON file and return fatwa data."""
        fatwas = self.extract_text_from_json(file_path)
        processed = []
        
        for fatwa in fatwas:
            fatwa_id = fatwa.get('fatwa_id') or f"json_{uuid.uuid4().hex[:8]}"
            processed.append({
                "fatwa_id": fatwa_id,
                "title": fatwa.get('title', 'غير محدد'),
                "category": fatwa.get('category'),
                "source_name": source_name or fatwa.get('source_name', 'غير محدد'),
                "url": fatwa.get('url'),
                "content": fatwa.get('content', fatwa.get('text', '')),
                "page_or_time": fatwa.get('page_or_time')
            })
        
        return processed
    
    def process_txt(
        self,
        file_path: Path,
        source_name: str,
        category: Optional[str] = None,
        url: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Process text file and return fatwa data."""
        text = self.extract_text_from_txt(file_path)
        fatwa_id = f"txt_{file_path.stem}_{uuid.uuid4().hex[:8]}"
        
        return [{
            "fatwa_id": fatwa_id,
            "title": file_path.stem,
            "category": category,
            "source_name": source_name,
            "url": url,
            "content": text,
            "page_or_time": None
        }]
    
    def ingest_fatwa(
        self,
        fatwa_data: Dict[str, Any],
        db: Session
    ):
        """Ingest a single fatwa into database and vector store."""
        # Check if fatwa already exists
        existing = db.query(Fatwa).filter(Fatwa.fatwa_id == fatwa_data['fatwa_id']).first()
        if existing:
            # Delete existing chunks
            db.query(Chunk).filter(Chunk.fatwa_id == fatwa_data['fatwa_id']).delete()
            vector_store.delete_by_fatwa_id(fatwa_data['fatwa_id'])
            # Update fatwa
            for key, value in fatwa_data.items():
                if key != 'fatwa_id':
                    setattr(existing, key, value)
        else:
            # Create new fatwa
            fatwa = Fatwa(**fatwa_data)
            db.add(fatwa)
        
        db.flush()
        
        # Chunk the content
        chunks = self.chunk_text(fatwa_data['content'])
        
        # Prepare data for vector store
        chunk_ids = []
        chunk_texts = []
        chunk_metadatas = []
        
        for i, chunk_text in enumerate(chunks):
            chunk_id = f"{fatwa_data['fatwa_id']}_chunk_{i}"
            chunk_ids.append(chunk_id)
            chunk_texts.append(chunk_text)
            chunk_metadatas.append({
                "fatwa_id": fatwa_data['fatwa_id'],
                "title": fatwa_data['title'],
                "category": fatwa_data.get('category'),
                "source_name": fatwa_data['source_name'],
                "url": fatwa_data.get('url'),
                "page_or_time": fatwa_data.get('page_or_time'),
                "chunk_index": i
            })
            
            # Store chunk in database
            chunk = Chunk(
                chunk_id=chunk_id,
                fatwa_id=fatwa_data['fatwa_id'],
                content=chunk_text,
                metadata=chunk_metadatas[-1]
            )
            db.add(chunk)
        
        # Add to vector store
        vector_store.add_documents(
            texts=chunk_texts,
            metadatas=chunk_metadatas,
            ids=chunk_ids
        )
        
        db.commit()


processor = DocumentProcessor()
