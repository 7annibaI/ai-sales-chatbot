"""Ingestion service for processing and indexing fatwa documents."""
import json
import uuid
from typing import List, Dict, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from pypdf import PdfReader
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer

from app.core.config import settings
from app.models.fatwa import Fatwa, FatwaChunk


class IngestionService:
    """Service for ingesting and indexing fatwa documents."""
    
    def __init__(self):
        """Initialize ingestion service."""
        self.chroma_client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection("fatwas")
        except:
            self.collection = self.chroma_client.create_collection(
                "fatwas",
                metadata={"hnsw:space": "cosine"}
            )
        
        # Initialize embedding model
        self.embed_model = SentenceTransformer(settings.EMBEDDING_MODEL)
    
    def _extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    
    def _extract_text_from_json(self, file_path: str) -> List[Dict]:
        """Extract structured fatwas from JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Expecting format: [{"title": "", "category": "", "source_name": "", "text": "", ...}]
        return data if isinstance(data, list) else [data]
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap."""
        # Simple word-based chunking
        words = text.split()
        chunks = []
        
        chunk_size_words = settings.CHUNK_SIZE
        overlap_words = settings.CHUNK_OVERLAP
        
        for i in range(0, len(words), chunk_size_words - overlap_words):
            chunk = " ".join(words[i:i + chunk_size_words])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def _embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        """Generate embeddings for chunks."""
        embeddings = self.embed_model.encode(chunks, convert_to_numpy=True)
        return embeddings.tolist()
    
    def ingest_json_file(self, file_path: str, db: Session) -> int:
        """
        Ingest fatwas from JSON file.
        Returns number of fatwas processed.
        """
        fatwas_data = self._extract_text_from_json(file_path)
        count = 0
        
        for fatwa_data in fatwas_data:
            # Create Fatwa record
            fatwa = Fatwa(
                title=fatwa_data.get("title", "عنوان غير محدد"),
                category=fatwa_data.get("category"),
                source_name=fatwa_data.get("source_name", "مصدر غير محدد"),
                url=fatwa_data.get("url"),
                original_text=fatwa_data.get("text", ""),
                metadata=json.dumps(fatwa_data.get("metadata", {}), ensure_ascii=False)
            )
            db.add(fatwa)
            db.flush()  # Get fatwa.id
            
            # Chunk the text
            chunks = self._chunk_text(fatwa.original_text)
            
            # Generate embeddings
            embeddings = self._embed_chunks(chunks)
            
            # Store chunks in Chroma and database
            chunk_ids = []
            chunk_metadatas = []
            
            for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
                embedding_id = f"fatwa_{fatwa.id}_chunk_{idx}"
                
                # Create chunk record
                chunk = FatwaChunk(
                    fatwa_id=fatwa.id,
                    chunk_text=chunk_text,
                    chunk_index=idx,
                    page_or_time=fatwa_data.get("page_or_time"),
                    embedding_id=embedding_id
                )
                db.add(chunk)
                
                chunk_ids.append(embedding_id)
                chunk_metadatas.append({
                    "fatwa_id": str(fatwa.id),
                    "title": fatwa.title,
                    "category": fatwa.category or "",
                    "source_name": fatwa.source_name,
                    "chunk_index": str(idx)
                })
            
            # Add to Chroma
            if chunks:
                self.collection.add(
                    ids=chunk_ids,
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=chunk_metadatas
                )
            
            count += 1
        
        db.commit()
        return count
    
    def ingest_pdf_file(
        self, 
        file_path: str, 
        db: Session,
        title: str,
        source_name: str,
        category: Optional[str] = None,
        url: Optional[str] = None
    ) -> int:
        """
        Ingest fatwa from PDF file.
        Returns number of fatwas processed (1).
        """
        # Extract text
        text = self._extract_text_from_pdf(file_path)
        
        # Create Fatwa record
        fatwa = Fatwa(
            title=title,
            category=category,
            source_name=source_name,
            url=url,
            original_text=text,
            metadata=json.dumps({"file_type": "pdf"}, ensure_ascii=False)
        )
        db.add(fatwa)
        db.flush()
        
        # Chunk the text
        chunks = self._chunk_text(text)
        
        # Generate embeddings
        embeddings = self._embed_chunks(chunks)
        
        # Store chunks
        chunk_ids = []
        chunk_metadatas = []
        
        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            embedding_id = f"fatwa_{fatwa.id}_chunk_{idx}"
            
            chunk = FatwaChunk(
                fatwa_id=fatwa.id,
                chunk_text=chunk_text,
                chunk_index=idx,
                embedding_id=embedding_id
            )
            db.add(chunk)
            
            chunk_ids.append(embedding_id)
            chunk_metadatas.append({
                "fatwa_id": str(fatwa.id),
                "title": fatwa.title,
                "category": fatwa.category or "",
                "source_name": fatwa.source_name,
                "chunk_index": str(idx)
            })
        
        # Add to Chroma
        if chunks:
            self.collection.add(
                ids=chunk_ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=chunk_metadatas
            )
        
        db.commit()
        return 1
    
    def ingest_text_file(
        self, 
        file_path: str, 
        db: Session,
        title: str,
        source_name: str,
        category: Optional[str] = None,
        url: Optional[str] = None
    ) -> int:
        """
        Ingest fatwa from plain text file.
        Returns number of fatwas processed (1).
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Create Fatwa record
        fatwa = Fatwa(
            title=title,
            category=category,
            source_name=source_name,
            url=url,
            original_text=text,
            metadata=json.dumps({"file_type": "text"}, ensure_ascii=False)
        )
        db.add(fatwa)
        db.flush()
        
        # Chunk the text
        chunks = self._chunk_text(text)
        
        # Generate embeddings
        embeddings = self._embed_chunks(chunks)
        
        # Store chunks
        chunk_ids = []
        chunk_metadatas = []
        
        for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
            embedding_id = f"fatwa_{fatwa.id}_chunk_{idx}"
            
            chunk = FatwaChunk(
                fatwa_id=fatwa.id,
                chunk_text=chunk_text,
                chunk_index=idx,
                embedding_id=embedding_id
            )
            db.add(chunk)
            
            chunk_ids.append(embedding_id)
            chunk_metadatas.append({
                "fatwa_id": str(fatwa.id),
                "title": fatwa.title,
                "category": fatwa.category or "",
                "source_name": fatwa.source_name,
                "chunk_index": str(idx)
            })
        
        # Add to Chroma
        if chunks:
            self.collection.add(
                ids=chunk_ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=chunk_metadatas
            )
        
        db.commit()
        return 1
    
    def reindex_all(self, db: Session) -> int:
        """
        Reindex all fatwas in database.
        Returns number of fatwas reindexed.
        """
        # Clear existing collection
        self.chroma_client.delete_collection("fatwas")
        self.collection = self.chroma_client.create_collection(
            "fatwas",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Get all fatwas
        fatwas = db.query(Fatwa).all()
        count = 0
        
        for fatwa in fatwas:
            # Delete existing chunks
            db.query(FatwaChunk).filter(FatwaChunk.fatwa_id == fatwa.id).delete()
            
            # Re-chunk
            chunks = self._chunk_text(fatwa.original_text)
            embeddings = self._embed_chunks(chunks)
            
            # Store new chunks
            chunk_ids = []
            chunk_metadatas = []
            
            for idx, (chunk_text, embedding) in enumerate(zip(chunks, embeddings)):
                embedding_id = f"fatwa_{fatwa.id}_chunk_{idx}"
                
                chunk = FatwaChunk(
                    fatwa_id=fatwa.id,
                    chunk_text=chunk_text,
                    chunk_index=idx,
                    embedding_id=embedding_id
                )
                db.add(chunk)
                
                chunk_ids.append(embedding_id)
                chunk_metadatas.append({
                    "fatwa_id": str(fatwa.id),
                    "title": fatwa.title,
                    "category": fatwa.category or "",
                    "source_name": fatwa.source_name,
                    "chunk_index": str(idx)
                })
            
            # Add to Chroma
            if chunks:
                self.collection.add(
                    ids=chunk_ids,
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=chunk_metadatas
                )
            
            count += 1
        
        db.commit()
        return count
