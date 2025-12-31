"""RAG service using LlamaIndex and Chroma."""
import os
import logging
from typing import List, Optional, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.schemas.chat import Source, ConfidenceLevel

logger = logging.getLogger(__name__)
settings = get_settings()


class RAGService:
    """RAG service for fatwa retrieval and answer generation."""
    
    _instance: Optional["RAGService"] = None
    
    def __new__(cls):
        """Singleton pattern for RAG service."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize RAG service."""
        if self._initialized:
            return
        
        self._initialized = True
        self._init_embedding_model()
        self._init_chroma()
    
    def _init_embedding_model(self):
        """Initialize the embedding model."""
        logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
        try:
            self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _init_chroma(self):
        """Initialize Chroma vector database."""
        persist_dir = settings.CHROMA_PERSIST_DIR
        os.makedirs(persist_dir, exist_ok=True)
        
        logger.info(f"Initializing Chroma at: {persist_dir}")
        self.chroma_client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        
        # Get or create the fatwa collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="fatwas",
            metadata={"description": "Sheikh Ahmed Al-Khalili fatwas"}
        )
        logger.info(f"Chroma collection initialized with {self.collection.count()} documents")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for text."""
        return self.embedding_model.encode(text).tolist()
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        return self.embedding_model.encode(texts).tolist()
    
    def add_chunks(
        self,
        chunks: List[str],
        metadatas: List[dict],
        ids: List[str]
    ) -> None:
        """Add chunks to the vector database."""
        if not chunks:
            return
        
        embeddings = self.embed_texts(chunks)
        self.collection.add(
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Added {len(chunks)} chunks to vector database")
    
    def delete_by_fatwa_id(self, fatwa_id: int) -> None:
        """Delete all chunks for a fatwa."""
        try:
            # Get all chunk IDs for this fatwa
            results = self.collection.get(
                where={"fatwa_id": fatwa_id}
            )
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks for fatwa {fatwa_id}")
        except Exception as e:
            logger.error(f"Error deleting chunks for fatwa {fatwa_id}: {e}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = None
    ) -> Tuple[List[dict], List[float]]:
        """Retrieve relevant chunks for a query."""
        if top_k is None:
            top_k = settings.RAG_TOP_K
        
        query_embedding = self.embed_text(query)
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        if not results["documents"] or not results["documents"][0]:
            return [], []
        
        chunks = []
        scores = []
        
        for i, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            # Chroma returns distances, convert to similarity (1 - distance for cosine)
            distance = results["distances"][0][i] if results["distances"] else 1.0
            similarity = max(0, 1 - distance)  # Convert distance to similarity
            
            chunks.append({
                "content": doc,
                "metadata": metadata,
                "score": similarity
            })
            scores.append(similarity)
        
        return chunks, scores
    
    def _check_safety(self, query: str) -> Tuple[bool, Optional[str]]:
        """Check if query passes safety filters."""
        # Keywords that indicate medical/legal/personal disputes
        medical_keywords = ["علاج", "دواء", "مرض", "طبيب", "مستشفى", "جراحة"]
        legal_keywords = ["محكمة", "قضية", "محامي", "قانون", "شرطة"]
        harm_keywords = ["انتحار", "قتل", "عنف", "إيذاء", "تعذيب"]
        
        query_lower = query.lower()
        
        # Check for harmful content
        for keyword in harm_keywords:
            if keyword in query_lower:
                return False, "لا يمكنني المساعدة في هذا الموضوع. إذا كنت تمر بأزمة، يرجى التواصل مع جهات الدعم المختصة."
        
        # Check for medical advice seeking (only if clearly asking for medical advice)
        medical_advice_phrases = ["ما العلاج", "كيف أعالج", "هل أتناول"]
        for phrase in medical_advice_phrases:
            if phrase in query_lower:
                return False, "للاستفسارات الطبية، يرجى مراجعة طبيب مختص. يمكنني المساعدة في الأسئلة الشرعية المتعلقة بالمرض والعلاج."
        
        return True, None
    
    def _calculate_confidence(self, scores: List[float]) -> ConfidenceLevel:
        """Calculate confidence level based on retrieval scores."""
        if not scores:
            return ConfidenceLevel.LOW
        
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        
        if max_score > 0.7 and avg_score > 0.5:
            return ConfidenceLevel.HIGH
        elif max_score > 0.5 and avg_score > 0.3:
            return ConfidenceLevel.MEDIUM
        else:
            return ConfidenceLevel.LOW
    
    def generate_answer(
        self,
        query: str,
        session_id: Optional[str] = None
    ) -> dict:
        """Generate answer from retrieved context."""
        # Safety check
        is_safe, safety_message = self._check_safety(query)
        if not is_safe:
            return {
                "answer_ar": safety_message,
                "sources": [],
                "confidence": ConfidenceLevel.LOW,
                "refusal_reason": "safety_filter",
                "session_id": session_id
            }
        
        # Retrieve relevant chunks
        chunks, scores = self.retrieve(query)
        
        # Check if we have relevant results
        if not chunks or max(scores) < settings.RAG_CONFIDENCE_THRESHOLD:
            return {
                "answer_ar": "لم أجد فتوى صريحة في المصادر المتاحة. يمكنك تجربة صياغة السؤال بشكل مختلف أو البحث عن موضوع قريب.",
                "sources": [],
                "confidence": ConfidenceLevel.LOW,
                "refusal_reason": "no_match",
                "session_id": session_id
            }
        
        # Build sources list
        sources = []
        for chunk in chunks:
            metadata = chunk["metadata"]
            sources.append(Source(
                title=metadata.get("title", "فتوى"),
                source_name=metadata.get("source_name", "مصدر غير معروف"),
                url=metadata.get("url"),
                page_or_time=metadata.get("page_or_time"),
                excerpt=chunk["content"][:500] + "..." if len(chunk["content"]) > 500 else chunk["content"],
                relevance_score=chunk["score"]
            ))
        
        # Calculate confidence
        confidence = self._calculate_confidence(scores)
        
        # Generate answer by combining context
        # In production, this would use an LLM to generate a natural response
        # For now, we provide the most relevant excerpt as the answer
        answer = self._compose_answer(query, chunks)
        
        return {
            "answer_ar": answer,
            "sources": sources,
            "confidence": confidence,
            "refusal_reason": None,
            "session_id": session_id
        }
    
    def _compose_answer(self, query: str, chunks: List[dict]) -> str:
        """Compose answer from retrieved chunks."""
        if not chunks:
            return "لم يتم العثور على معلومات ذات صلة."
        
        # Get the best chunk
        best_chunk = chunks[0]
        content = best_chunk["content"]
        metadata = best_chunk["metadata"]
        
        # Format answer with source attribution
        source_info = metadata.get("source_name", "")
        page_info = metadata.get("page_or_time", "")
        
        answer_parts = []
        answer_parts.append(f"بناءً على فتاوى الشيخ أحمد الخليلي:")
        answer_parts.append("")
        answer_parts.append(content)
        
        if source_info:
            attribution = f"\n\n📚 المصدر: {source_info}"
            if page_info:
                attribution += f" - {page_info}"
            answer_parts.append(attribution)
        
        return "\n".join(answer_parts)
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the vector collection."""
        return {
            "total_chunks": self.collection.count(),
            "embedding_model": settings.EMBEDDING_MODEL
        }
    
    def clear_collection(self) -> None:
        """Clear all documents from the collection."""
        # Delete and recreate collection
        self.chroma_client.delete_collection("fatwas")
        self.collection = self.chroma_client.get_or_create_collection(
            name="fatwas",
            metadata={"description": "Sheikh Ahmed Al-Khalili fatwas"}
        )
        logger.info("Vector collection cleared")


# Global instance
def get_rag_service() -> RAGService:
    """Get the RAG service instance."""
    return RAGService()
