"""RAG service for question answering using LlamaIndex and Chroma."""
import os
from typing import List, Dict, Tuple
import chromadb
from chromadb.config import Settings as ChromaSettings
from llama_index.core import VectorStoreIndex, ServiceContext, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.llms.anthropic import Anthropic
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.fatwa import FatwaChunk
from app.schemas.chat import Source, ConfidenceLevel


class RAGService:
    """RAG service for answering questions using authenticated fatwas."""
    
    def __init__(self):
        """Initialize RAG service with Chroma and LlamaIndex."""
        self.chroma_client = None
        self.collection = None
        self.embed_model = None
        self.llm = None
        self.index = None
        self._initialize()
    
    def _initialize(self):
        """Initialize vector store and LLM."""
        # Initialize Chroma
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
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
        self.embed_model = HuggingFaceEmbedding(
            model_name=settings.EMBEDDING_MODEL
        )
        
        # Initialize LLM
        if settings.LLM_PROVIDER == "openai":
            self.llm = OpenAI(
                api_key=settings.LLM_API_KEY,
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE
            )
        elif settings.LLM_PROVIDER == "anthropic":
            self.llm = Anthropic(
                api_key=settings.LLM_API_KEY,
                model="claude-3-sonnet-20240229",
                temperature=settings.LLM_TEMPERATURE
            )
        
        # Setup vector store
        vector_store = ChromaVectorStore(chroma_collection=self.collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        service_context = ServiceContext.from_defaults(
            embed_model=self.embed_model,
            llm=self.llm
        )
        
        # Create index
        self.index = VectorStoreIndex.from_vector_store(
            vector_store,
            service_context=service_context
        )
    
    def _check_content_safety(self, question: str) -> Tuple[bool, str]:
        """
        Check if question contains harmful/sensitive content.
        Returns (is_safe, refusal_reason)
        """
        question_lower = question.lower()
        
        # Medical/legal keywords (in Arabic and English)
        sensitive_keywords = [
            "مرض", "علاج", "دواء", "طبيب", "medical", "medicine", "doctor",
            "قانون", "محكمة", "قاضي", "legal", "court", "lawyer",
            "انتحار", "suicide", "قتل", "kill", "إيذاء", "harm"
        ]
        
        for keyword in sensitive_keywords:
            if keyword in question_lower:
                if any(k in question_lower for k in ["انتحار", "suicide", "إيذاء", "harm", "قتل", "kill"]):
                    return False, "هذا السؤال يتعلق بموضوع حساس. يرجى طلب المساعدة من جهات مختصة."
                elif any(k in question_lower for k in ["مرض", "علاج", "دواء", "طبيب", "medical", "medicine", "doctor"]):
                    return False, "الأسئلة الطبية تحتاج استشارة طبيب مختص. يمكننا المساعدة في الجوانب الفقهية العامة فقط."
                elif any(k in question_lower for k in ["قانون", "محكمة", "قاضي", "legal", "court", "lawyer"]):
                    return False, "الأسئلة القانونية تحتاج استشارة محامٍ أو جهة قانونية رسمية."
        
        return True, ""
    
    def _calculate_confidence(self, scores: List[float]) -> ConfidenceLevel:
        """Calculate confidence level based on retrieval scores."""
        if not scores:
            return ConfidenceLevel.LOW
        
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        
        # High confidence: multiple high-scoring results
        if avg_score >= 0.75 and max_score >= 0.85:
            return ConfidenceLevel.HIGH
        # Medium confidence: decent scores
        elif avg_score >= 0.60 and max_score >= 0.70:
            return ConfidenceLevel.MEDIUM
        # Low confidence
        else:
            return ConfidenceLevel.LOW
    
    def retrieve_and_answer(
        self, 
        question: str, 
        db: Session
    ) -> Tuple[str, List[Source], ConfidenceLevel, str]:
        """
        Retrieve relevant fatwas and generate answer.
        Returns (answer, sources, confidence, refusal_reason)
        """
        # Check content safety
        is_safe, refusal_reason = self._check_content_safety(question)
        if not is_safe:
            return "", [], ConfidenceLevel.LOW, refusal_reason
        
        # Query vector store
        query_engine = self.index.as_query_engine(
            similarity_top_k=settings.TOP_K,
            response_mode="tree_summarize"
        )
        
        # Build Arabic-aware prompt
        prompt = f"""أنت مساعد متخصص في البحث في فتاوى الشيخ أحمد الخليلي.

قواعد الإجابة:
1. أجب فقط من المحتوى المسترجع، لا تضف معلومات من خارجه
2. إذا لم تجد إجابة واضحة، قل: "لم أجد فتوى صريحة في المصادر المتاحة"
3. استخدم اللغة العربية الفصحى
4. اجعل الإجابة واضحة ومباشرة
5. اذكر المصادر بدقة

السؤال: {question}

الإجابة:"""
        
        # Get response
        try:
            response = query_engine.query(prompt)
        except Exception as e:
            return "", [], ConfidenceLevel.LOW, "حدث خطأ في معالجة السؤال. يرجى المحاولة مرة أخرى."
        
        # Extract sources and scores
        sources = []
        scores = []
        
        if hasattr(response, 'source_nodes'):
            for node in response.source_nodes:
                # Get chunk from database
                embedding_id = node.node.id_
                chunk = db.query(FatwaChunk).filter(
                    FatwaChunk.embedding_id == embedding_id
                ).first()
                
                if chunk:
                    sources.append(Source(
                        title=chunk.fatwa.title,
                        source_name=chunk.fatwa.source_name,
                        url=chunk.fatwa.url,
                        page_or_time=chunk.page_or_time,
                        excerpt=chunk.chunk_text[:200] + "..." if len(chunk.chunk_text) > 200 else chunk.chunk_text
                    ))
                    
                    # Get similarity score
                    if hasattr(node, 'score'):
                        scores.append(node.score)
        
        # Calculate confidence
        confidence = self._calculate_confidence(scores)
        
        # Check if we should refuse
        answer_text = str(response)
        if not sources or confidence == ConfidenceLevel.LOW:
            return (
                "لم أجد فتوى صريحة في المصادر المتاحة. يمكنك إعادة صياغة السؤال أو البحث في فئة معينة.",
                sources,
                ConfidenceLevel.LOW,
                "low_confidence_or_no_sources"
            )
        
        # Check if answer indicates uncertainty
        uncertain_phrases = ["لم أجد", "لا أعلم", "غير متأكد", "ليس لدي"]
        if any(phrase in answer_text for phrase in uncertain_phrases):
            return (
                "لم أجد فتوى صريحة تجيب على هذا السؤال بالتحديد. يمكنك:",
                sources,
                ConfidenceLevel.LOW,
                "uncertain_answer"
            )
        
        return answer_text, sources, confidence, ""
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.collection.name
        }
