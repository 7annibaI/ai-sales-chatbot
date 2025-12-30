"""RAG service - main logic for question answering."""
from typing import List, Dict, Any, Optional
from app.rag.vector_store import vector_store
from app.rag.llm import llm_provider
from app.config import settings
from packages.shared.src.types import ConfidenceLevel, Source, ChatResponse
from sqlalchemy.orm import Session
from app.models import FailedQuestion


class RAGService:
    """RAG service for answering questions."""
    
    DISCLAIMER = "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."
    
    def __init__(self):
        self.min_score = settings.RAG_MIN_SCORE
        self.top_k = settings.RAG_TOP_K
    
    def check_safety(self, question: str) -> Optional[str]:
        """Check if question should be refused for safety reasons."""
        question_lower = question.lower()
        
        # Check for harmful content
        harmful_keywords = [
            "انتحار", "قتل نفس", "إيذاء", "عنف",
            "كيف أقتل", "كيف أموت", "أريد أن أموت"
        ]
        for keyword in harmful_keywords:
            if keyword in question_lower:
                return "لا يمكنني تقديم معلومات حول إيذاء النفس أو الآخرين. يرجى التواصل مع جهة مختصة للحصول على المساعدة."
        
        # Check for personal legal/medical disputes
        dispute_keywords = [
            "قضية", "دعوى", "محكمة", "طبيب", "تشخيص", "علاج طبي"
        ]
        for keyword in dispute_keywords:
            if keyword in question_lower:
                return "للأسئلة القانونية أو الطبية المعقدة، يرجى استشارة جهة مختصة رسمية."
        
        return None
    
    def answer_question(
        self,
        question: str,
        session_id: Optional[str] = None,
        db: Optional[Session] = None
    ) -> ChatResponse:
        """Answer a question using RAG."""
        # Safety check
        safety_refusal = self.check_safety(question)
        if safety_refusal:
            if db:
                failed_q = FailedQuestion(
                    session_id=session_id,
                    message=question,
                    refusal_reason=safety_refusal,
                    confidence="LOW"
                )
                db.add(failed_q)
                db.commit()
            return ChatResponse(
                answer_ar=safety_refusal,
                sources=[],
                confidence=ConfidenceLevel.LOW,
                disclaimer=self.DISCLAIMER,
                refusal_reason=safety_refusal
            )
        
        # Search vector store
        results = vector_store.search(
            query_text=question,
            n_results=self.top_k,
            min_score=self.min_score
        )
        
        # Check if we have results
        if not results:
            refusal_msg = "لم أجد فتوى صريحة في المصادر المتاحة. يرجى إعادة صياغة السؤال أو البحث عن موضوع آخر."
            if db:
                failed_q = FailedQuestion(
                    session_id=session_id,
                    message=question,
                    refusal_reason=refusal_msg,
                    confidence="LOW"
                )
                db.add(failed_q)
                db.commit()
            return ChatResponse(
                answer_ar=refusal_msg,
                sources=[],
                confidence=ConfidenceLevel.LOW,
                disclaimer=self.DISCLAIMER,
                refusal_reason=refusal_msg
            )
        
        # Determine confidence based on similarity scores
        avg_similarity = sum(r.get('similarity', 0) for r in results) / len(results)
        if avg_similarity >= 0.7:
            confidence = ConfidenceLevel.HIGH
        elif avg_similarity >= 0.5:
            confidence = ConfidenceLevel.MEDIUM
        else:
            confidence = ConfidenceLevel.LOW
        
        # If low confidence, refuse
        if confidence == ConfidenceLevel.LOW:
            refusal_msg = "لم أجد فتوى صريحة في المصادر المتاحة. يرجى إعادة صياغة السؤال."
            if db:
                failed_q = FailedQuestion(
                    session_id=session_id,
                    message=question,
                    refusal_reason=refusal_msg,
                    confidence="LOW"
                )
                db.add(failed_q)
                db.commit()
            return ChatResponse(
                answer_ar=refusal_msg,
                sources=[],
                confidence=confidence,
                disclaimer=self.DISCLAIMER,
                refusal_reason=refusal_msg
            )
        
        # Generate answer using LLM
        try:
            answer = llm_provider.generate_answer(
                question=question,
                context_chunks=results,
                language="ar"
            )
        except Exception as e:
            # Fallback if LLM fails
            answer = "عذراً، حدث خطأ في معالجة السؤال. يرجى المحاولة مرة أخرى."
            if db:
                failed_q = FailedQuestion(
                    session_id=session_id,
                    message=question,
                    refusal_reason=str(e),
                    confidence="LOW"
                )
                db.add(failed_q)
                db.commit()
            return ChatResponse(
                answer_ar=answer,
                sources=[],
                confidence=ConfidenceLevel.LOW,
                disclaimer=self.DISCLAIMER,
                refusal_reason="خطأ في معالجة السؤال"
            )
        
        # Build sources
        sources = []
        for result in results:
            metadata = result.get('metadata', {})
            sources.append(Source(
                title=metadata.get('title', 'غير محدد'),
                source_name=metadata.get('source_name', 'غير محدد'),
                url=metadata.get('url'),
                page_or_time=metadata.get('page_or_time'),
                excerpt=result.get('content', '')[:200] + '...'
            ))
        
        return ChatResponse(
            answer_ar=answer,
            sources=sources,
            confidence=confidence,
            disclaimer=self.DISCLAIMER,
            refusal_reason=None
        )


rag_service = RAGService()
