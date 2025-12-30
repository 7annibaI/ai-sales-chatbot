"""Chat router for user interactions."""
import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
import time
from collections import defaultdict

from app.core.config import get_settings
from app.core.database import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_service import get_rag_service
from app.models.feedback import FailedQuestion

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/chat", tags=["chat"])

# Simple in-memory rate limiting
rate_limit_store: dict = defaultdict(list)


def check_rate_limit(client_ip: str) -> bool:
    """Check if client has exceeded rate limit."""
    now = time.time()
    window = settings.RATE_LIMIT_WINDOW
    max_requests = settings.RATE_LIMIT_REQUESTS
    
    # Clean old entries
    rate_limit_store[client_ip] = [
        t for t in rate_limit_store[client_ip] 
        if now - t < window
    ]
    
    if len(rate_limit_store[client_ip]) >= max_requests:
        return False
    
    rate_limit_store[client_ip].append(now)
    return True


@router.post("", response_model=ChatResponse)
async def chat(
    request: Request,
    chat_request: ChatRequest,
    db: Session = Depends(get_db)
):
    """
    Chat endpoint for asking questions about fatwas.
    
    Returns an answer with citations from authenticated sources.
    """
    # Rate limiting
    client_ip = request.client.host if request.client else "unknown"
    if not check_rate_limit(client_ip):
        raise HTTPException(
            status_code=429,
            detail="تم تجاوز الحد المسموح من الطلبات. يرجى الانتظار قليلاً."
        )
    
    try:
        rag_service = get_rag_service()
        result = rag_service.generate_answer(
            query=chat_request.message,
            session_id=chat_request.session_id
        )
        
        # Log failed questions for admin review
        if result.get("refusal_reason"):
            failed_question = FailedQuestion(
                session_id=chat_request.session_id,
                question=chat_request.message,
                reason=result["refusal_reason"],
                confidence_score=None
            )
            db.add(failed_question)
            db.commit()
        
        return ChatResponse(
            answer_ar=result["answer_ar"],
            sources=result["sources"],
            confidence=result["confidence"],
            refusal_reason=result.get("refusal_reason"),
            session_id=result.get("session_id")
        )
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(
            status_code=500,
            detail="حدث خطأ أثناء معالجة سؤالك. يرجى المحاولة مرة أخرى."
        )


@router.get("/health")
async def health_check():
    """Health check endpoint."""
    rag_service = get_rag_service()
    stats = rag_service.get_collection_stats()
    return {
        "status": "healthy",
        "vector_db": stats
    }
