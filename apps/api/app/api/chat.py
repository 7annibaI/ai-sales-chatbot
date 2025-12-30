"""Chat endpoint for user questions."""
import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_service import RAGService
from app.models.feedback import ChatSession

router = APIRouter()
rag_service = RAGService()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    db: Session = Depends(get_db)
):
    """
    Process user question and return answer with sources.
    """
    # Generate session ID if not provided
    session_id = request.session_id or str(uuid.uuid4())
    
    # Get answer from RAG service
    answer, sources, confidence, refusal_reason = rag_service.retrieve_and_answer(
        request.message,
        db
    )
    
    # Determine if this was a refusal
    was_refused = bool(refusal_reason) or confidence.value == "LOW"
    
    # Store chat session
    chat_session = ChatSession(
        session_id=session_id,
        user_message=request.message,
        answer=answer,
        confidence=confidence,
        was_refused=was_refused,
        refusal_reason=refusal_reason,
        sources_count=len(sources)
    )
    db.add(chat_session)
    db.commit()
    
    return ChatResponse(
        answer_ar=answer,
        sources=sources,
        confidence=confidence,
        refusal_reason=refusal_reason if refusal_reason else None,
        session_id=session_id
    )
