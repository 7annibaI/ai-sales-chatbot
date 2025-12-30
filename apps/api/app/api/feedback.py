"""Feedback endpoint for user ratings."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.feedback import FeedbackRequest, FeedbackResponse
from app.models.feedback import Feedback, ChatSession

router = APIRouter()


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    db: Session = Depends(get_db)
):
    """
    Submit user feedback for a chat response.
    """
    # Verify session exists
    session = db.query(ChatSession).filter(
        ChatSession.session_id == request.session_id
    ).first()
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Create feedback record
    feedback = Feedback(
        session_id=request.session_id,
        rating=request.rating,
        note=request.note
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    
    return FeedbackResponse(
        message="شكراً على ملاحظاتك",
        feedback_id=feedback.id
    )
