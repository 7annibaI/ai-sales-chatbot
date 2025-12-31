"""Feedback router for user feedback submission."""
import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.feedback import FeedbackRequest, FeedbackResponse
from app.models.feedback import Feedback, Rating

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackResponse)
async def submit_feedback(
    feedback_request: FeedbackRequest,
    db: Session = Depends(get_db)
):
    """
    Submit feedback on a chat response.
    
    Accepts thumbs up/down rating and optional note.
    """
    try:
        feedback = Feedback(
            session_id=feedback_request.session_id,
            message=feedback_request.message,
            rating=Rating(feedback_request.rating.value),
            note=feedback_request.note
        )
        db.add(feedback)
        db.commit()
        
        logger.info(f"Feedback submitted: {feedback_request.rating.value}")
        
        return FeedbackResponse(
            success=True,
            message="شكراً لملاحظاتك!"
        )
        
    except Exception as e:
        logger.error(f"Feedback submission error: {e}")
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="حدث خطأ أثناء حفظ ملاحظاتك."
        )
