from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from database import get_db, Feedback
from typing import Optional

router = APIRouter()

class FeedbackRequest(BaseModel):
    session_id: str
    message: str
    rating: str # 'up' or 'down'
    note: Optional[str] = None

@router.post("/")
async def submit_feedback(feedback: FeedbackRequest, db: AsyncSession = Depends(get_db)):
    new_feedback = Feedback(
        session_id=feedback.session_id,
        message=feedback.message,
        rating=feedback.rating,
        note=feedback.note
    )
    db.add(new_feedback)
    await db.commit()
    return {"status": "success"}
