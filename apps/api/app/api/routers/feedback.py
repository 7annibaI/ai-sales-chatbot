from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.api.schemas import FeedbackRequest
from app.db.session import get_db
from app.models.feedback import Feedback


router = APIRouter()


@router.post("/feedback")
def feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    db.add(
        Feedback(
            session_id=req.session_id[:64],
            message=req.message,
            rating=req.rating,
            note=req.note,
        )
    )
    db.commit()
    return {"status": "ok"}

