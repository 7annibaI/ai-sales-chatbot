from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class FailedQuestion(Base):
    __tablename__ = "failed_questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    refusal_reason: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")
    confidence: Mapped[str] = mapped_column(String(16), nullable=False, default="LOW")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

