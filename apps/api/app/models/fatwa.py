from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class Fatwa(Base):
    __tablename__ = "fatwas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fatwa_uid: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)

    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    category: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    source_name: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    page_or_time: Mapped[str | None] = mapped_column(String(64), nullable=True)

    content_text: Mapped[str] = mapped_column(Text, nullable=False, default="")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    chunks = relationship("Chunk", back_populates="fatwa", cascade="all, delete-orphan")

