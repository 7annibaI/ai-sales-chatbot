from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)


class ChatSource(BaseModel):
    title: str
    source_name: str
    url: str | None = None
    page_or_time: str | None = None
    excerpt: str


class ChatResponse(BaseModel):
    answer_ar: str
    sources: list[ChatSource]
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    disclaimer: str
    refusal_reason: str | None = None


class FeedbackRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=4000)
    rating: Literal["up", "down"]
    note: str | None = Field(default=None, max_length=2000)


class AdminLoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=6, max_length=200)


class AdminLoginResponse(BaseModel):
    token: str


class AdminFatwaItem(BaseModel):
    id: int
    fatwa_uid: str
    title: str
    category: str
    source_name: str
    url: str | None
    page_or_time: str | None
    created_at: datetime


class AdminChunkItem(BaseModel):
    id: int
    chunk_index: int
    text: str
    title: str
    category: str
    source_name: str
    url: str | None
    page_or_time: str | None
    chroma_id: str
    created_at: datetime


class AdminFatwaDetail(AdminFatwaItem):
    content_text: str
    chunks: list[AdminChunkItem]


class AdminFailureItem(BaseModel):
    id: int
    session_id: str
    message: str
    refusal_reason: str
    confidence: str
    created_at: datetime


class UploadResponse(BaseModel):
    job_id: str


class ReindexResponse(BaseModel):
    status: str

