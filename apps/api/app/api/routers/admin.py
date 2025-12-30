from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_admin
from app.api.schemas import (
    AdminFailureItem,
    AdminFatwaDetail,
    AdminFatwaItem,
    AdminLoginRequest,
    AdminLoginResponse,
    ReindexResponse,
    UploadResponse,
)
from app.core.security import create_admin_token, verify_password
from app.db.session import get_db
from app.models.admin import AdminUser
from app.models.chunk import Chunk
from app.models.failure import FailedQuestion
from app.models.fatwa import Fatwa


router = APIRouter(prefix="/admin", tags=["admin"])


@router.post("/login", response_model=AdminLoginResponse)
def admin_login(req: AdminLoginRequest, db: Session = Depends(get_db)):
    admin = db.scalar(select(AdminUser).where(AdminUser.email == req.email))
    if not admin or not verify_password(req.password, admin.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return AdminLoginResponse(token=create_admin_token(admin.id, admin.role))


def _do_ingest(path: Path) -> None:
    from app.ingestion.service import ingest_path

    ingest_path(path)


@router.post("/upload", response_model=UploadResponse)
def upload_source(
    background: BackgroundTasks,
    _admin: AdminUser = Depends(require_admin),
    file: UploadFile = File(...),
):
    suffix = Path(file.filename or "upload").suffix.lower()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file.file.read())
        tmp_path = Path(tmp.name)

    job_id = tmp_path.stem
    background.add_task(_do_ingest, tmp_path)
    return UploadResponse(job_id=job_id)


@router.post("/reindex", response_model=ReindexResponse)
def reindex(background: BackgroundTasks, _admin: AdminUser = Depends(require_admin)):
    from app.ingestion.service import reindex_all

    background.add_task(reindex_all)
    return ReindexResponse(status="started")


@router.get("/fatwas", response_model=list[AdminFatwaItem])
def list_fatwas(_admin: AdminUser = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.scalars(select(Fatwa).order_by(Fatwa.created_at.desc()).limit(200)).all()
    return [
        AdminFatwaItem(
            id=f.id,
            fatwa_uid=f.fatwa_uid,
            title=f.title,
            category=f.category,
            source_name=f.source_name,
            url=f.url,
            page_or_time=f.page_or_time,
            created_at=f.created_at,
        )
        for f in rows
    ]


@router.get("/fatwas/{fatwa_id}", response_model=AdminFatwaDetail)
def fatwa_detail(
    fatwa_id: int,
    _admin: AdminUser = Depends(require_admin),
    db: Session = Depends(get_db),
):
    f = db.get(Fatwa, fatwa_id)
    if not f:
        raise HTTPException(status_code=404, detail="Not found")
    chunks = (
        db.scalars(select(Chunk).where(Chunk.fatwa_id == f.id).order_by(Chunk.chunk_index.asc()))
        .all()
    )
    return AdminFatwaDetail(
        id=f.id,
        fatwa_uid=f.fatwa_uid,
        title=f.title,
        category=f.category,
        source_name=f.source_name,
        url=f.url,
        page_or_time=f.page_or_time,
        created_at=f.created_at,
        content_text=f.content_text,
        chunks=[
            {
                "id": c.id,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "title": c.title,
                "category": c.category,
                "source_name": c.source_name,
                "url": c.url,
                "page_or_time": c.page_or_time,
                "chroma_id": c.chroma_id,
                "created_at": c.created_at,
            }
            for c in chunks
        ],
    )


@router.get("/failures", response_model=list[AdminFailureItem])
def failures(_admin: AdminUser = Depends(require_admin), db: Session = Depends(get_db)):
    rows = db.scalars(select(FailedQuestion).order_by(FailedQuestion.created_at.desc()).limit(200)).all()
    return [
        AdminFailureItem(
            id=r.id,
            session_id=r.session_id,
            message=r.message,
            refusal_reason=r.refusal_reason,
            confidence=r.confidence,
            created_at=r.created_at,
        )
        for r in rows
    ]

