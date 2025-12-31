"""Admin router for authentication and management."""
import os
import uuid
import logging
import shutil
from typing import List
from datetime import timedelta
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import (
    verify_password,
    get_password_hash,
    create_access_token,
    get_current_admin
)
from app.schemas.admin import (
    LoginRequest,
    LoginResponse,
    UploadResponse,
    ReindexResponse,
    FatwaListItem,
    FatwaDetail,
    FatwaChunkResponse,
)
from app.schemas.feedback import FailedQuestionResponse
from app.models.user import User
from app.models.fatwa import Fatwa, FatwaChunk
from app.models.feedback import FailedQuestion
from app.services.ingestion_service import IngestionService
from app.services.rag_service import get_rag_service

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/admin", tags=["admin"])

# Temp upload directory
UPLOAD_DIR = "/tmp/futwa_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/login", response_model=LoginResponse)
async def admin_login(
    login_request: LoginRequest,
    db: Session = Depends(get_db)
):
    """Admin login endpoint."""
    user = db.query(User).filter(User.email == login_request.email).first()
    
    if not user or not verify_password(login_request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="البريد الإلكتروني أو كلمة المرور غير صحيحة"
        )
    
    if not user.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="صلاحيات المسؤول مطلوبة"
        )
    
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="الحساب معطل"
        )
    
    # Create access token
    access_token = create_access_token(
        data={
            "sub": str(user.id),
            "email": user.email,
            "is_admin": user.is_admin
        },
        expires_delta=timedelta(hours=settings.JWT_EXPIRATION_HOURS)
    )
    
    return LoginResponse(
        token=access_token,
        expires_in=settings.JWT_EXPIRATION_HOURS * 3600
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_source(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Upload a fatwa source file (PDF, JSON, or text)."""
    # Validate file type
    allowed_extensions = [".pdf", ".json", ".txt", ".md"]
    ext = os.path.splitext(file.filename)[1].lower()
    
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"نوع الملف غير مدعوم. الأنواع المدعومة: {', '.join(allowed_extensions)}"
        )
    
    # Generate job ID
    job_id = str(uuid.uuid4())
    
    try:
        # Save file temporarily
        file_path = os.path.join(UPLOAD_DIR, f"{job_id}_{file.filename}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process file
        ingestion_service = IngestionService(db)
        fatwas = ingestion_service.ingest_file(file_path)
        
        # Clean up temp file
        os.remove(file_path)
        
        return UploadResponse(
            job_id=job_id,
            status="completed",
            message=f"تم استيراد {len(fatwas)} فتوى بنجاح"
        )
        
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"حدث خطأ أثناء معالجة الملف: {str(e)}"
        )


@router.post("/reindex", response_model=ReindexResponse)
async def reindex_fatwas(
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Reindex all fatwas in the vector database."""
    try:
        ingestion_service = IngestionService(db)
        chunks_count = ingestion_service.reindex_all()
        
        return ReindexResponse(
            status="completed",
            message="تم إعادة الفهرسة بنجاح",
            chunks_count=chunks_count
        )
        
    except Exception as e:
        logger.error(f"Reindex error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"حدث خطأ أثناء إعادة الفهرسة: {str(e)}"
        )


@router.get("/fatwas", response_model=List[FatwaListItem])
async def list_fatwas(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """List all fatwas with pagination."""
    fatwas = db.query(Fatwa).offset(skip).limit(limit).all()
    
    result = []
    for fatwa in fatwas:
        chunks_count = db.query(func.count(FatwaChunk.id)).filter(
            FatwaChunk.fatwa_id == fatwa.id
        ).scalar()
        
        result.append(FatwaListItem(
            id=fatwa.id,
            title=fatwa.title,
            title_ar=fatwa.title_ar,
            category=fatwa.category.value if fatwa.category else "general",
            source_name=fatwa.source_name,
            source_type=fatwa.source_type,
            created_at=fatwa.created_at,
            chunks_count=chunks_count
        ))
    
    return result


@router.get("/fatwas/{fatwa_id}", response_model=FatwaDetail)
async def get_fatwa(
    fatwa_id: int,
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Get detailed view of a fatwa including chunks."""
    fatwa = db.query(Fatwa).filter(Fatwa.id == fatwa_id).first()
    
    if not fatwa:
        raise HTTPException(
            status_code=404,
            detail="الفتوى غير موجودة"
        )
    
    chunks = db.query(FatwaChunk).filter(
        FatwaChunk.fatwa_id == fatwa_id
    ).order_by(FatwaChunk.chunk_index).all()
    
    return FatwaDetail(
        id=fatwa.id,
        title=fatwa.title,
        title_ar=fatwa.title_ar,
        content=fatwa.content,
        category=fatwa.category.value if fatwa.category else "general",
        source_name=fatwa.source_name,
        source_type=fatwa.source_type,
        url=fatwa.url,
        page_or_time=fatwa.page_or_time,
        created_at=fatwa.created_at,
        updated_at=fatwa.updated_at,
        chunks=[
            FatwaChunkResponse(
                id=chunk.id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                vector_id=chunk.vector_id
            ) for chunk in chunks
        ]
    )


@router.delete("/fatwas/{fatwa_id}")
async def delete_fatwa(
    fatwa_id: int,
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Delete a fatwa and its chunks."""
    ingestion_service = IngestionService(db)
    deleted = ingestion_service.delete_fatwa(fatwa_id)
    
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="الفتوى غير موجودة"
        )
    
    return {"message": "تم حذف الفتوى بنجاح"}


@router.get("/failures", response_model=List[FailedQuestionResponse])
async def get_failed_questions(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Get list of failed/refused questions."""
    failed = db.query(FailedQuestion).order_by(
        FailedQuestion.created_at.desc()
    ).offset(skip).limit(limit).all()
    
    return [
        FailedQuestionResponse(
            id=f.id,
            session_id=f.session_id,
            question=f.question,
            reason=f.reason,
            confidence_score=f.confidence_score,
            created_at=f.created_at,
            resolved=f.resolved,
            resolution_note=f.resolution_note
        ) for f in failed
    ]


@router.get("/stats")
async def get_stats(
    db: Session = Depends(get_db),
    admin: dict = Depends(get_current_admin)
):
    """Get system statistics."""
    rag_service = get_rag_service()
    vector_stats = rag_service.get_collection_stats()
    
    fatwas_count = db.query(func.count(Fatwa.id)).scalar()
    chunks_count = db.query(func.count(FatwaChunk.id)).scalar()
    failed_count = db.query(func.count(FailedQuestion.id)).filter(
        FailedQuestion.resolved.is_(None)
    ).scalar()
    
    return {
        "fatwas_count": fatwas_count,
        "chunks_count": chunks_count,
        "vector_chunks": vector_stats["total_chunks"],
        "unresolved_failures": failed_count,
        "embedding_model": vector_stats["embedding_model"]
    }
