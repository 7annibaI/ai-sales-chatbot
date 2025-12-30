"""Admin endpoints for managing fatwas and system."""
import os
import uuid
from typing import List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.core.database import get_db
from app.core.security import get_current_admin_user
from app.models.user import User
from app.models.fatwa import Fatwa, FatwaChunk
from app.models.feedback import ChatSession
from app.schemas.admin import (
    FatwaResponse, FatwaDetail, UploadResponse, 
    ReindexResponse, FailedQuestionResponse
)
from app.services.ingestion_service import IngestionService

router = APIRouter()
ingestion_service = IngestionService()


@router.post("/admin/upload", response_model=UploadResponse)
async def upload_fatwa(
    file: UploadFile = File(...),
    title: str = Form(...),
    source_name: str = Form(...),
    category: str = Form(None),
    url: str = Form(None),
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """
    Upload a fatwa file (PDF, JSON, or text).
    """
    # Save uploaded file temporarily
    job_id = str(uuid.uuid4())
    upload_dir = "/tmp/uploads"
    os.makedirs(upload_dir, exist_ok=True)
    
    file_path = f"{upload_dir}/{job_id}_{file.filename}"
    
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Process based on file type
    try:
        if file.filename.endswith('.json'):
            count = ingestion_service.ingest_json_file(file_path, db)
        elif file.filename.endswith('.pdf'):
            count = ingestion_service.ingest_pdf_file(
                file_path, db, title, source_name, category, url
            )
        elif file.filename.endswith('.txt'):
            count = ingestion_service.ingest_text_file(
                file_path, db, title, source_name, category, url
            )
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload JSON, PDF, or TXT."
            )
        
        # Clean up
        os.remove(file_path)
        
        return UploadResponse(
            job_id=job_id,
            status="completed",
            message=f"تم رفع ومعالجة {count} فتوى بنجاح"
        )
    except Exception as e:
        # Clean up on error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@router.post("/admin/reindex", response_model=ReindexResponse)
async def reindex_fatwas(
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """
    Reindex all fatwas in the vector database.
    """
    try:
        count = ingestion_service.reindex_all(db)
        return ReindexResponse(
            status="completed",
            message=f"تمت إعادة فهرسة {count} فتوى بنجاح",
            fatwas_processed=count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reindexing: {str(e)}")


@router.get("/admin/fatwas", response_model=List[FatwaResponse])
async def list_fatwas(
    skip: int = 0,
    limit: int = 50,
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """
    List all fatwas with pagination.
    """
    fatwas = db.query(Fatwa).offset(skip).limit(limit).all()
    
    result = []
    for fatwa in fatwas:
        chunks_count = db.query(func.count(FatwaChunk.id)).filter(
            FatwaChunk.fatwa_id == fatwa.id
        ).scalar()
        
        result.append(FatwaResponse(
            id=fatwa.id,
            title=fatwa.title,
            category=fatwa.category,
            source_name=fatwa.source_name,
            url=fatwa.url,
            created_at=fatwa.created_at,
            chunks_count=chunks_count
        ))
    
    return result


@router.get("/admin/fatwas/{fatwa_id}", response_model=FatwaDetail)
async def get_fatwa(
    fatwa_id: int,
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """
    Get detailed information about a specific fatwa including chunks.
    """
    fatwa = db.query(Fatwa).filter(Fatwa.id == fatwa_id).first()
    
    if not fatwa:
        raise HTTPException(status_code=404, detail="Fatwa not found")
    
    return FatwaDetail(
        id=fatwa.id,
        title=fatwa.title,
        category=fatwa.category,
        source_name=fatwa.source_name,
        url=fatwa.url,
        original_text=fatwa.original_text,
        metadata=fatwa.metadata,
        created_at=fatwa.created_at,
        chunks=fatwa.chunks
    )


@router.get("/admin/failures", response_model=List[FailedQuestionResponse])
async def get_failed_questions(
    skip: int = 0,
    limit: int = 50,
    current_user: User = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """
    Get list of questions that were refused or had low confidence.
    """
    sessions = db.query(ChatSession).filter(
        ChatSession.was_refused == True
    ).order_by(ChatSession.created_at.desc()).offset(skip).limit(limit).all()
    
    return [
        FailedQuestionResponse(
            id=session.id,
            session_id=session.session_id,
            user_message=session.user_message,
            confidence=session.confidence.value,
            was_refused=session.was_refused,
            refusal_reason=session.refusal_reason,
            created_at=session.created_at
        )
        for session in sessions
    ]
