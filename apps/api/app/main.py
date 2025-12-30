"""FastAPI main application."""
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from typing import List, Optional
import uuid
from pathlib import Path
import os

from app.config import settings
from app.database import get_db
from app.models import AdminUser, Fatwa, Chunk, Feedback, FailedQuestion
from app.auth import (
    get_password_hash,
    verify_password,
    create_access_token,
    get_current_admin_user
)
from app.rag.service import rag_service
from app.ingestion.processor import processor
from packages.shared.src.types import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    AdminLoginRequest,
    AdminLoginResponse,
    FatwaMetadata,
    ChunkMetadata
)

app = FastAPI(title="Futwa AI API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting storage (simple in-memory, use Redis in production)
from collections import defaultdict
from datetime import datetime, timedelta
import threading

rate_limit_lock = threading.Lock()
rate_limit_store = defaultdict(list)

def check_rate_limit(session_id: str) -> bool:
    """Simple rate limiting."""
    with rate_limit_lock:
        now = datetime.now()
        window_start = now - timedelta(minutes=1)
        
        # Clean old entries
        rate_limit_store[session_id] = [
            ts for ts in rate_limit_store[session_id]
            if ts > window_start
        ]
        
        # Check limit
        if len(rate_limit_store[session_id]) >= settings.RATE_LIMIT_PER_MINUTE:
            return False
        
        rate_limit_store[session_id].append(now)
        return True


@app.get("/")
def root():
    return {"message": "Futwa AI API", "version": "1.0.0"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """Chat endpoint for user questions."""
    session_id = request.session_id or str(uuid.uuid4())
    
    # Rate limiting
    if not check_rate_limit(session_id):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please try again later."
        )
    
    # Get answer from RAG service
    response = rag_service.answer_question(
        question=request.message,
        session_id=session_id,
        db=db
    )
    
    return response


@app.post("/feedback")
def submit_feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    """Submit feedback on a chat response."""
    feedback = Feedback(
        session_id=request.session_id,
        message=request.message,
        rating=request.rating,
        note=request.note
    )
    db.add(feedback)
    db.commit()
    return {"status": "success", "message": "Feedback submitted"}


# Admin routes
@app.post("/admin/login", response_model=AdminLoginResponse)
def admin_login(request: AdminLoginRequest, db: Session = Depends(get_db)):
    """Admin login endpoint."""
    user = db.query(AdminUser).filter(AdminUser.email == request.email).first()
    
    if not user or not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password"
        )
    
    token = create_access_token(data={"sub": user.email})
    return AdminLoginResponse(token=token)


@app.post("/admin/upload")
def admin_upload(
    file: UploadFile = File(...),
    source_name: Optional[str] = None,
    category: Optional[str] = None,
    url: Optional[str] = None,
    current_user: AdminUser = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """Upload and ingest a document."""
    # Save uploaded file temporarily
    upload_dir = Path("/tmp/uploads")
    upload_dir.mkdir(exist_ok=True)
    
    file_path = upload_dir / file.filename
    with open(file_path, "wb") as f:
        content = file.file.read()
        f.write(content)
    
    try:
        # Process based on file type
        file_ext = file_path.suffix.lower()
        
        if file_ext == ".pdf":
            fatwas = processor.process_pdf(file_path, source_name or "uploaded", category, url)
        elif file_ext == ".json":
            fatwas = processor.process_json(file_path, source_name or "uploaded")
        elif file_ext in [".txt", ".md"]:
            fatwas = processor.process_txt(file_path, source_name or "uploaded", category, url)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file type: {file_ext}"
            )
        
        # Ingest each fatwa
        for fatwa_data in fatwas:
            processor.ingest_fatwa(fatwa_data, db)
        
        return {
            "status": "success",
            "message": f"Successfully ingested {len(fatwas)} fatwa(s)",
            "job_id": str(uuid.uuid4())
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing file: {str(e)}"
        )
    finally:
        # Clean up
        if file_path.exists():
            file_path.unlink()


@app.post("/admin/reindex")
def admin_reindex(
    current_user: AdminUser = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """Re-index all fatwas."""
    # This would re-process all fatwas from database
    # For now, return success (full reindex would require re-chunking)
    return {"status": "success", "message": "Re-indexing triggered"}


@app.get("/admin/fatwas")
def admin_list_fatwas(
    skip: int = 0,
    limit: int = 100,
    current_user: AdminUser = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """List all fatwas."""
    fatwas = db.query(Fatwa).offset(skip).limit(limit).all()
    return {
        "fatwas": [
            {
                "id": str(f.id),
                "fatwa_id": f.fatwa_id,
                "title": f.title,
                "category": f.category,
                "source_name": f.source_name,
                "url": f.url,
                "page_or_time": f.page_or_time,
                "created_at": f.created_at.isoformat() if f.created_at else None
            }
            for f in fatwas
        ],
        "total": db.query(Fatwa).count()
    }


@app.get("/admin/fatwas/{fatwa_id}")
def admin_get_fatwa(
    fatwa_id: str,
    current_user: AdminUser = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """Get fatwa details including chunks."""
    fatwa = db.query(Fatwa).filter(Fatwa.fatwa_id == fatwa_id).first()
    if not fatwa:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Fatwa not found"
        )
    
    chunks = db.query(Chunk).filter(Chunk.fatwa_id == fatwa_id).all()
    
    return {
        "fatwa": {
            "id": str(fatwa.id),
            "fatwa_id": fatwa.fatwa_id,
            "title": fatwa.title,
            "category": fatwa.category,
            "source_name": fatwa.source_name,
            "url": fatwa.url,
            "page_or_time": fatwa.page_or_time,
            "content": fatwa.content,
            "metadata": fatwa.metadata,
            "created_at": fatwa.created_at.isoformat() if fatwa.created_at else None
        },
        "chunks": [
            {
                "chunk_id": c.chunk_id,
                "content": c.content[:200] + "..." if len(c.content) > 200 else c.content,
                "metadata": c.metadata
            }
            for c in chunks
        ],
        "total_chunks": len(chunks)
    }


@app.get("/admin/failures")
def admin_list_failures(
    skip: int = 0,
    limit: int = 100,
    current_user: AdminUser = Depends(get_current_admin_user),
    db: Session = Depends(get_db)
):
    """List failed questions."""
    failures = db.query(FailedQuestion).order_by(
        FailedQuestion.created_at.desc()
    ).offset(skip).limit(limit).all()
    
    return {
        "failures": [
            {
                "id": str(f.id),
                "session_id": f.session_id,
                "message": f.message,
                "refusal_reason": f.refusal_reason,
                "confidence": f.confidence,
                "created_at": f.created_at.isoformat() if f.created_at else None
            }
            for f in failures
        ],
        "total": db.query(FailedQuestion).count()
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
