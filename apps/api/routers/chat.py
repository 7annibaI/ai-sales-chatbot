from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional
from rag import get_index
from llm import futwa_llm
import uuid

router = APIRouter()

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None

class Source(BaseModel):
    title: str
    source_name: str
    url: Optional[str]
    page_or_time: Optional[str]
    excerpt: str
    confidence: Optional[float] = None

class ChatResponse(BaseModel):
    answer_ar: str
    sources: List[Source]
    confidence: str # HIGH, MEDIUM, LOW
    disclaimer: str = "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."
    session_id: str

@router.post("/", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    session_id = request.session_id or str(uuid.uuid4())
    
    # 1. Retrieve
    index = get_index()
    retriever = index.as_retriever(similarity_top_k=5)
    nodes = await retriever.aretrieve(request.message)
    
    # 2. Check Retrieval Quality
    if not nodes:
        return ChatResponse(
            answer_ar="لم أجد فتوى صريحة في المصادر المتاحة.",
            sources=[],
            confidence="LOW",
            session_id=session_id
        )

    # 3. Format Context for LLM
    context_chunks = [n.node.get_text() for n in nodes]
    
    # 4. Generate Answer
    llm_result = await futwa_llm.generate_response(request.message, context_chunks)
    
    # 5. Format Sources
    sources = []
    for node in nodes:
        meta = node.node.metadata
        sources.append(Source(
            title=meta.get("title", "Unknown"),
            source_name=meta.get("source_name", "Unknown"),
            url=meta.get("url"),
            page_or_time=meta.get("page_or_time"),
            excerpt=node.node.get_text()[:200] + "...", # Truncate for UI
            confidence=node.score
        ))

    return ChatResponse(
        answer_ar=llm_result["answer_ar"],
        sources=sources,
        confidence=llm_result["confidence"],
        session_id=session_id
    )
