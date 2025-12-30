from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.schemas import ChatRequest, ChatResponse, ChatSource
from app.core.rate_limit import rate_limit
from app.db.session import get_db
from app.models.failure import FailedQuestion
from app.rag.composer import RetrievedSource, get_composer
from app.rag.index import get_index
from app.rag.safety import DISCLAIMER, REFUSAL_NOT_FOUND, assess


router = APIRouter()


def _confidence_from_score(score: float, threshold: float) -> str:
    if score >= threshold + 0.15:
        return "HIGH"
    return "MEDIUM"


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request, db: Session = Depends(get_db)):
    rate_limit(request)

    session_id = (req.session_id or "anon")[:64]
    decision = assess(req.message)
    if not decision.allowed:
        db.add(
            FailedQuestion(
                session_id=session_id,
                message=req.message,
                refusal_reason=decision.refusal_reason or "REFUSED",
                confidence="LOW",
            )
        )
        db.commit()
        return ChatResponse(
            answer_ar=decision.answer_ar or REFUSAL_NOT_FOUND,
            sources=[],
            confidence="LOW",
            disclaimer=DISCLAIMER,
            refusal_reason=decision.refusal_reason,
        )

    from app.core.config import get_settings

    settings = get_settings()
    index = get_index()
    retriever = index.as_retriever(similarity_top_k=settings.rag_top_k)
    results = retriever.retrieve(req.message)

    if not results:
        db.add(
            FailedQuestion(
                session_id=session_id,
                message=req.message,
                refusal_reason="NO_MATCH",
                confidence="LOW",
            )
        )
        db.commit()
        return ChatResponse(
            answer_ar=(
                f"{REFUSAL_NOT_FOUND}\n"
                "اقتراحات للبحث:\n"
                "- اذكر كلمات مفتاحية من نص الفتوى أو عنوانها\n"
                "- اذكر اسم المصدر أو الباب الفقهي إن أمكن"
            ),
            sources=[],
            confidence="LOW",
            disclaimer=DISCLAIMER,
            refusal_reason="NO_MATCH",
        )

    top_score = float(results[0].score or 0.0)
    if top_score < settings.rag_score_threshold:
        db.add(
            FailedQuestion(
                session_id=session_id,
                message=req.message,
                refusal_reason="LOW_RETRIEVAL_SCORE",
                confidence="LOW",
            )
        )
        db.commit()
        return ChatResponse(
            answer_ar=(
                f"{REFUSAL_NOT_FOUND}\n"
                "اقتراحات للبحث:\n"
                "- جرّب إعادة صياغة السؤال بكلمات مختلفة\n"
                "- أضف تفاصيل من نفس الموضوع دون ذكر بيانات شخصية"
            ),
            sources=[],
            confidence="LOW",
            disclaimer=DISCLAIMER,
            refusal_reason="LOW_RETRIEVAL_SCORE",
        )

    sources: list[ChatSource] = []
    retrieved: list[RetrievedSource] = []
    for r in results:
        md = dict(r.node.metadata or {})
        excerpt = (r.node.text or "").strip()
        if len(excerpt) > 800:
            excerpt = excerpt[:800].rstrip() + "…"
        sources.append(
            ChatSource(
                title=str(md.get("title") or ""),
                source_name=str(md.get("source_name") or ""),
                url=md.get("url"),
                page_or_time=md.get("page_or_time"),
                excerpt=excerpt,
            )
        )
        retrieved.append(
            RetrievedSource(
                title=str(md.get("title") or ""),
                source_name=str(md.get("source_name") or ""),
                url=md.get("url"),
                page_or_time=md.get("page_or_time"),
                excerpt=excerpt,
                score=float(r.score or 0.0),
            )
        )

    composed = get_composer().compose(question=req.message, sources=retrieved)
    if composed.refusal_reason:
        db.add(
            FailedQuestion(
                session_id=session_id,
                message=req.message,
                refusal_reason=composed.refusal_reason,
                confidence="LOW",
            )
        )
        db.commit()
        return ChatResponse(
            answer_ar=(
                f"{REFUSAL_NOT_FOUND}\n"
                "اقتراحات للبحث:\n"
                "- اذكر كلمات مفتاحية من نص الفتوى أو عنوانها\n"
                "- اذكر اسم المصدر أو الباب الفقهي إن أمكن"
            ),
            sources=[],
            confidence="LOW",
            disclaimer=DISCLAIMER,
            refusal_reason=composed.refusal_reason,
        )

    answer_ar = composed.answer_ar
    confidence = _confidence_from_score(top_score, settings.rag_score_threshold)
    return ChatResponse(
        answer_ar=answer_ar,
        sources=sources,
        confidence=confidence,  # HIGH|MEDIUM only here
        disclaimer=DISCLAIMER,
        refusal_reason=None,
    )

