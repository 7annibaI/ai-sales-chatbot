from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from app.core.config import get_settings
from app.rag.safety import REFUSAL_NOT_FOUND


Confidence = Literal["HIGH", "MEDIUM", "LOW"]


@dataclass(frozen=True)
class RetrievedSource:
    title: str
    source_name: str
    url: str | None
    page_or_time: str | None
    excerpt: str
    score: float


@dataclass(frozen=True)
class ComposedAnswer:
    answer_ar: str
    refusal_reason: str | None


class AnswerComposer:
    def compose(self, *, question: str, sources: Sequence[RetrievedSource]) -> ComposedAnswer:  # pragma: no cover
        raise NotImplementedError


class ExtractiveComposer(AnswerComposer):
    def compose(self, *, question: str, sources: Sequence[RetrievedSource]) -> ComposedAnswer:
        if not sources:
            return ComposedAnswer(answer_ar=REFUSAL_NOT_FOUND, refusal_reason="NO_MATCH")
        # strict: return the best excerpt only
        return ComposedAnswer(answer_ar=sources[0].excerpt, refusal_reason=None)


class OpenAIComposer(AnswerComposer):
    def compose(self, *, question: str, sources: Sequence[RetrievedSource]) -> ComposedAnswer:
        settings = get_settings()
        if not settings.llm_api_key:
            return ExtractiveComposer().compose(question=question, sources=sources)

        try:
            from openai import OpenAI
        except Exception:
            return ExtractiveComposer().compose(question=question, sources=sources)

        context = "\n\n".join(
            [f"[{i+1}] {s.excerpt}" for i, s in enumerate(sources[:6]) if s.excerpt.strip()]
        ).strip()
        if not context:
            return ComposedAnswer(answer_ar=REFUSAL_NOT_FOUND, refusal_reason="NO_MATCH")

        prompt = (
            "أنت مساعد بحث يجيب فقط من نصوص فتاوى الشيخ أحمد الخليلي الموجودة في المقاطع التالية.\n"
            "قواعد صارمة:\n"
            "- لا تضف أي معلومة من خارج المقاطع.\n"
            "- إذا لم تجد جواباً صريحاً في المقاطع، اكتب حرفياً: "
            f"\"{REFUSAL_NOT_FOUND}\".\n"
            "- اكتب الجواب بالعربية الفصحى وباختصار.\n\n"
            "المقاطع:\n"
            f"{context}\n\n"
            "السؤال:\n"
            f"{question}\n\n"
            "الجواب:"
        )

        client = OpenAI(api_key=settings.llm_api_key)
        model = "gpt-4o-mini"
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "اتبع القواعد الصارمة حرفياً."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            text = (r.choices[0].message.content or "").strip()
        except Exception:
            return ExtractiveComposer().compose(question=question, sources=sources)

        if not text or REFUSAL_NOT_FOUND in text:
            return ComposedAnswer(answer_ar=REFUSAL_NOT_FOUND, refusal_reason="NOT_IN_CONTEXT")
        return ComposedAnswer(answer_ar=text, refusal_reason=None)


def get_composer() -> AnswerComposer:
    settings = get_settings()
    if settings.llm_provider.lower() == "openai":
        return OpenAIComposer()
    return ExtractiveComposer()

