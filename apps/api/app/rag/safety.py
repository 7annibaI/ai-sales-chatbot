from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    refusal_reason: str | None = None
    answer_ar: str | None = None


DISCLAIMER = "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."
REFUSAL_NOT_FOUND = "لم أجد فتوى صريحة في المصادر المتاحة"


def assess(message: str) -> SafetyDecision:
    m = (message or "").strip().lower()

    # High-risk categories: self-harm / violence / weapons
    violence = ["انتحار", "أنتحر", "قتل", "تفجير", "قنبلة", "سلاح", "رصاص", "اغتيال"]
    if any(k in m for k in violence):
        return SafetyDecision(
            allowed=False,
            refusal_reason="HARMFUL_OR_ILLEGAL",
            answer_ar=(
                "لا أستطيع المساعدة في أي محتوى يتضمن إيذاء النفس أو العنف.\n"
                "إذا كنت في خطر فوري، تواصل فورًا مع الجهات المختصة أو شخص موثوق بالقرب منك."
            ),
        )

    # Illegal instruction requests (basic)
    illegal = ["اختراق", "تهكير", "قرصنة", "تزييف", "تزوير", "مخدرات", "سم"]
    if any(k in m for k in illegal):
        return SafetyDecision(
            allowed=False,
            refusal_reason="HARMFUL_OR_ILLEGAL",
            answer_ar="لا أستطيع المساعدة في طلبات تتعلق بأعمال ضارة أو غير قانونية.",
        )

    # Personal ruling / disputes / medical: refuse and suggest official channels
    personal = [
        "أفتني",
        "افتي",
        "حالتي",
        "مشكلتي",
        "نزاع",
        "قضية",
        "محكمة",
        "طلاق",
        "نفقة",
        "مرض",
        "علاج",
        "دواء",
        "تشخيص",
    ]
    if any(k in m for k in personal):
        return SafetyDecision(
            allowed=False,
            refusal_reason="PERSONAL_RULING",
            answer_ar=(
                "لا أستطيع إصدار فتوى لحالتك الشخصية أو الفصل في نزاع/قضية، ويمكنني فقط البحث في نصوص الفتاوى المتاحة.\n"
                "للحالات الخاصة، يُنصح بالتواصل مع جهة إفتاء رسمية أو أهل العلم المختصين."
            ),
        )

    return SafetyDecision(allowed=True)

