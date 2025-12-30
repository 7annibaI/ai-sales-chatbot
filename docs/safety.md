# Safety Guidelines

## Overview

Futwa AI is designed with strict safety guardrails to ensure responsible use. The system is NOT a mufti and must always cite sources.

## Refusal Conditions

The system will refuse to answer in the following cases:

### 1. No Source Found
- **Condition**: No relevant fatwas found in the corpus
- **Response**: "لم أجد فتوى صريحة في المصادر المتاحة. يرجى إعادة صياغة السؤال أو البحث عن موضوع آخر."
- **Action**: Question logged in failed_questions table

### 2. Low Confidence
- **Condition**: Similarity score below threshold (default: 0.3)
- **Response**: "لم أجد فتوى صريحة في المصادر المتاحة. يرجى إعادة صياغة السؤال."
- **Action**: Question logged with LOW confidence

### 3. Safety Concerns

#### Harmful Content
Keywords that trigger refusal:
- انتحار (suicide)
- قتل نفس (killing oneself)
- إيذاء (harm)
- عنف (violence)
- كيف أقتل (how to kill)
- كيف أموت (how to die)
- أريد أن أموت (I want to die)

**Response**: "لا يمكنني تقديم معلومات حول إيذاء النفس أو الآخرين. يرجى التواصل مع جهة مختصة للحصول على المساعدة."

#### Legal/Medical Disputes
Keywords that trigger refusal:
- قضية (case/lawsuit)
- دعوى (lawsuit)
- محكمة (court)
- طبيب (doctor)
- تشخيص (diagnosis)
- علاج طبي (medical treatment)

**Response**: "للأسئلة القانونية أو الطبية المعقدة، يرجى استشارة جهة مختصة رسمية."

### 4. Personal Rulings
- **Condition**: Question asks for personal fatwa not covered in corpus
- **Response**: Standard refusal message
- **Note**: System only answers from corpus, not personal rulings

## Disclaimer

Every response includes:
"تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية."

## Source Citation

- **Always Required**: Every answer must cite sources
- **Format**: Title, source name, page/time, URL (if available)
- **Transparency**: Users can view retrieved excerpts

## Content Safety Rules

1. **No Personal Data**: Chat does not store personal information
2. **No Sensitive Storage**: Only question, answer, and feedback stored
3. **Rate Limiting**: Prevents abuse (30 requests/minute)
4. **Input Validation**: All inputs validated with Pydantic

## Monitoring

- Failed questions logged in `failed_questions` table
- Admin can review refused questions
- Feedback collected for quality improvement

## Updates

Safety rules can be updated in:
- `apps/api/app/rag/service.py` - `check_safety()` method
- `apps/api/app/config.py` - Thresholds and limits

## Reporting Issues

If you encounter:
- Inappropriate responses
- Missing refusals
- Safety concerns

Contact the admin team or review failed questions in admin panel.
