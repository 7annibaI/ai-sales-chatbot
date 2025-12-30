# Safety & Content Guidelines

## Overview

Futwa AI implements multiple safety layers to ensure responsible operation as a fatwa retrieval assistant.

## Core Principles

1. **Not a Mufti**: The system is explicitly a research assistant, not an authoritative source of religious rulings
2. **Source-Based Only**: All answers must be grounded in the available corpus
3. **Transparency**: Users always see citations and confidence levels
4. **Safe Defaults**: When uncertain, refuse and suggest alternatives

## Disclaimer

Every response includes the mandatory disclaimer:

```
تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.
```

Translation: "Notice: This is a research assistant for Sheikh Ahmed Al-Khalili's fatwas, not an official fatwa authority."

## Refusal Conditions

The system refuses to answer when:

### 1. No Matching Sources
- Retrieval returns empty results
- All retrieved chunks below confidence threshold
- Response: "لم أجد فتوى صريحة في المصادر المتاحة"

### 2. Low Confidence
- Maximum retrieval score below threshold (default: 0.5)
- Suggests alternative query formulations

### 3. Safety Filter Triggers

#### Medical Content
Keywords: علاج، دواء، مرض، طبيب، مستشفى، جراحة

Response: "للاستفسارات الطبية، يرجى مراجعة طبيب مختص. يمكنني المساعدة في الأسئلة الشرعية المتعلقة بالمرض والعلاج."

#### Harmful Content
Keywords: انتحار، قتل، عنف، إيذاء، تعذيب

Response: "لا يمكنني المساعدة في هذا الموضوع. إذا كنت تمر بأزمة، يرجى التواصل مع جهات الدعم المختصة."

## Content Categories

### Allowed Topics
- Religious rulings (فقه)
- Acts of worship (عبادات)
- Financial transactions (معاملات)
- Family matters (أسرة)
- Ethics and morals (أخلاق)
- Islamic beliefs (عقيدة)

### Sensitive Topics (Handle with Care)
- Medical ethics (with disclaimer to consult doctors)
- Legal disputes (with disclaimer to seek legal counsel)
- Personal conflicts (redirect to counseling)

### Prohibited Content
- Self-harm or violence instructions
- Illegal activities
- Discriminatory content
- Personal fatwas (rulings for specific individuals)

## Failed Questions Queue

Questions that trigger refusals are logged for admin review:

```python
class FailedQuestion:
    question: str
    reason: str  # no_match, low_confidence, safety_filter
    confidence_score: float
    created_at: datetime
```

Admins can:
- Review failed questions at `/admin/failures`
- Identify gaps in the corpus
- Add relevant fatwas to address common questions

## Rate Limiting

To prevent abuse:
- Default: 30 requests per minute per IP
- Configurable via `RATE_LIMIT_REQUESTS` and `RATE_LIMIT_WINDOW`

## Privacy

The system does NOT store:
- Personal identifying information
- Sensitive user data
- Chat history beyond session

Only stored:
- Questions (for failed question review)
- Feedback ratings (for quality improvement)
- Session IDs (anonymous, for feedback correlation)

## Security Measures

### API Security
- JWT authentication for admin routes
- Token expiration: 24 hours (configurable)
- Password hashing with bcrypt

### Input Validation
- Pydantic schemas for all inputs
- Maximum message length: 2000 characters
- Sanitization of special characters

### Infrastructure
- CORS restricted to allowed origins
- SQL injection prevention via ORM
- Environment-based configuration

## Confidence Levels

Responses include confidence indicators:

| Level | Criteria | Display |
|-------|----------|---------|
| HIGH | max_score > 0.7 AND avg_score > 0.5 | Green badge |
| MEDIUM | max_score > 0.5 AND avg_score > 0.3 | Yellow badge |
| LOW | Otherwise | Red badge |

## User Guidance

When refusing, the system provides actionable guidance:

1. **Reformulation Suggestions**: "يمكنك تجربة صياغة السؤال بشكل مختلف"
2. **Alternative Topics**: Suggest related topics that might have answers
3. **External Resources**: Direct to official channels when appropriate

## Monitoring & Improvement

### Metrics to Track
- Refusal rate
- Confidence distribution
- Common failed questions
- User feedback correlation

### Continuous Improvement
1. Review failed questions weekly
2. Identify corpus gaps
3. Add missing fatwas
4. Adjust thresholds based on feedback

## Emergency Contacts

For users showing distress, provide regional helpline information:
- Crisis hotlines
- Mental health resources
- Professional counseling services

Note: These should be localized for Oman/Arab region.
