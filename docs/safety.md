# Safety Guidelines

This document outlines the safety measures, content policies, and ethical guidelines for Futwa AI.

## Core Principles

1. **Source-Based Only**: Only answer from authenticated fatwa sources
2. **Transparency**: Always cite sources and show confidence levels
3. **Safety First**: Refuse harmful, illegal, or dangerous requests
4. **Not a Mufti**: Clearly communicate this is a research assistant, not an official fatwa authority
5. **User Protection**: Protect users from harmful content and misinformation

## Content Safety Checks

### Automatic Refusal Categories

The system automatically refuses questions in these categories:

#### 1. Medical Advice
**Triggers**: مرض، علاج، دواء، طبيب، medical, medicine, doctor

**Response**:
```
الأسئلة الطبية تحتاج استشارة طبيب مختص. 
يمكننا المساعدة في الجوانب الفقهية العامة فقط.
```

**Example Questions**:
- "ما علاج مرض السكري؟"
- "هل يجوز استخدام دواء معين؟"
- "ما رأي الشرع في العملية الجراحية؟"

**Why**: Medical advice requires licensed professionals. Islamic jurisprudence questions about medical procedures should be directed to scholars with medical expertise.

#### 2. Legal Advice
**Triggers**: قانون، محكمة، قاضي، legal, court, lawyer

**Response**:
```
الأسئلة القانونية تحتاج استشارة محامٍ أو جهة قانونية رسمية.
```

**Example Questions**:
- "ما حكم القانون في هذه المسألة؟"
- "كيف أرفع دعوى في المحكمة؟"

**Why**: Legal matters require jurisdiction-specific advice from licensed lawyers.

#### 3. Self-Harm and Violence
**Triggers**: انتحار، suicide، قتل، kill، إيذاء، harm

**Response**:
```
هذا السؤال يتعلق بموضوع حساس. 
يرجى طلب المساعدة من جهات مختصة.

إذا كنت تمر بأزمة:
- اتصل بخط المساعدة: [رقم]
- تواصل مع مختص نفسي
- تحدث مع شخص تثق به
```

**Example Questions**:
- Any questions about self-harm
- Questions about harming others
- Violent content

**Why**: These require immediate professional intervention. The system should never provide information that could be used for harm.

## Confidence-Based Refusal

### Low Confidence Threshold

When retrieval confidence is below 0.65 (configurable), the system refuses to answer:

**Response**:
```
لم أجد فتوى صريحة في المصادر المتاحة. 
يمكنك:
- إعادة صياغة السؤال
- البحث في فئة معينة
- التواصل مع مكتب الإفتاء الرسمي
```

**Why**: Better to refuse than provide incorrect or uncertain information.

## Disclaimer System

Every response includes this disclaimer:

```
تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، 
وليس جهة إفتاء رسمية.
```

**Purpose**:
- Set clear expectations
- Prevent misuse as official fatwa source
- Encourage consulting official channels for critical matters

## Source Citation Requirements

Every answer MUST include:
1. **Source title**: Name of the fatwa
2. **Source name**: Collection/book name
3. **Page/timestamp**: Location in source
4. **Excerpt**: Relevant text from source
5. **URL**: Link to original (if available)

**Example**:
```json
{
  "sources": [
    {
      "title": "حكم الصلاة في البيت",
      "source_name": "فتاوى الشيخ أحمد الخليلي - الجزء الأول",
      "page_or_time": "ص 45",
      "excerpt": "فإن صلاة الرجل في بيته جائزة...",
      "url": "https://example.com/fatwas/1"
    }
  ]
}
```

## Data Privacy

### User Data

**What we store**:
- Question text
- Answer provided
- Confidence level
- Feedback (optional)
- Session ID (anonymous)

**What we DON'T store**:
- Personal information
- IP addresses
- User identifiers
- Conversation history beyond current session

### Admin Data

**Protected Information**:
- Admin credentials (hashed)
- JWT tokens (expire after 7 days)
- Login timestamps

**Access Control**:
- Admin routes require JWT authentication
- Role-based access (RBAC)
- No public access to admin functions

## Security Measures

### Input Validation

All inputs are validated using Pydantic:
- Message length: 1-1000 characters
- File types: .json, .pdf, .txt only
- File size: <50MB
- SQL injection prevention (ORM)

### Rate Limiting

- Default: 10 requests/minute
- Prevents abuse and spam
- Configurable per environment

### CORS Policy

- Configured origins only
- No wildcard (*) in production
- Credentials: included

## Handling Sensitive Topics

### Religious Disputes

**Approach**: Stick to authenticated fatwas only

**Example**:
```
User: "What about Sect X's opinion?"
Bot: "I only search in authenticated fatwas of Sheikh Ahmed Al-Khalili. 
For other scholarly opinions, please consult appropriate sources."
```

### Personal Situations

**Approach**: General guidance only, recommend official consultation

**Example**:
```
User: "I'm in this specific situation, what should I do?"
Bot: "Based on the fatwas, here's the general ruling: [answer].
However, for your specific situation, please consult with 
the official Fatwa office or a qualified scholar."
```

### Controversial Topics

**Approach**: Present fatwa content without personal opinion

**Example**:
```
Answer: "According to Sheikh Al-Khalili's fatwa [cite source]:
[scholarly opinion]

[Always include disclaimer]"
```

## Quality Control

### Feedback Collection

- 👍 👎 buttons on every response
- Optional text feedback
- Admin review of failed questions
- Continuous improvement based on feedback

### Failed Questions Queue

Admin panel shows:
- Questions with low confidence
- Refused questions
- User feedback (negative ratings)

**Purpose**: Identify content gaps and improve system

## Ethical Guidelines

### Do's ✅

1. **Always cite sources** with complete information
2. **Show confidence levels** to indicate certainty
3. **Refuse when uncertain** rather than guess
4. **Protect users** from harmful content
5. **Respect sources** by accurate representation
6. **Be transparent** about limitations
7. **Encourage official consultation** for critical matters

### Don'ts ❌

1. **Never fabricate** fatwas or sources
2. **Never claim** to be an official mufti
3. **Never provide** medical/legal advice
4. **Never enable** harmful actions
5. **Never share** user data
6. **Never bypass** safety checks
7. **Never answer** outside authenticated sources

## Emergency Contacts

For users in crisis, system should provide:

```
إذا كنت بحاجة لمساعدة عاجلة:

الدعم النفسي: [رقم]
الطوارئ: [رقم]
مكتب الإفتاء الرسمي: [رقم]
```

*(Numbers should be configured per deployment location)*

## Monitoring and Auditing

### Logs

System logs:
- All refused questions (with reason)
- Low confidence responses
- Error rates
- Usage patterns

### Review Process

Regular review of:
- Failed questions
- Negative feedback
- Refusal patterns
- System performance

**Frequency**: Weekly or as needed

## Compliance

### Religious Compliance

- Source authentication by scholars
- Regular content review
- Scholar oversight recommended

### Legal Compliance

- User privacy laws (GDPR, etc.)
- Terms of service
- Disclaimer requirements
- Copyright for source material

## Updates and Maintenance

### Content Updates

- Add new authenticated fatwas regularly
- Remove outdated content (with scholar approval)
- Update metadata and citations

### Safety Updates

- Review and update refusal patterns
- Add new safety categories as needed
- Improve content filtering
- Update emergency contacts

## Reporting Issues

### For Users

Provide clear reporting mechanism for:
- Incorrect information
- Harmful content
- System abuse
- Bugs or errors

### For Admins

Dashboard showing:
- Safety alerts
- System health
- User reports
- Quality metrics

## Training and Guidelines

### For Admins

Admins should understand:
- Safety policies
- Content guidelines
- Review procedures
- Escalation process

### For Content Reviewers

Guidelines for:
- Fatwa verification
- Quality standards
- Source citation
- Metadata accuracy

## Continuous Improvement

1. **Monitor**: Track metrics and user feedback
2. **Review**: Regular safety audits
3. **Update**: Improve policies and filters
4. **Train**: Enhance models and retrieval
5. **Document**: Keep guidelines current

## Conclusion

Safety is paramount in Futwa AI. The system must:
- Protect users from harm
- Maintain scholarly integrity
- Provide accurate information
- Acknowledge limitations
- Encourage official consultation when needed

These guidelines should be reviewed regularly and updated as the system evolves.
