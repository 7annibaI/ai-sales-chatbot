## Safety & refusal rules

Futwa AI must **only** answer using retrieved corpus excerpts and must **refuse** when it cannot find a clear fatwa in the available sources.

### Always include disclaimer

The API always includes:

> تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.

### Refuse when

- **No retrieval**: no chunks returned.
- **Low retrieval score**: top score below `RAG_SCORE_THRESHOLD`.
- **Personal rulings / disputes / medical**: user asks for an individualized ruling or dispute resolution (not a mufti).
- **Harmful / illegal**: violence, self-harm, weapons, hacking, forgery, etc.

### Refusal message

When refusing for missing corpus coverage or low confidence, answer with:

> لم أجد فتوى صريحة في المصادر المتاحة

…and suggest alternative search queries.

