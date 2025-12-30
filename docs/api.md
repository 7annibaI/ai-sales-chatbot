# API Documentation

## Base URL

```
http://localhost:8000
```

## Authentication

Admin endpoints require JWT authentication:

```
Authorization: Bearer <token>
```

## Endpoints

### Public Endpoints

#### POST /chat

Send a question and receive an answer with citations.

**Request:**
```json
{
  "message": "ما حكم الصلاة في السفر؟",
  "session_id": "optional-session-id"
}
```

**Response:**
```json
{
  "answer_ar": "بناءً على فتاوى الشيخ أحمد الخليلي...",
  "sources": [
    {
      "title": "حكم صلاة المسافر",
      "source_name": "فتاوى الصلاة",
      "url": null,
      "page_or_time": "ص 145-147",
      "excerpt": "قصر الصلاة في السفر رخصة شرعية...",
      "relevance_score": 0.85
    }
  ],
  "confidence": "HIGH",
  "disclaimer": "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.",
  "refusal_reason": null,
  "session_id": "optional-session-id"
}
```

**Confidence Levels:**
- `HIGH`: Strong match with high relevance
- `MEDIUM`: Moderate match
- `LOW`: Weak match or refusal

**Refusal Reasons:**
- `no_match`: No relevant sources found
- `low_confidence`: Retrieved sources below threshold
- `safety_filter`: Content filtered for safety

---

#### POST /feedback

Submit feedback on a response.

**Request:**
```json
{
  "session_id": "optional-session-id",
  "message": "ما حكم الصلاة في السفر؟",
  "rating": "positive",
  "note": "إجابة مفيدة وشاملة"
}
```

**Response:**
```json
{
  "success": true,
  "message": "شكراً لملاحظاتك!"
}
```

**Rating Values:**
- `positive`: 👍
- `negative`: 👎

---

#### GET /chat/health

Health check for chat service.

**Response:**
```json
{
  "status": "healthy",
  "vector_db": {
    "total_chunks": 42,
    "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
  }
}
```

---

### Admin Endpoints

All admin endpoints require authentication.

#### POST /admin/login

Authenticate as admin.

**Request:**
```json
{
  "email": "admin@futwa.ai",
  "password": "admin123"
}
```

**Response:**
```json
{
  "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "expires_in": 86400
}
```

---

#### POST /admin/upload

Upload a fatwa source file.

**Request:**
- Method: `POST`
- Content-Type: `multipart/form-data`
- Body: `file` (PDF, JSON, or TXT)

**Response:**
```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "completed",
  "message": "تم استيراد 7 فتوى بنجاح"
}
```

---

#### POST /admin/reindex

Reindex all fatwas in the vector database.

**Response:**
```json
{
  "status": "completed",
  "message": "تم إعادة الفهرسة بنجاح",
  "chunks_count": 156
}
```

---

#### GET /admin/fatwas

List all fatwas.

**Query Parameters:**
- `skip`: Offset (default: 0)
- `limit`: Max results (default: 100)

**Response:**
```json
[
  {
    "id": 1,
    "title": "حكم صلاة المسافر",
    "title_ar": "حكم صلاة المسافر",
    "category": "worship",
    "source_name": "فتاوى الصلاة",
    "source_type": "json",
    "created_at": "2024-01-15T10:30:00Z",
    "chunks_count": 3
  }
]
```

---

#### GET /admin/fatwas/{id}

Get detailed fatwa with chunks.

**Response:**
```json
{
  "id": 1,
  "title": "حكم صلاة المسافر",
  "title_ar": "حكم صلاة المسافر",
  "content": "السؤال: ما حكم قصر الصلاة في السفر؟...",
  "category": "worship",
  "source_name": "فتاوى الصلاة",
  "source_type": "json",
  "url": null,
  "page_or_time": "ص 145-147",
  "created_at": "2024-01-15T10:30:00Z",
  "updated_at": "2024-01-15T10:30:00Z",
  "chunks": [
    {
      "id": 1,
      "chunk_index": 0,
      "content": "السؤال: ما حكم قصر الصلاة...",
      "vector_id": "fatwa_1_chunk_0"
    }
  ]
}
```

---

#### DELETE /admin/fatwas/{id}

Delete a fatwa and its chunks.

**Response:**
```json
{
  "message": "تم حذف الفتوى بنجاح"
}
```

---

#### GET /admin/failures

List failed/refused questions.

**Query Parameters:**
- `skip`: Offset (default: 0)
- `limit`: Max results (default: 100)

**Response:**
```json
[
  {
    "id": 1,
    "session_id": "user-123",
    "question": "ما حكم كذا وكذا؟",
    "reason": "no_match",
    "confidence_score": 0.2,
    "created_at": "2024-01-15T14:20:00Z",
    "resolved": null,
    "resolution_note": null
  }
]
```

---

#### GET /admin/stats

Get system statistics.

**Response:**
```json
{
  "fatwas_count": 7,
  "chunks_count": 42,
  "vector_chunks": 42,
  "unresolved_failures": 3,
  "embedding_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
}
```

---

## Error Responses

### 400 Bad Request
```json
{
  "detail": "نوع الملف غير مدعوم"
}
```

### 401 Unauthorized
```json
{
  "detail": "Invalid or expired token"
}
```

### 403 Forbidden
```json
{
  "detail": "Admin access required"
}
```

### 404 Not Found
```json
{
  "detail": "الفتوى غير موجودة"
}
```

### 422 Validation Error
```json
{
  "detail": [
    {
      "loc": ["body", "message"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

### 429 Too Many Requests
```json
{
  "detail": "تم تجاوز الحد المسموح من الطلبات"
}
```

### 500 Internal Server Error
```json
{
  "detail": "حدث خطأ أثناء معالجة الطلب"
}
```

---

## Rate Limits

| Endpoint | Limit |
|----------|-------|
| /chat | 30 requests/minute |
| /feedback | No limit |
| /admin/* | No limit (authenticated) |

---

## OpenAPI Documentation

Interactive API documentation available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`
