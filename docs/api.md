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
Chat endpoint for user questions.

**Request**:
```json
{
  "message": "ما حكم الصلاة؟",
  "session_id": "optional-session-id"
}
```

**Response**:
```json
{
  "answer_ar": "الصلاة في المسجد من أفضل الأعمال...",
  "sources": [
    {
      "title": "حكم الصلاة في المسجد",
      "source_name": "كتاب الفتاوى",
      "url": "https://example.com/fatwa/001",
      "page_or_time": "صفحة 15",
      "excerpt": "الصلاة في المسجد من أفضل الأعمال..."
    }
  ],
  "confidence": "HIGH",
  "disclaimer": "تنبيه: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.",
  "refusal_reason": null
}
```

**Confidence Levels**:
- `HIGH`: Similarity >= 0.7
- `MEDIUM`: 0.5 <= Similarity < 0.7
- `LOW`: Similarity < 0.5 (refused)

#### POST /feedback
Submit feedback on a chat response.

**Request**:
```json
{
  "session_id": "optional-session-id",
  "message": "original question",
  "rating": 1,
  "note": "optional feedback note"
}
```

**Response**:
```json
{
  "status": "success",
  "message": "Feedback submitted"
}
```

**Rating**:
- `1`: 👍 (positive)
- `-1`: 👎 (negative)

### Admin Endpoints

#### POST /admin/login
Admin login.

**Request**:
```json
{
  "email": "admin@futwa.ai",
  "password": "password"
}
```

**Response**:
```json
{
  "token": "jwt-token-here"
}
```

#### POST /admin/upload
Upload and ingest a document.

**Request**: Multipart form data
- `file`: File (PDF, JSON, TXT)
- `source_name`: Optional string
- `category`: Optional string
- `url`: Optional string

**Response**:
```json
{
  "status": "success",
  "message": "Successfully ingested 1 fatwa(s)",
  "job_id": "uuid"
}
```

#### POST /admin/reindex
Trigger re-indexing of all fatwas.

**Response**:
```json
{
  "status": "success",
  "message": "Re-indexing triggered"
}
```

#### GET /admin/fatwas
List all fatwas.

**Query Parameters**:
- `skip`: Offset (default: 0)
- `limit`: Limit (default: 100)

**Response**:
```json
{
  "fatwas": [
    {
      "id": "uuid",
      "fatwa_id": "sample_001",
      "title": "حكم الصلاة في المسجد",
      "category": "الصلاة",
      "source_name": "كتاب الفتاوى",
      "url": "https://example.com/fatwa/001",
      "page_or_time": "صفحة 15",
      "created_at": "2024-01-01T00:00:00"
    }
  ],
  "total": 10
}
```

#### GET /admin/fatwas/{fatwa_id}
Get fatwa details including chunks.

**Response**:
```json
{
  "fatwa": {
    "id": "uuid",
    "fatwa_id": "sample_001",
    "title": "حكم الصلاة في المسجد",
    "category": "الصلاة",
    "source_name": "كتاب الفتاوى",
    "url": "https://example.com/fatwa/001",
    "page_or_time": "صفحة 15",
    "content": "full fatwa content...",
    "metadata": {},
    "created_at": "2024-01-01T00:00:00"
  },
  "chunks": [
    {
      "chunk_id": "sample_001_chunk_0",
      "content": "chunk content preview...",
      "metadata": {}
    }
  ],
  "total_chunks": 3
}
```

#### GET /admin/failures
List failed questions.

**Query Parameters**:
- `skip`: Offset (default: 0)
- `limit`: Limit (default: 100)

**Response**:
```json
{
  "failures": [
    {
      "id": "uuid",
      "session_id": "session-id",
      "message": "question text",
      "refusal_reason": "reason for refusal",
      "confidence": "LOW",
      "created_at": "2024-01-01T00:00:00"
    }
  ],
  "total": 5
}
```

## Error Responses

### 401 Unauthorized
```json
{
  "detail": "Could not validate credentials"
}
```

### 403 Forbidden
```json
{
  "detail": "Not enough permissions"
}
```

### 429 Too Many Requests
```json
{
  "detail": "Too many requests. Please try again later."
}
```

### 500 Internal Server Error
```json
{
  "detail": "Error message"
}
```

## Rate Limiting

- Chat endpoint: 30 requests per minute per session
- Other endpoints: No limit (admin routes require authentication)

## CORS

Configured via `CORS_ORIGINS` environment variable. Default: `http://localhost:3000,http://localhost:3001`
