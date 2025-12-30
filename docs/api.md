# API Reference

Base URL: `http://localhost:8000`

## Public Endpoints

### POST /chat

Process user question and return answer with sources.

**Request**:
```json
{
  "message": "string (required, 1-1000 chars)",
  "session_id": "string (optional)"
}
```

**Response**:
```json
{
  "answer_ar": "string",
  "sources": [
    {
      "title": "string",
      "source_name": "string",
      "url": "string (optional)",
      "page_or_time": "string (optional)",
      "excerpt": "string"
    }
  ],
  "confidence": "HIGH | MEDIUM | LOW",
  "refusal_reason": "string (optional)",
  "disclaimer": "string",
  "session_id": "string"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "ما حكم الصلاة في البيت؟"}'
```

### POST /feedback

Submit user feedback for a chat response.

**Request**:
```json
{
  "session_id": "string (required)",
  "rating": "integer (required, -1 or 1)",
  "note": "string (optional, max 1000 chars)"
}
```

**Response**:
```json
{
  "message": "string",
  "feedback_id": "integer"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "abc123",
    "rating": 1,
    "note": "Very helpful!"
  }'
```

## Admin Endpoints

All admin endpoints require Bearer token authentication:
```
Authorization: Bearer <token>
```

### POST /admin/login

Authenticate admin user and get JWT token.

**Request**:
```json
{
  "email": "string (required)",
  "password": "string (required)"
}
```

**Response**:
```json
{
  "access_token": "string",
  "token_type": "bearer"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/admin/login \
  -H "Content-Type: application/json" \
  -d '{
    "email": "admin@futwa.om",
    "password": "admin123"
  }'
```

### POST /admin/upload

Upload a fatwa file (PDF, JSON, or TXT).

**Request** (multipart/form-data):
- `file`: File (required)
- `title`: string (required)
- `source_name`: string (required)
- `category`: string (optional)
- `url`: string (optional)

**Response**:
```json
{
  "job_id": "string",
  "status": "completed | processing | failed",
  "message": "string"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/admin/upload \
  -H "Authorization: Bearer <token>" \
  -F "file=@fatwa.json" \
  -F "title=حكم الزكاة" \
  -F "source_name=فتاوى الشيخ - الجزء الأول" \
  -F "category=المعاملات المالية"
```

### POST /admin/reindex

Reindex all fatwas in the vector database.

**Response**:
```json
{
  "status": "completed",
  "message": "string",
  "fatwas_processed": "integer"
}
```

**Example**:
```bash
curl -X POST http://localhost:8000/admin/reindex \
  -H "Authorization: Bearer <token>"
```

### GET /admin/fatwas

List all fatwas with pagination.

**Query Parameters**:
- `skip`: integer (default: 0)
- `limit`: integer (default: 50, max: 100)

**Response**:
```json
[
  {
    "id": "integer",
    "title": "string",
    "category": "string (nullable)",
    "source_name": "string",
    "url": "string (nullable)",
    "created_at": "datetime",
    "chunks_count": "integer"
  }
]
```

**Example**:
```bash
curl http://localhost:8000/admin/fatwas?skip=0&limit=10 \
  -H "Authorization: Bearer <token>"
```

### GET /admin/fatwas/{id}

Get detailed information about a specific fatwa.

**Response**:
```json
{
  "id": "integer",
  "title": "string",
  "category": "string (nullable)",
  "source_name": "string",
  "url": "string (nullable)",
  "original_text": "string",
  "metadata": "string (nullable)",
  "created_at": "datetime",
  "chunks": [
    {
      "id": "integer",
      "chunk_text": "string",
      "chunk_index": "integer",
      "page_or_time": "string (nullable)",
      "embedding_id": "string (nullable)"
    }
  ]
}
```

**Example**:
```bash
curl http://localhost:8000/admin/fatwas/1 \
  -H "Authorization: Bearer <token>"
```

### GET /admin/failures

Get list of failed/refused questions.

**Query Parameters**:
- `skip`: integer (default: 0)
- `limit`: integer (default: 50)

**Response**:
```json
[
  {
    "id": "integer",
    "session_id": "string",
    "user_message": "string",
    "confidence": "string",
    "was_refused": "boolean",
    "refusal_reason": "string (nullable)",
    "created_at": "datetime"
  }
]
```

**Example**:
```bash
curl http://localhost:8000/admin/failures \
  -H "Authorization: Bearer <token>"
```

## Utility Endpoints

### GET /

Root endpoint.

**Response**:
```json
{
  "app": "Futwa AI",
  "version": "1.0.0",
  "status": "running"
}
```

### GET /health

Health check endpoint.

**Response**:
```json
{
  "status": "healthy"
}
```

### GET /docs

Interactive API documentation (Swagger UI).

## Error Responses

All endpoints may return error responses:

**400 Bad Request**:
```json
{
  "detail": "Error message"
}
```

**401 Unauthorized**:
```json
{
  "detail": "Could not validate credentials"
}
```

**403 Forbidden**:
```json
{
  "detail": "Not enough permissions"
}
```

**404 Not Found**:
```json
{
  "detail": "Resource not found"
}
```

**422 Validation Error**:
```json
{
  "detail": [
    {
      "loc": ["body", "field"],
      "msg": "error message",
      "type": "error_type"
    }
  ]
}
```

**500 Internal Server Error**:
```json
{
  "detail": "Internal server error"
}
```

## Rate Limiting

- Default: 10 requests per minute per IP
- Configure via `RATE_LIMIT_PER_MINUTE` environment variable
- Rate limit headers:
  - `X-RateLimit-Limit`
  - `X-RateLimit-Remaining`
  - `X-RateLimit-Reset`

## Authentication Flow

1. Admin logs in via `/admin/login` with credentials
2. Backend returns JWT token
3. Client stores token
4. Client includes token in subsequent requests:
   ```
   Authorization: Bearer <token>
   ```
5. Token expires after 7 days (configurable)

## Best Practices

1. **Always handle errors**: Check status codes and handle error responses
2. **Use session IDs**: Pass session_id for conversation continuity
3. **Validate inputs**: Ensure data meets API requirements before sending
4. **Secure tokens**: Store JWT tokens securely (not in localStorage in production)
5. **Respect rate limits**: Implement backoff strategies
6. **Handle timeouts**: Set appropriate timeout values for requests
