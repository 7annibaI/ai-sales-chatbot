# Architecture Documentation

## System Overview

Futwa AI is a full-stack RAG (Retrieval-Augmented Generation) application designed to answer questions using authenticated fatwas from Sheikh Ahmed Al-Khalili.

## High-Level Architecture

```
┌─────────────┐
│   User      │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────┐
│  Next.js Frontend (Port 3000)   │
│  - Chat UI (Arabic RTL)          │
│  - Admin Panel                   │
└──────────┬──────────────────────┘
           │
           ▼ HTTP/REST
┌─────────────────────────────────┐
│   FastAPI Backend (Port 8000)   │
│  - Chat Endpoint                 │
│  - Admin Endpoints               │
│  - RAG Pipeline                  │
└──────┬──────────────┬───────────┘
       │              │
       ▼              ▼
┌──────────┐   ┌─────────────────┐
│PostgreSQL│   │  Chroma Vector  │
│  (5432)  │   │   Database      │
└──────────┘   └─────────────────┘
```

## Components

### 1. Frontend (Next.js)

**Location**: `apps/web/`

**Technology**: Next.js 14 with App Router, TypeScript, Tailwind CSS

**Features**:
- **User Chat Interface**: Arabic RTL chat UI with:
  - Real-time message streaming
  - Source citation display
  - Confidence indicators
  - Feedback collection (👍 👎)
  
- **Admin Panel**: Secure admin interface with:
  - JWT authentication
  - Fatwa upload (PDF, JSON, TXT)
  - Fatwa management and viewing
  - Failed questions review
  - System reindexing

**Key Files**:
- `src/app/page.tsx` - Main chat page
- `src/app/admin/` - Admin pages
- `src/components/ChatInterface.tsx` - Chat UI component
- `src/lib/api.ts` - API client

### 2. Backend (FastAPI)

**Location**: `apps/api/`

**Technology**: Python 3.11, FastAPI, SQLAlchemy

**Core Modules**:

#### a. API Layer (`app/api/`)
- `chat.py` - Chat endpoint
- `feedback.py` - Feedback collection
- `auth.py` - Admin authentication
- `admin.py` - Admin management endpoints

#### b. Services Layer (`app/services/`)
- `rag_service.py` - RAG pipeline implementation
- `ingestion_service.py` - Document processing and indexing

#### c. Data Layer (`app/models/`)
- `user.py` - Admin user model
- `fatwa.py` - Fatwa and chunk models
- `feedback.py` - Chat session and feedback models

### 3. RAG Pipeline

**Components**:

1. **Embedding Model**: 
   - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
   - Supports Arabic and multilingual text

2. **Vector Store**: 
   - Chroma (local, persistent)
   - Stores chunk embeddings with metadata

3. **LLM**: 
   - OpenAI GPT-4 or Anthropic Claude
   - Configurable via environment variables

4. **Retrieval Process**:
   ```
   User Question → Embed → Search Chroma (top-k=6) 
                                ↓
                        Retrieve chunks with scores
                                ↓
                        Calculate confidence
                                ↓
                        Generate answer with LLM
                                ↓
                        Return answer + sources
   ```

### 4. Database Schema

**PostgreSQL Tables**:

```sql
users
├── id (PK)
├── email (unique)
├── hashed_password
├── is_admin
└── created_at

fatwas
├── id (PK)
├── title
├── category
├── source_name
├── url
├── original_text
└── created_at

fatwa_chunks
├── id (PK)
├── fatwa_id (FK)
├── chunk_text
├── chunk_index
├── page_or_time
├── embedding_id (maps to Chroma)
└── created_at

chat_sessions
├── id (PK)
├── session_id (unique)
├── user_message
├── answer
├── confidence (enum)
├── was_refused
├── refusal_reason
└── created_at

feedback
├── id (PK)
├── session_id (FK)
├── rating (-1 or 1)
├── note
└── created_at
```

## Data Flow

### Chat Request Flow

1. User sends question via frontend
2. Backend receives POST /chat
3. RAG service:
   - Checks content safety
   - Generates embedding for question
   - Queries Chroma for top-k similar chunks
   - Calculates confidence based on scores
   - Generates answer using LLM with retrieved context
4. Creates chat_session record
5. Returns answer with sources and confidence
6. Frontend displays answer with citations

### Ingestion Flow

1. Admin uploads file via admin panel
2. Backend receives file (PDF/JSON/TXT)
3. Ingestion service:
   - Extracts text from file
   - Creates Fatwa record in PostgreSQL
   - Chunks text (500 words with 100-word overlap)
   - Generates embeddings for chunks
   - Stores chunks in PostgreSQL
   - Stores embeddings in Chroma with metadata
4. Returns success response

## Security

### Authentication
- JWT tokens for admin routes
- Tokens stored in localStorage (client)
- HTTP-only cookies recommended for production

### Content Safety
- Input validation with Pydantic
- Content safety checks for harmful queries
- Refusal system for sensitive topics:
  - Medical advice → refer to doctor
  - Legal advice → refer to lawyer
  - Self-harm → safety message + refusal

### API Security
- CORS configuration via environment
- Rate limiting (configurable)
- SQL injection prevention (ORM parameterized queries)
- File upload validation (type and size)

## Deployment

### Development
```bash
docker compose up
```

### Production Considerations
1. **Environment Variables**:
   - Set strong JWT_SECRET
   - Configure production DATABASE_URL
   - Set LLM_API_KEY

2. **Database**:
   - Use managed PostgreSQL (RDS, etc.)
   - Enable backups
   - Set up connection pooling

3. **Vector Store**:
   - Consider Pinecone for production
   - Or use managed Chroma

4. **Scaling**:
   - Horizontal scaling: Multiple API instances
   - Load balancer in front
   - Shared PostgreSQL and Chroma

5. **Monitoring**:
   - Add logging (structured JSON logs)
   - Set up error tracking (Sentry)
   - Monitor API performance

## Configuration

All configuration via environment variables:

**Backend (.env)**:
```env
DATABASE_URL=postgresql://...
JWT_SECRET=...
LLM_API_KEY=...
CHROMA_PERSIST_DIR=./chroma_data
EMBEDDING_MODEL=sentence-transformers/...
```

**Frontend (.env.local)**:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Performance

### Optimization Strategies

1. **Embedding Caching**: Embeddings stored in Chroma (persistent)
2. **Database Indexing**: Indexes on frequently queried fields
3. **Chunk Size**: 500 words (balance between context and precision)
4. **Top-K Retrieval**: 6 chunks (balance between recall and LLM context)

### Expected Performance

- **Chat Response**: 2-5 seconds
- **Ingestion**: ~1 second per chunk
- **Database Queries**: <100ms
- **Vector Search**: <200ms

## Future Enhancements

1. **Reranking**: Add reranker model for better retrieval
2. **Caching**: Cache common questions
3. **Arabic NLP**: Custom Arabic embeddings
4. **Multi-turn**: Conversation history support
5. **Analytics**: Usage analytics dashboard
