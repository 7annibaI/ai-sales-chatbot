# Futwa AI - Architecture Documentation

## Overview

Futwa AI is a RAG-based (Retrieval-Augmented Generation) chatbot that answers questions using authenticated fatwas from Sheikh Ahmed Al-Khalili. The system is designed with Arabic-first UX and strict guardrails to ensure answers are always sourced and cited.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface                           │
│                    (Next.js + Tailwind CSS)                      │
│    ┌──────────────────┐    ┌──────────────────────────────┐     │
│    │   Chat Interface  │    │      Admin Dashboard         │     │
│    │   (Arabic RTL)    │    │   (Upload, Manage, Review)   │     │
│    └────────┬─────────┘    └──────────────┬───────────────┘     │
└─────────────┼──────────────────────────────┼────────────────────┘
              │                              │
              ▼                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         API Gateway                              │
│                        (FastAPI)                                 │
│    ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐     │
│    │  /chat       │  │  /feedback   │  │  /admin/*        │     │
│    │  endpoint    │  │  endpoint    │  │  endpoints       │     │
│    └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘     │
│           │                 │                    │               │
│    ┌──────▼─────────────────▼────────────────────▼──────────┐   │
│    │                   Service Layer                         │   │
│    │  ┌──────────────┐  ┌─────────────┐  ┌───────────────┐  │   │
│    │  │ RAG Service  │  │  Ingestion  │  │    Auth       │  │   │
│    │  │ (Retrieval)  │  │   Service   │  │   Service     │  │   │
│    │  └──────┬───────┘  └──────┬──────┘  └───────────────┘  │   │
│    └─────────┼─────────────────┼────────────────────────────┘   │
└──────────────┼─────────────────┼────────────────────────────────┘
               │                 │
    ┌──────────▼──────┐  ┌──────▼──────────┐
    │   Chroma DB     │  │   PostgreSQL    │
    │  (Vector Store) │  │  (Relational)   │
    │  - Embeddings   │  │  - Fatwas       │
    │  - Chunks       │  │  - Users        │
    │  - Metadata     │  │  - Feedback     │
    └─────────────────┘  └─────────────────┘
```

## Core Components

### 1. Frontend (Next.js)

- **Chat Interface**: Arabic RTL layout with real-time messaging
- **Admin Dashboard**: Protected routes for content management
- **Responsive Design**: Mobile-first approach with Tailwind CSS

### 2. Backend (FastAPI)

- **Chat Router**: Handles user queries with rate limiting
- **Feedback Router**: Collects user feedback for improvement
- **Admin Router**: JWT-protected endpoints for management

### 3. RAG Pipeline

The RAG pipeline consists of:

1. **Query Processing**: Clean and prepare user input
2. **Embedding Generation**: Convert query to vector using multilingual model
3. **Retrieval**: Search Chroma for top-k similar chunks
4. **Answer Generation**: Compose answer from retrieved context
5. **Citation Attachment**: Include source information

### 4. Data Storage

- **PostgreSQL**: Relational data (fatwas, users, feedback, failed questions)
- **Chroma**: Vector embeddings with metadata for semantic search

## Data Flow

### User Query Flow

```
User Question
     │
     ▼
┌─────────────┐
│ Rate Limit  │──────▶ Reject if exceeded
│   Check     │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│   Safety    │──────▶ Refuse if unsafe
│   Filter    │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Embed      │
│  Query      │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Retrieve   │
│  Top-K      │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Score &    │──────▶ Refuse if low confidence
│  Validate   │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Compose    │
│  Answer     │
└──────┬──────┘
       │
       ▼
Response with Citations
```

### Ingestion Flow

```
Upload File (PDF/JSON/TXT)
        │
        ▼
┌───────────────┐
│ Parse Content │
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ Chunk Text    │
│ (with overlap)│
└───────┬───────┘
        │
        ▼
┌───────────────┐
│ Generate      │
│ Embeddings    │
└───────┬───────┘
        │
        ├──────────────────┐
        ▼                  ▼
┌───────────────┐  ┌───────────────┐
│ Store in      │  │ Store in      │
│ PostgreSQL    │  │ Chroma        │
└───────────────┘  └───────────────┘
```

## Security Measures

1. **JWT Authentication**: Admin routes protected with JWT tokens
2. **Rate Limiting**: Prevents abuse of chat endpoint
3. **Input Validation**: Pydantic schemas validate all inputs
4. **CORS Configuration**: Restricted to allowed origins
5. **Content Safety**: Filters for harmful content

## Technology Choices

| Component | Technology | Rationale |
|-----------|------------|-----------|
| Backend | FastAPI | Async support, auto OpenAPI docs, Pydantic integration |
| Vector DB | Chroma | Local-first, easy setup, good Python integration |
| Relational DB | PostgreSQL | Robust, scalable, great for structured data |
| Embeddings | sentence-transformers | Multilingual support, Arabic-capable |
| Frontend | Next.js 14 | App Router, SSR, TypeScript support |
| Styling | Tailwind CSS | RTL support, rapid development |
| Auth | JWT | Stateless, scalable |

## Scalability Considerations

1. **Vector DB**: Can switch to Pinecone via environment variable
2. **Caching**: Add Redis for frequently asked questions
3. **Load Balancing**: Stateless design allows horizontal scaling
4. **Batch Processing**: Ingestion can be queued for large uploads
