# Architecture Documentation

## Overview

Futwa AI is a retrieval-augmented generation (RAG) system built to answer questions using authenticated fatwas from Sheikh Ahmed Al-Khalili. The system is designed as a monorepo with clear separation between backend API, frontend web application, and shared utilities.

## System Architecture

```
┌─────────────────┐
│   Next.js Web   │ (User Chat + Admin Panel)
└────────┬────────┘
         │ HTTP/REST
┌────────▼────────┐
│  FastAPI Backend│
└────────┬────────┘
         │
    ┌────┴────┬──────────┐
    │         │          │
┌───▼───┐ ┌──▼───┐ ┌────▼────┐
│Postgres│ │Chroma│ │   LLM   │
│   DB   │ │Vector│ │ Provider│
└────────┘ └──────┘ └─────────┘
```

## Components

### Backend (FastAPI)

- **Location**: `apps/api/`
- **Main Entry**: `app/main.py`
- **Key Modules**:
  - `app/models.py`: SQLAlchemy database models
  - `app/rag/`: RAG system (vector store, embeddings, LLM, service)
  - `app/ingestion/`: Document processing and ingestion
  - `app/auth.py`: JWT authentication for admin routes

### Frontend (Next.js)

- **Location**: `apps/web/`
- **Features**:
  - User chat interface (Arabic RTL)
  - Admin panel for document management
  - Source citation display
  - Feedback collection

### Vector Database (Chroma)

- **Purpose**: Store document embeddings for semantic search
- **Location**: Persistent storage in `CHROMA_PERSIST_DIR`
- **Embeddings**: Multilingual sentence transformers model

### Relational Database (Postgres)

- **Purpose**: Store fatwa metadata, chunks, admin users, feedback
- **Migrations**: Alembic (`apps/api/alembic/`)

## Data Flow

1. **Ingestion**:
   - Admin uploads document (PDF/JSON/TXT)
   - Document is processed and chunked
   - Chunks are embedded and stored in Chroma
   - Metadata stored in Postgres

2. **Query**:
   - User submits question
   - Question is embedded
   - Similar chunks retrieved from Chroma
   - LLM generates answer from context
   - Sources cited from chunk metadata

3. **Refusal Logic**:
   - Safety checks (harmful content)
   - Low similarity score → refuse
   - No results → refuse
   - Always include disclaimer

## Security

- JWT authentication for admin routes
- Rate limiting on chat endpoint
- Input validation with Pydantic
- SQL injection protection (SQLAlchemy ORM)
- CORS configuration

## Environment Variables

See `apps/api/app/config.py` for all configuration options.
