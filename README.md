# Futwa AI - Oman

A production-ready RAG-based chatbot that answers questions using authenticated fatwas of Sheikh Ahmed Al-Khalili.

## Overview

Futwa AI is a retrieval-based assistant (NOT a mufti) that:
- Answers ONLY from authenticated fatwa sources
- Always cites sources with page/time references
- Refuses when no reliable answer is found in the corpus
- Provides Arabic-first UX with RTL support
- Includes admin panel for content management

## Tech Stack

- **Backend**: Python FastAPI
- **RAG**: LlamaIndex + Chroma (local vector DB)
- **Database**: PostgreSQL
- **Auth**: JWT for admin routes
- **Frontend**: Next.js (App Router) + TypeScript + Tailwind
- **Deployment**: Docker Compose

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Node.js 18+ (for local development)
- Python 3.11+ (for local development)

### Run with Docker

```bash
# Start all services
docker compose up

# The application will be available at:
# - Frontend: http://localhost:3000
# - Backend API: http://localhost:8000
# - API Docs: http://localhost:8000/docs
```

### Initial Setup

```bash
# Create admin user
docker compose exec api python scripts/seed_admin.py

# Ingest sample fatwas
docker compose exec api python scripts/ingest.py /app/samples/sample_fatwas.json

# Default admin credentials:
# Email: admin@futwa.om
# Password: admin123 (change in production!)
```

## Development

### Backend (FastAPI)

```bash
cd apps/api
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run migrations
alembic upgrade head

# Start dev server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend (Next.js)

```bash
cd apps/web
npm install
npm run dev
```

### Run Tests

```bash
# Backend tests
cd apps/api
pytest

# Frontend tests
cd apps/web
npm run test:e2e
```

## Project Structure

```
/
├── apps/
│   ├── api/              # FastAPI backend
│   │   ├── app/
│   │   │   ├── api/      # API routes
│   │   │   ├── core/     # Config, security, dependencies
│   │   │   ├── models/   # SQLAlchemy models
│   │   │   ├── schemas/  # Pydantic schemas
│   │   │   ├── services/ # Business logic (RAG, ingestion)
│   │   │   └── main.py
│   │   ├── scripts/      # CLI tools (ingest, seed)
│   │   ├── tests/
│   │   └── alembic/      # Database migrations
│   └── web/              # Next.js frontend
│       ├── src/
│       │   ├── app/      # App router pages
│       │   ├── components/
│       │   └── lib/      # API client, utilities
│       └── tests/
├── packages/
│   └── shared/           # Shared types and utilities
├── infra/
│   └── docker-compose.yml
├── docs/                 # Architecture and API docs
├── samples/              # Sample fatwa data
└── Makefile
```

## Documentation

- [Architecture](docs/architecture.md) - System design and components
- [API Reference](docs/api.md) - API endpoints and contracts
- [Ingestion Guide](docs/ingestion.md) - How to add and manage fatwas
- [Safety Guidelines](docs/safety.md) - Content safety and refusal policies

## Features

### User Chat
- Arabic RTL chat interface
- Answer with source citations
- View retrieved excerpts for transparency
- Feedback buttons (👍 👎)
- Confidence levels and smart refusals

### Admin Panel
- Secure login with JWT
- Upload PDF, JSON, or text files
- View and manage fatwa sources
- Trigger re-indexing
- Review failed/refused questions

### RAG Pipeline
- Semantic search with Chroma
- Top-k retrieval with confidence scoring
- Context-aware answer generation
- Strict source attribution
- Automatic refusal when confidence is low

## Environment Variables

Create `.env` files in `apps/api/` and `apps/web/`:

**Backend (.env)**
```env
DATABASE_URL=postgresql://futwa:futwa@db:5432/futwa
JWT_SECRET=your-secret-key-change-in-production
FRONTEND_URL=http://localhost:3000
CORS_ORIGINS=http://localhost:3000
CHROMA_PERSIST_DIR=./chroma_data
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LLM_PROVIDER=openai
LLM_API_KEY=your-api-key
```

**Frontend (.env.local)**
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## License

Proprietary - All rights reserved

## Contact

For questions or support, please contact the development team.
