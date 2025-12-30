# Futwa AI

مساعد البحث في فتاوى الشيخ أحمد الخليلي

Futwa AI is a retrieval-augmented generation (RAG) system that answers questions using authenticated fatwas from Sheikh Ahmed Al-Khalili. It is NOT a mufti, but a research assistant that always cites sources and refuses when answers are not found in the corpus.

## Features

- 🤖 **RAG-based Q&A**: Answers questions using authenticated fatwas
- 📚 **Source Citation**: Always includes source references
- 🛡️ **Safety Guardrails**: Refuses harmful or out-of-scope questions
- 👨‍💼 **Admin Panel**: Upload and manage fatwa sources
- 🌐 **Arabic-First UI**: RTL interface optimized for Arabic
- 🔒 **Secure**: JWT authentication for admin routes

## Tech Stack

- **Backend**: Python FastAPI
- **RAG**: LangChain + Chroma (vector DB)
- **Database**: PostgreSQL
- **Frontend**: Next.js 14 (App Router) + TypeScript + Tailwind
- **Auth**: JWT
- **Deployment**: Docker Compose

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+ (for local development)
- Node.js 20+ (for local development)

### Using Docker Compose (Recommended)

1. **Clone and setup**:
```bash
git clone <repo-url>
cd futwa-ai
```

2. **Start services**:
```bash
make dev
# or
docker-compose -f infra/docker-compose.yml up
```

3. **Initialize database and create admin user**:
```bash
# In another terminal
make migrate
make seed-admin
```

4. **Ingest sample data**:
```bash
make ingest
```

5. **Access**:
   - Web UI: http://localhost:3000
   - API: http://localhost:8000
   - Admin Panel: http://localhost:3000/admin/login
     - Default credentials: `admin@futwa.ai` / `admin123`

### Local Development

1. **Backend**:
```bash
cd apps/api
pip install -r requirements.txt
# Setup .env file with database URL
uvicorn app.main:app --reload
```

2. **Frontend**:
```bash
cd apps/web
npm install
npm run dev
```

3. **Database**:
```bash
# Start Postgres
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=futwa_pass -e POSTGRES_USER=futwa_user -e POSTGRES_DB=futwa_db postgres:15-alpine

# Run migrations
cd apps/api
alembic upgrade head

# Seed admin
python scripts/seed_admin.py
```

## Project Structure

```
/
├── apps/
│   ├── api/              # FastAPI backend
│   │   ├── app/
│   │   │   ├── main.py   # FastAPI app
│   │   │   ├── models.py # Database models
│   │   │   ├── rag/      # RAG system
│   │   │   └── ingestion/# Document processing
│   │   ├── scripts/      # CLI scripts
│   │   └── tests/        # Backend tests
│   └── web/              # Next.js frontend
│       ├── app/          # App Router pages
│       └── components/   # React components
├── packages/
│   └── shared/           # Shared types
├── infra/
│   └── docker-compose.yml
├── docs/                 # Documentation
└── samples/              # Sample data
```

## Configuration

### Environment Variables

Create `.env` files or set environment variables:

**Backend** (`apps/api/.env`):
```env
DATABASE_URL=postgresql://futwa_user:futwa_pass@localhost:5432/futwa_db
JWT_SECRET=change-me-in-production
FRONTEND_URL=http://localhost:3000
CORS_ORIGINS=http://localhost:3000
CHROMA_PERSIST_DIR=./data/chroma
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LLM_PROVIDER=openai
LLM_API_KEY=your-openai-key
LLM_MODEL=gpt-4o-mini
```

**Frontend** (`apps/web/.env.local`):
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Usage

### User Chat

1. Visit http://localhost:3000
2. Type your question in Arabic
3. View answer with sources
4. Provide feedback (👍/👎)

### Admin Panel

1. Login at http://localhost:3000/admin/login
2. Upload documents (PDF, JSON, TXT)
3. View fatwas and chunks
4. Review failed questions

### CLI Ingestion

```bash
cd apps/api
python scripts/ingest.py /path/to/folder \
  --source-name "اسم المصدر" \
  --category "الفئة" \
  --url "https://example.com"
```

## Testing

### Backend Tests
```bash
cd apps/api
pytest
```

### Frontend Tests
```bash
cd apps/web
npm run test
```

## Documentation

- [Architecture](docs/architecture.md)
- [API Documentation](docs/api.md)
- [Ingestion Guide](docs/ingestion.md)
- [Safety Guidelines](docs/safety.md)

## Safety & Disclaimer

⚠️ **Important**: Futwa AI is a research assistant, NOT an official fatwa authority. Every response includes a disclaimer and cites sources. The system refuses to answer questions outside its corpus or that may be harmful.

See [Safety Guidelines](docs/safety.md) for details.

## License

[Your License Here]

## Contributing

[Contributing Guidelines]

## Support

[Support Information]
