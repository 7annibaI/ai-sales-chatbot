# Futwa AI - فتوى AI

A RAG-based chatbot that answers questions using authenticated fatwas from Sheikh Ahmed Al-Khalili. Arabic-first UX with strict guardrails ensuring all answers are sourced and cited.

## Features

- 🔍 **RAG-based Retrieval**: Semantic search through fatwa corpus
- 📚 **Source Citations**: Every answer includes references
- 🛡️ **Safety Guardrails**: Content filtering and confidence thresholds
- 🌐 **Arabic-First**: RTL interface with Arabic typography
- 👨‍💼 **Admin Dashboard**: Upload, manage, and review content
- 📊 **Feedback System**: Track user satisfaction

## Quick Start

### Using Docker Compose (Recommended)

```bash
# Clone and navigate to repository
cd futwa-ai

# Start all services
cd infra
docker compose up -d

# Wait for services to initialize (first run downloads models)
docker compose logs -f api

# Access the application
# - Chat UI: http://localhost:3000
# - API Docs: http://localhost:8000/docs
# - Admin: http://localhost:3000/admin/login
```

### Default Admin Credentials

```
Email: admin@futwa.ai
Password: admin123
```

⚠️ **Change these in production!**

### Ingest Sample Data

```bash
# Copy sample data to container
docker cp samples/fatwas_sample.json futwa-api:/app/samples/

# Run ingestion
docker exec futwa-api python scripts/ingest.py /app/samples/fatwas_sample.json

# Verify
docker exec futwa-api python -c "from app.services.rag_service import get_rag_service; print(get_rag_service().get_collection_stats())"
```

## Development Setup

### Backend

```bash
cd apps/api

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/futwa"
export JWT_SECRET="your-secret-key"

# Run migrations
alembic upgrade head

# Seed admin user
python scripts/seed_admin.py

# Start server
uvicorn app.main:app --reload
```

### Frontend

```bash
cd apps/web

# Install dependencies
npm install

# Set environment
export NEXT_PUBLIC_API_URL="http://localhost:8000"

# Start dev server
npm run dev
```

## Project Structure

```
/
├── apps/
│   ├── api/                 # FastAPI backend
│   │   ├── app/
│   │   │   ├── core/        # Config, DB, Security
│   │   │   ├── models/      # SQLAlchemy models
│   │   │   ├── routers/     # API endpoints
│   │   │   ├── schemas/     # Pydantic schemas
│   │   │   └── services/    # Business logic
│   │   ├── scripts/         # CLI tools
│   │   ├── tests/           # pytest tests
│   │   └── alembic/         # DB migrations
│   │
│   └── web/                 # Next.js frontend
│       ├── src/app/         # App Router pages
│       └── tests/           # Playwright tests
│
├── packages/
│   └── shared/              # Shared types/utilities
│
├── infra/
│   └── docker-compose.yml   # Docker configuration
│
├── docs/                    # Documentation
│   ├── architecture.md
│   ├── ingestion.md
│   ├── safety.md
│   └── api.md
│
├── samples/                 # Sample data
│   └── fatwas_sample.json
│
└── README.md
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /chat | Send question, get answer |
| POST | /feedback | Submit feedback |
| POST | /admin/login | Admin authentication |
| POST | /admin/upload | Upload fatwa file |
| POST | /admin/reindex | Rebuild vector index |
| GET | /admin/fatwas | List all fatwas |
| GET | /admin/fatwas/:id | Get fatwa details |
| DELETE | /admin/fatwas/:id | Delete fatwa |
| GET | /admin/failures | List failed questions |
| GET | /admin/stats | System statistics |

## Environment Variables

```bash
# Database
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/futwa

# JWT
JWT_SECRET=your-secret-key
JWT_EXPIRATION_HOURS=24

# CORS
FRONTEND_URL=http://localhost:3000
CORS_ORIGINS=http://localhost:3000,http://localhost:8000

# Vector DB
CHROMA_PERSIST_DIR=./chroma_data

# Embeddings
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# LLM (optional)
LLM_PROVIDER=openai
LLM_API_KEY=your-api-key

# Admin
ADMIN_EMAIL=admin@futwa.ai
ADMIN_PASSWORD=admin123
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
npx playwright test
```

## Production Deployment

1. **Change default credentials**
2. **Set secure JWT_SECRET**
3. **Configure CORS_ORIGINS for your domain**
4. **Use managed PostgreSQL**
5. **Consider Pinecone for vector DB scaling**
6. **Set up monitoring and logging**

## Documentation

- [Architecture](docs/architecture.md) - System design and components
- [Ingestion](docs/ingestion.md) - Data import guide
- [Safety](docs/safety.md) - Content guidelines and guardrails
- [API](docs/api.md) - Complete API reference

## License

Proprietary - All rights reserved.

## Acknowledgments

Built to serve the Omani community with access to authenticated Islamic scholarship.

---

**تنبيه**: هذا مساعد بحث في فتاوى الشيخ أحمد الخليلي، وليس جهة إفتاء رسمية.
