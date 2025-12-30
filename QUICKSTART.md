# Quick Start Guide

## Prerequisites

- Docker and Docker Compose installed
- OpenAI API key (for LLM) - get one at https://platform.openai.com

## Step 1: Clone and Setup

```bash
git clone <repo-url>
cd futwa-ai
```

## Step 2: Configure Environment

Create `apps/api/.env`:
```env
DATABASE_URL=postgresql://futwa_user:futwa_pass@postgres:5432/futwa_db
JWT_SECRET=your-secret-key-here
LLM_API_KEY=your-openai-api-key
```

Create `apps/web/.env.local`:
```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

## Step 3: Start Services

```bash
docker-compose -f infra/docker-compose.yml up -d
```

Wait for services to be healthy (about 30 seconds).

## Step 4: Initialize Database

```bash
# Run migrations
docker-compose -f infra/docker-compose.yml exec api alembic upgrade head

# Create admin user
docker-compose -f infra/docker-compose.yml exec api python scripts/seed_admin.py
```

Default admin credentials:
- Email: `admin@futwa.ai`
- Password: `admin123`

**⚠️ Change this password in production!**

## Step 5: Ingest Sample Data

```bash
docker-compose -f infra/docker-compose.yml exec api python scripts/ingest.py /app/samples --source-name "Sample Data"
```

## Step 6: Access the Application

- **User Chat**: http://localhost:3000
- **Admin Panel**: http://localhost:3000/admin/login
- **API Docs**: http://localhost:8000/docs

## Testing the Chat

Try asking:
- "ما حكم الصلاة في المسجد؟"
- "ما هي الزكاة؟"

## Troubleshooting

### Services won't start
- Check Docker is running: `docker ps`
- Check logs: `docker-compose -f infra/docker-compose.yml logs`

### Database connection errors
- Ensure Postgres container is healthy: `docker-compose -f infra/docker-compose.yml ps`
- Check DATABASE_URL in environment

### No answers in chat
- Ensure sample data is ingested
- Check API logs: `docker-compose -f infra/docker-compose.yml logs api`

### Admin login fails
- Ensure admin user is created: run seed script again
- Check JWT_SECRET is set

## Next Steps

1. Upload your own fatwa documents via admin panel
2. Review failed questions to improve the corpus
3. Customize safety rules in `apps/api/app/rag/service.py`
4. Adjust RAG parameters in `apps/api/app/config.py`

## Production Deployment

Before deploying:
1. Change `JWT_SECRET` to a strong random value
2. Change admin password
3. Set proper `CORS_ORIGINS`
4. Use environment-specific database URLs
5. Consider using Pinecone instead of local Chroma
6. Set up proper logging and monitoring
7. Configure HTTPS
