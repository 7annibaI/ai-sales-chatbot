# Quick Start Guide

Get Futwa AI up and running in 5 minutes!

## Prerequisites

- Docker and Docker Compose installed
- OpenAI or Anthropic API key

## Step 1: Clone and Configure

```bash
# Clone the repository (if not already done)
cd futwa-ai

# Create environment file and add your API key
cp .env.example .env
nano .env  # Add your LLM_API_KEY
```

## Step 2: Start Everything

```bash
# Build and start all services
make setup
```

This command will:
1. Build Docker images
2. Start PostgreSQL, API, and Web services
3. Run database migrations
4. Create default admin user
5. Ingest sample fatwas

## Step 3: Access the Application

Open your browser:

- **Chat UI**: http://localhost:3000
- **Admin Panel**: http://localhost:3000/admin/login
- **API Docs**: http://localhost:8000/docs

**Default Admin Credentials**:
- Email: `admin@futwa.om`
- Password: `admin123`

⚠️ **Change the admin password in production!**

## Step 4: Test the Chat

1. Go to http://localhost:3000
2. Try asking: `ما حكم الصلاة في البيت؟`
3. You should get an answer with source citations

## Step 5: Add More Content

### Via Web UI
1. Login to admin panel
2. Click "رفع فتوى" (Upload Fatwa)
3. Upload your JSON, PDF, or TXT file

### Via CLI
```bash
# Ingest a JSON file
make ingest FILE=samples/sample_fatwas.json

# Or use Docker directly
docker compose exec api python scripts/ingest.py /app/path/to/file.json
```

## Common Commands

```bash
# View logs
make logs

# Stop services
make down

# Restart services
make restart

# Run tests
make test

# Reindex all fatwas
make reindex

# Backup database
make backup-db
```

## Troubleshooting

### Services won't start
```bash
# Check if ports are available
lsof -i :3000
lsof -i :8000
lsof -i :5432

# View logs for errors
make logs
```

### Chat returns errors
```bash
# Check if embeddings model is downloaded
make logs-api

# Verify database has fatwas
make shell-db
# Then: SELECT COUNT(*) FROM fatwas;
```

### Can't login to admin
```bash
# Recreate admin user
docker compose exec api python scripts/seed_admin.py
```

## Next Steps

1. Read the full [README.md](README.md)
2. Review [Architecture](docs/architecture.md)
3. Learn about [Ingestion](docs/ingestion.md)
4. Understand [Safety Guidelines](docs/safety.md)
5. Explore [API Documentation](docs/api.md)

## Getting Help

- Check logs: `make logs`
- Review documentation in `docs/`
- Test API: http://localhost:8000/docs

## Production Deployment

Before deploying to production:

1. ✅ Change `JWT_SECRET` in `.env`
2. ✅ Change admin password
3. ✅ Set strong database password
4. ✅ Configure production `CORS_ORIGINS`
5. ✅ Use managed PostgreSQL
6. ✅ Set up SSL/TLS
7. ✅ Configure backups
8. ✅ Enable monitoring

See README.md for full production deployment guide.

---

**Happy coding! 🚀**
