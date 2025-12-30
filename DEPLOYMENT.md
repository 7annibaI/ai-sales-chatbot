# Deployment Guide

This guide will help you deploy Futwa AI to production.

## Prerequisites

- Server with Docker and Docker Compose
- Domain name (optional but recommended)
- SSL certificate (Let's Encrypt recommended)
- OpenAI or Anthropic API key

## Quick Production Deployment

### 1. Server Setup

```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Install Docker Compose
sudo apt-get update
sudo apt-get install docker-compose-plugin

# Verify installation
docker --version
docker compose version
```

### 2. Clone Repository

```bash
git clone <your-repo-url> futwa-ai
cd futwa-ai
```

### 3. Configure Environment

```bash
# Create production .env file
cp .env.example .env
nano .env
```

**Required Environment Variables**:

```bash
# LLM Configuration (REQUIRED)
LLM_API_KEY=your-openai-or-anthropic-api-key-here
LLM_PROVIDER=openai
LLM_MODEL=gpt-4-turbo-preview

# Database (Use strong password)
DATABASE_URL=postgresql://futwa:STRONG_PASSWORD_HERE@db:5432/futwa

# Security (Use strong secret)
JWT_SECRET=GENERATE_STRONG_SECRET_HERE

# Frontend URL (Your domain)
FRONTEND_URL=https://your-domain.com
CORS_ORIGINS=https://your-domain.com

# Optional: Adjust these as needed
CHUNK_SIZE=500
CHUNK_OVERLAP=100
TOP_K=6
CONFIDENCE_THRESHOLD=0.65
```

**Generate Strong Secrets**:
```bash
# Generate JWT_SECRET
openssl rand -hex 32

# Generate database password
openssl rand -base64 24
```

### 4. Update Docker Compose for Production

Edit `infra/docker-compose.yml`:

```yaml
version: '3.8'

services:
  db:
    image: postgres:15-alpine
    container_name: futwa-db
    environment:
      POSTGRES_USER: futwa
      POSTGRES_PASSWORD: ${DB_PASSWORD}  # From .env
      POSTGRES_DB: futwa
    volumes:
      - postgres_data:/var/lib/postgresql/data
    restart: always
    networks:
      - futwa-network

  api:
    build:
      context: ../apps/api
      dockerfile: Dockerfile
    container_name: futwa-api
    environment:
      DATABASE_URL: ${DATABASE_URL}
      JWT_SECRET: ${JWT_SECRET}
      FRONTEND_URL: ${FRONTEND_URL}
      CORS_ORIGINS: ${CORS_ORIGINS}
      LLM_API_KEY: ${LLM_API_KEY}
      LLM_PROVIDER: ${LLM_PROVIDER}
      LLM_MODEL: ${LLM_MODEL}
    volumes:
      - chroma_data:/app/chroma_data
    depends_on:
      - db
    restart: always
    networks:
      - futwa-network

  web:
    build:
      context: ../apps/web
      dockerfile: Dockerfile.prod
    container_name: futwa-web
    environment:
      NEXT_PUBLIC_API_URL: ${API_URL}
    restart: always
    networks:
      - futwa-network

  nginx:
    image: nginx:alpine
    container_name: futwa-nginx
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - api
      - web
    restart: always
    networks:
      - futwa-network

volumes:
  postgres_data:
  chroma_data:

networks:
  futwa-network:
    driver: bridge
```

### 5. Create Production Dockerfile for Web

Create `apps/web/Dockerfile.prod`:

```dockerfile
FROM node:18-alpine AS builder

WORKDIR /app

COPY package*.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM node:18-alpine AS runner

WORKDIR /app

ENV NODE_ENV production

COPY --from=builder /app/next.config.js ./
COPY --from=builder /app/public ./public
COPY --from=builder /app/.next/standalone ./
COPY --from=builder /app/.next/static ./.next/static

EXPOSE 3000

CMD ["node", "server.js"]
```

Update `apps/web/next.config.js`:

```javascript
/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  swcMinify: true,
  output: 'standalone',
}

module.exports = nextConfig
```

### 6. Configure Nginx

Create `infra/nginx.conf`:

```nginx
events {
    worker_connections 1024;
}

http {
    upstream api {
        server api:8000;
    }

    upstream web {
        server web:3000;
    }

    # Redirect HTTP to HTTPS
    server {
        listen 80;
        server_name your-domain.com;
        return 301 https://$server_name$request_uri;
    }

    # HTTPS server
    server {
        listen 443 ssl http2;
        server_name your-domain.com;

        ssl_certificate /etc/nginx/ssl/cert.pem;
        ssl_certificate_key /etc/nginx/ssl/key.pem;
        ssl_protocols TLSv1.2 TLSv1.3;
        ssl_ciphers HIGH:!aNULL:!MD5;

        # Frontend
        location / {
            proxy_pass http://web;
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection 'upgrade';
            proxy_set_header Host $host;
            proxy_cache_bypass $http_upgrade;
        }

        # API
        location /api/ {
            proxy_pass http://api/;
            proxy_http_version 1.1;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }

        # API docs
        location /docs {
            proxy_pass http://api/docs;
        }

        location /openapi.json {
            proxy_pass http://api/openapi.json;
        }
    }
}
```

### 7. SSL Certificate with Let's Encrypt

```bash
# Install certbot
sudo apt-get install certbot

# Get certificate
sudo certbot certonly --standalone -d your-domain.com

# Copy certificates to nginx folder
sudo mkdir -p infra/ssl
sudo cp /etc/letsencrypt/live/your-domain.com/fullchain.pem infra/ssl/cert.pem
sudo cp /etc/letsencrypt/live/your-domain.com/privkey.pem infra/ssl/key.pem
```

### 8. Deploy

```bash
# Build and start services
cd infra
docker compose up -d --build

# View logs
docker compose logs -f

# Check status
docker compose ps
```

### 9. Initial Setup

```bash
# Create admin user
docker compose exec api python scripts/seed_admin.py

# Ingest sample data
docker compose exec api python scripts/ingest.py /app/samples/sample_fatwas.json

# Verify
curl https://your-domain.com/api/health
```

### 10. Change Admin Password

1. Login to admin panel: `https://your-domain.com/admin/login`
2. Use default credentials (admin@futwa.om / admin123)
3. **IMPORTANT**: Connect to database and update password:

```bash
docker compose exec api python -c "
from app.core.security import get_password_hash
from app.core.database import SessionLocal
from app.models.user import User

db = SessionLocal()
user = db.query(User).filter(User.email == 'admin@futwa.om').first()
user.hashed_password = get_password_hash('YOUR_NEW_STRONG_PASSWORD')
db.commit()
print('Password updated!')
"
```

## Managed Services (Recommended for Production)

### Database: AWS RDS PostgreSQL

```bash
# Update .env
DATABASE_URL=postgresql://username:password@your-db.rds.amazonaws.com:5432/futwa
```

### Vector DB: Pinecone

1. Create Pinecone account
2. Create index with 384 dimensions
3. Update `apps/api/app/services/rag_service.py` to use Pinecone

### File Storage: AWS S3

For uploaded files:
1. Create S3 bucket
2. Update upload endpoint to use S3
3. Store file paths in database

## Monitoring

### Logging

Set up centralized logging:

```bash
# Install logging driver
docker plugin install grafana/loki-docker-driver:latest --alias loki --grant-all-permissions

# Update docker-compose.yml
logging:
  driver: loki
  options:
    loki-url: "http://localhost:3100/loki/api/v1/push"
```

### Health Checks

```bash
# API health
curl https://your-domain.com/api/health

# Database health
docker compose exec db pg_isready -U futwa

# Check logs
docker compose logs --tail=100 api
```

### Metrics

Install Prometheus and Grafana:

```yaml
# Add to docker-compose.yml
prometheus:
  image: prom/prometheus
  volumes:
    - ./prometheus.yml:/etc/prometheus/prometheus.yml
  ports:
    - "9090:9090"

grafana:
  image: grafana/grafana
  ports:
    - "3001:3000"
  environment:
    - GF_SECURITY_ADMIN_PASSWORD=admin
```

## Backup Strategy

### Database Backup

```bash
# Manual backup
docker compose exec -T db pg_dump -U futwa futwa > backup_$(date +%Y%m%d).sql

# Automated daily backup (cron)
0 2 * * * cd /path/to/futwa-ai && docker compose exec -T db pg_dump -U futwa futwa | gzip > backups/backup_$(date +\%Y\%m\%d).sql.gz
```

### Vector DB Backup

```bash
# Backup Chroma data
tar -czf chroma_backup_$(date +%Y%m%d).tar.gz -C /var/lib/docker/volumes/ futwa_chroma_data
```

### Restore

```bash
# Restore database
cat backup.sql | docker compose exec -T db psql -U futwa -d futwa

# Restore Chroma
docker compose down
tar -xzf chroma_backup.tar.gz -C /var/lib/docker/volumes/
docker compose up -d
```

## Scaling

### Horizontal Scaling

```yaml
# docker-compose.yml
api:
  deploy:
    replicas: 3
```

Add load balancer in front of API replicas.

### Database Connection Pooling

Update `apps/api/app/core/database.py`:

```python
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
    pool_size=20,
    max_overflow=40
)
```

## Security Checklist

- [ ] Changed JWT_SECRET
- [ ] Changed database password
- [ ] Changed default admin password
- [ ] Enabled HTTPS/SSL
- [ ] Configured firewall (only 80, 443 open)
- [ ] Set up automatic security updates
- [ ] Enabled rate limiting
- [ ] Configured CORS properly
- [ ] Set up logging and monitoring
- [ ] Regular backups configured
- [ ] Updated all dependencies

## Maintenance

### Update Application

```bash
# Pull latest changes
git pull

# Rebuild and restart
cd infra
docker compose up -d --build

# Run migrations if needed
docker compose exec api alembic upgrade head
```

### Update Dependencies

```bash
# Backend
cd apps/api
pip install -U -r requirements.txt

# Frontend
cd apps/web
npm update
```

### Monitor Disk Space

```bash
# Check disk usage
df -h

# Clean Docker
docker system prune -a

# Check logs size
du -sh /var/lib/docker/containers/*/*-json.log
```

## Troubleshooting

### Service won't start
```bash
docker compose logs api
docker compose logs web
docker compose logs db
```

### Database connection issues
```bash
docker compose exec api python -c "from app.core.database import engine; engine.connect()"
```

### Chroma issues
```bash
docker compose exec api python -c "from app.services.rag_service import RAGService; r = RAGService(); print(r.get_collection_stats())"
```

## Support

For production support:
- Check logs: `docker compose logs -f`
- Review documentation in `docs/`
- Check API health: `/health` endpoint

## Cost Estimation

Monthly costs (USD):
- **VPS** (2 CPU, 4GB RAM): $20-40
- **Managed PostgreSQL**: $15-50
- **Domain + SSL**: $15
- **OpenAI API**: Variable (depends on usage)
- **Backups**: $5-10

**Total**: ~$60-120/month for small-medium traffic

## Performance Tuning

1. **Enable caching**: Add Redis for frequent queries
2. **CDN**: Use Cloudflare for static assets
3. **Optimize embeddings**: Use smaller model or cache results
4. **Database indexes**: Already configured in migrations
5. **Connection pooling**: Adjust pool size based on load

## Conclusion

Your Futwa AI instance is now ready for production! Remember to:
- Monitor logs regularly
- Keep backups updated
- Update dependencies
- Review failed questions
- Collect user feedback
- Improve content based on usage

Happy deploying! 🚀
