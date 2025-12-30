.PHONY: help dev up down logs test lint clean seed ingest

# Default target
help:
	@echo "Futwa AI - Available Commands"
	@echo ""
	@echo "Docker Commands:"
	@echo "  make up        - Start all services"
	@echo "  make down      - Stop all services"
	@echo "  make logs      - View logs"
	@echo "  make build     - Rebuild containers"
	@echo ""
	@echo "Development:"
	@echo "  make dev-api   - Run API in dev mode"
	@echo "  make dev-web   - Run frontend in dev mode"
	@echo ""
	@echo "Database:"
	@echo "  make migrate   - Run migrations"
	@echo "  make seed      - Seed admin user"
	@echo ""
	@echo "Data:"
	@echo "  make ingest    - Ingest sample data"
	@echo "  make reindex   - Reindex vector DB"
	@echo ""
	@echo "Testing:"
	@echo "  make test-api  - Run backend tests"
	@echo "  make test-web  - Run frontend tests"
	@echo "  make test      - Run all tests"
	@echo ""
	@echo "Utilities:"
	@echo "  make lint      - Run linters"
	@echo "  make clean     - Clean up"

# Docker Commands
up:
	cd infra && docker compose up -d

down:
	cd infra && docker compose down

logs:
	cd infra && docker compose logs -f

build:
	cd infra && docker compose build

# Development
dev-api:
	cd apps/api && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

dev-web:
	cd apps/web && npm run dev

# Database
migrate:
	cd apps/api && alembic upgrade head

seed:
	cd apps/api && python scripts/seed_admin.py

# Data
ingest:
	docker exec futwa-api python scripts/ingest.py /app/samples/fatwas_sample.json

reindex:
	docker exec futwa-api python scripts/ingest.py --reindex

# Testing
test-api:
	cd apps/api && pytest -v

test-web:
	cd apps/web && npx playwright test

test: test-api

# Utilities
lint:
	cd apps/api && python -m flake8 app/
	cd apps/web && npm run lint

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name node_modules -exec rm -rf {} +
	find . -type d -name .next -exec rm -rf {} +
	rm -rf apps/api/chroma_data
	rm -rf infra/postgres_data

# Install dependencies
install-api:
	cd apps/api && pip install -r requirements.txt

install-web:
	cd apps/web && npm install

install: install-api install-web
