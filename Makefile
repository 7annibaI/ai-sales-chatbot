.PHONY: help install dev build up down logs clean test seed ingest

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Available targets:'
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install dependencies (requires Node.js and Python)
	@echo "Installing backend dependencies..."
	cd apps/api && pip install -r requirements.txt
	@echo "Installing frontend dependencies..."
	cd apps/web && npm install
	@echo "Done!"

dev: ## Start development servers (without Docker)
	@echo "Starting backend..."
	cd apps/api && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 &
	@echo "Starting frontend..."
	cd apps/web && npm run dev

build: ## Build Docker images
	@echo "Building Docker images..."
	cd infra && docker compose build

up: ## Start all services with Docker Compose
	@echo "Starting services..."
	cd infra && docker compose up -d
	@echo ""
	@echo "Services started!"
	@echo "  - Frontend: http://localhost:3000"
	@echo "  - Backend API: http://localhost:8000"
	@echo "  - API Docs: http://localhost:8000/docs"
	@echo ""
	@echo "Default admin credentials:"
	@echo "  Email: admin@futwa.om"
	@echo "  Password: admin123"
	@echo ""
	@echo "Run 'make logs' to view logs"
	@echo "Run 'make seed' to ingest sample data"

down: ## Stop all services
	@echo "Stopping services..."
	cd infra && docker compose down

logs: ## View logs from all services
	cd infra && docker compose logs -f

logs-api: ## View API logs only
	cd infra && docker compose logs -f api

logs-web: ## View web logs only
	cd infra && docker compose logs -f web

logs-db: ## View database logs only
	cd infra && docker compose logs -f db

clean: ## Stop services and remove volumes
	@echo "Cleaning up..."
	cd infra && docker compose down -v
	@echo "Removed all containers and volumes"

restart: ## Restart all services
	@make down
	@make up

test: ## Run backend tests
	@echo "Running backend tests..."
	cd apps/api && pytest -v

test-watch: ## Run tests in watch mode
	cd apps/api && pytest -v --ff -x

seed: ## Seed admin user and sample data
	@echo "Seeding admin user..."
	cd infra && docker compose exec api python scripts/seed_admin.py
	@echo ""
	@echo "Ingesting sample fatwas..."
	cd infra && docker compose exec api python scripts/ingest.py /app/samples/sample_fatwas.json
	@echo ""
	@echo "Done! You can now login with:"
	@echo "  Email: admin@futwa.om"
	@echo "  Password: admin123"

ingest: ## Ingest a file (usage: make ingest FILE=/path/to/file.json)
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make ingest FILE=/path/to/file.json"; \
		exit 1; \
	fi
	cd infra && docker compose exec api python scripts/ingest.py /app/$(FILE)

reindex: ## Reindex all fatwas
	@echo "Reindexing all fatwas..."
	cd infra && docker compose exec api python scripts/ingest.py --reindex

shell-api: ## Open shell in API container
	cd infra && docker compose exec api bash

shell-db: ## Open PostgreSQL shell
	cd infra && docker compose exec db psql -U futwa -d futwa

migration-create: ## Create a new migration (usage: make migration-create MSG="message")
	@if [ -z "$(MSG)" ]; then \
		echo "Usage: make migration-create MSG='migration message'"; \
		exit 1; \
	fi
	cd apps/api && alembic revision --autogenerate -m "$(MSG)"

migration-up: ## Run migrations
	cd apps/api && alembic upgrade head

migration-down: ## Rollback last migration
	cd apps/api && alembic downgrade -1

status: ## Check service status
	cd infra && docker compose ps

setup: build up seed ## Complete setup: build, start, and seed data
	@echo ""
	@echo "✅ Setup complete!"
	@echo ""
	@echo "Access the application:"
	@echo "  - Chat UI: http://localhost:3000"
	@echo "  - Admin Panel: http://localhost:3000/admin/login"
	@echo "  - API Docs: http://localhost:8000/docs"
	@echo ""
	@echo "Admin credentials:"
	@echo "  Email: admin@futwa.om"
	@echo "  Password: admin123"

backup-db: ## Backup PostgreSQL database
	@echo "Creating database backup..."
	cd infra && docker compose exec -T db pg_dump -U futwa futwa > backup_$(shell date +%Y%m%d_%H%M%S).sql
	@echo "Backup created!"

restore-db: ## Restore database (usage: make restore-db FILE=backup.sql)
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make restore-db FILE=backup.sql"; \
		exit 1; \
	fi
	@echo "Restoring database from $(FILE)..."
	cd infra && cat ../$(FILE) | docker compose exec -T db psql -U futwa -d futwa

env-setup: ## Create .env files from examples
	@echo "Creating environment files..."
	@if [ ! -f apps/api/.env ]; then \
		cp apps/api/.env.example apps/api/.env; \
		echo "Created apps/api/.env"; \
	else \
		echo "apps/api/.env already exists"; \
	fi
	@if [ ! -f apps/web/.env.local ]; then \
		cp apps/web/.env.example apps/web/.env.local; \
		echo "Created apps/web/.env.local"; \
	else \
		echo "apps/web/.env.local already exists"; \
	fi
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "Created .env"; \
	else \
		echo ".env already exists"; \
	fi
	@echo "⚠️  Remember to set your LLM_API_KEY in .env"

check: ## Check system requirements
	@echo "Checking system requirements..."
	@command -v docker >/dev/null 2>&1 || { echo "❌ Docker is required but not installed."; exit 1; }
	@command -v docker compose >/dev/null 2>&1 || { echo "❌ Docker Compose is required but not installed."; exit 1; }
	@echo "✅ Docker: $(shell docker --version)"
	@echo "✅ Docker Compose: $(shell docker compose version)"
	@echo ""
	@echo "All requirements met!"
