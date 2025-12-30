.PHONY: help setup dev build test clean seed-admin ingest

help:
	@echo "Futwa AI - Makefile Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make setup          - Initial setup (install dependencies)"
	@echo "  make seed-admin     - Create admin user"
	@echo ""
	@echo "Development:"
	@echo "  make dev            - Start all services with docker-compose"
	@echo "  make build          - Build docker images"
	@echo ""
	@echo "Backend:"
	@echo "  make migrate        - Run database migrations"
	@echo "  make test-api       - Run backend tests"
	@echo "  make ingest         - Ingest sample data"
	@echo ""
	@echo "Frontend:"
	@echo "  make test-web       - Run frontend tests"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean          - Clean docker volumes and containers"

setup:
	@echo "Setting up..."
	cd apps/api && pip install -r requirements.txt
	cd apps/web && npm install

dev:
	docker-compose -f infra/docker-compose.yml up

build:
	docker-compose -f infra/docker-compose.yml build

migrate:
	cd apps/api && alembic upgrade head

seed-admin:
	cd apps/api && python scripts/seed_admin.py

ingest:
	cd apps/api && python scripts/ingest.py ../samples --source-name "Sample Data"

test-api:
	cd apps/api && pytest

test-web:
	cd apps/web && npm run test

clean:
	docker-compose -f infra/docker-compose.yml down -v
	docker system prune -f
