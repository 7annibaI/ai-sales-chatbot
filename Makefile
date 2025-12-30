.PHONY: up down build ingest test

up:
	cd infra && docker-compose up

down:
	cd infra && docker-compose down

build:
	cd infra && docker-compose build

ingest:
	# Requires API container to be running
	cd infra && docker-compose exec api python scripts/ingest.py

test:
	# Run backend tests (requires local environment or docker exec)
	cd apps/api && pytest
