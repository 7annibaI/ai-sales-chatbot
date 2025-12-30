.PHONY: up down logs api-shell api-test web-test

up:
	docker compose -f infra/docker-compose.yml up --build

down:
	docker compose -f infra/docker-compose.yml down -v

logs:
	docker compose -f infra/docker-compose.yml logs -f --tail=200

api-shell:
	docker compose -f infra/docker-compose.yml run --rm api bash

api-test:
	docker compose -f infra/docker-compose.yml run --rm api pytest -q

web-test:
	docker compose -f infra/docker-compose.yml run --rm web npm test

