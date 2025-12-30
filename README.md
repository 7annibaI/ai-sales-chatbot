# Futwa AI

This repository contains the source code for Futwa AI, a retrieval-based assistant for fatwas of Sheikh Ahmed Al-Khalili.

## Structure

- `apps/web`: Next.js frontend (Chat + Admin)
- `apps/api`: FastAPI backend
- `packages/shared`: Shared types and utilities
- `infra`: Infrastructure configurations (Docker)
- `docs`: Documentation

## Getting Started

1.  Copy `.env.example` to `.env` (create one if needed).
2.  Run `docker-compose up --build` from the `infra` directory (or root via make).

## Tech Stack

- Backend: FastAPI, LlamaIndex, ChromaDB, Postgres
- Frontend: Next.js, Tailwind CSS
- Infrastructure: Docker Compose
