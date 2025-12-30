# Architecture

## Overview
Monorepo using Docker Compose.

### Services
1. **Postgres**: Relational data (Fatwas, Users, Feedback).
2. **API (FastAPI)**:
   - `/chat`: RAG pipeline (LlamaIndex + Chroma).
   - `/admin`: Management endpoints.
3. **Web (Next.js)**:
   - App Router.
   - Tailwind CSS.
   - Arabic RTL layout.

## Data Flow
User -> Web -> API -> LlamaIndex -> Chroma (Retrieval) -> LLM (Generation) -> User
