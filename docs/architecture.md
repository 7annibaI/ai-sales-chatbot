## Architecture (MVP)

Futwa AI is a **retrieval-based assistant (RAG)** that answers **only** from an authenticated corpus. It is **not** a mufti.

### Components

- **Web** (`apps/web`): Next.js App Router (Arabic-first RTL) for chat and admin.
- **API** (`apps/api`): FastAPI providing chat + admin APIs.
- **Relational DB**: Postgres for fatwa records, chunks, feedback, and failure queue.
- **Vector DB**: Chroma (local persisted) for chunk embeddings and retrieval.

### Data flow

- Admin uploads sources → API ingests → stores full fatwa in Postgres + chunk rows → writes chunk embeddings into Chroma.
- User asks a question → API retrieves top-k chunks (k=6) → if weak match → refuse → else answer **extractively** from retrieved excerpts and returns citations.

