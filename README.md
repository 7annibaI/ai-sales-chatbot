# Futwa AI (Oman) — MVP Monorepo

Futwa AI is a **retrieval-based assistant (RAG)** that answers **only** using authenticated fatwas of **Sheikh Ahmed Al-Khalili**. It **must always cite sources** and **must refuse** when an answer is not found in the corpus.

## Repo layout

```
/
  apps/
    web/               (Next.js: user chat + admin)
    api/               (FastAPI)
  packages/
    shared/            (types + shared utilities)
  infra/
    docker-compose.yml
  docs/
    architecture.md
    ingestion.md
    safety.md
    api.md
  samples/
  README.md
```

## Quick start (local dev)

1) Start everything:

```bash
make up
```

2) API will be on `http://localhost:8000` and Web on `http://localhost:3000`.

## Next steps

- See `docs/ingestion.md` to ingest `/samples`.
- See `docs/safety.md` for refusal rules.