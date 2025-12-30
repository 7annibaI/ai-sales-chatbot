# Ingestion Guide

## Supported Formats
- **JSON**: Structured list of fatwas.
- **PDF**: (Planned) Scanned or digital books.

## Manual Ingestion (JSON)
You can ingest the sample dataset by running:

```bash
make ingest
```

This runs `apps/api/scripts/ingest.py` inside the API container.

## Admin Panel Upload
1. Login to `/admin/login`.
2. Use the upload box to upload a `.json` file.
3. Format:
```json
[
  {
    "title": "...",
    "content_ar": "...",
    "source_name": "...",
    ...
  }
]
```
