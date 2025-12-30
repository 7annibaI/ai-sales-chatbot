## Ingestion

### Supported inputs

- **PDF** (`.pdf`): text extraction via `pypdf`
- **JSON** (`.json`): list of objects (recommended)
- **Text** (anything else): treated as plain text

### JSON format

Each item should look like:

- `fatwa_id` (string, required)
- `title` (string)
- `category` (string)
- `source_name` (string)
- `url` (string, optional)
- `page_or_time` (string, optional)
- `content` (string, required)

### CLI

Inside the API container:

```bash
python -m scripts.ingest /samples
```

### Re-index

Admin can trigger re-index to rebuild Chroma from Postgres chunks:

- `POST /admin/reindex` (admin JWT required)

