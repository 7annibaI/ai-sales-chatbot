# Ingestion Guide

This guide explains how to add and manage fatwa content in Futwa AI.

## Overview

Futwa AI supports three file formats for ingestion:
- **JSON**: Structured fatwa data (recommended)
- **PDF**: Fatwa books or documents
- **TXT**: Plain text files

## Ingestion Methods

### 1. Web UI (Recommended)

1. Log in to admin panel at `http://localhost:3000/admin/login`
2. Navigate to "رفع فتوى" (Upload Fatwa)
3. Select your file
4. Fill in required metadata:
   - Title
   - Source name
   - Category (optional)
   - URL (optional)
5. Click "رفع الفتوى" (Upload)

### 2. CLI Script

```bash
# Navigate to API directory
cd apps/api

# Ingest a JSON file
python scripts/ingest.py /path/to/fatwas.json

# Ingest a PDF (requires metadata)
python scripts/ingest.py /path/to/book.pdf \
  --title "كتاب الفتاوى" \
  --source-name "الشيخ أحمد الخليلي" \
  --category "العبادات" \
  --url "https://example.com/book"

# Ingest a text file
python scripts/ingest.py /path/to/fatwa.txt \
  --title "فتوى عن الصلاة" \
  --source-name "مصدر الفتوى"

# Ingest all JSON files in a directory
python scripts/ingest.py /path/to/directory/

# Reindex all existing fatwas
python scripts/ingest.py --reindex
```

## File Formats

### JSON Format (Recommended)

JSON files should contain an array of fatwa objects:

```json
[
  {
    "title": "حكم الصلاة في البيت",
    "category": "العبادات",
    "source_name": "فتاوى الشيخ أحمد الخليلي - الجزء الأول",
    "url": "https://example.com/fatwas/1",
    "page_or_time": "ص 45",
    "text": "السؤال: ما حكم صلاة الرجل في بيته؟\n\nالجواب: ...",
    "metadata": {
      "author": "الشيخ أحمد بن حمد الخليلي",
      "date": "2020-01-15",
      "topic": "الصلاة"
    }
  }
]
```

**Required Fields**:
- `title`: Fatwa title
- `source_name`: Source book/collection name
- `text`: Full fatwa text (question + answer)

**Optional Fields**:
- `category`: Category (e.g., "العبادات", "المعاملات")
- `url`: Link to original source
- `page_or_time`: Page number or timestamp
- `metadata`: Additional metadata as JSON object

### PDF Format

PDFs are extracted and treated as single fatwas. You must provide:
- Title
- Source name
- Category (optional)
- URL (optional)

The system will:
1. Extract all text from PDF
2. Create a single Fatwa record
3. Chunk the text automatically
4. Generate embeddings for chunks

### TXT Format

Plain text files work the same as PDFs. Provide metadata via CLI flags or web UI.

## Chunking Process

The system automatically chunks text:

**Parameters**:
- Chunk size: 500 words
- Overlap: 100 words
- Splitting: Word-based with context preservation

**Example**:
```
Original text: [1000 words]
↓
Chunk 1: words 1-500
Chunk 2: words 400-900
Chunk 3: words 800-1000
```

## Embedding Process

For each chunk:
1. Generate embedding using multilingual model
2. Store embedding in Chroma vector database
3. Store chunk metadata in PostgreSQL
4. Link chunk to parent Fatwa

**Embedding Model**:
- Default: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- Dimensions: 384
- Languages: Arabic, English, and 50+ languages

## Managing Content

### View Fatwas

Web UI: Navigate to "الفتاوى" in admin panel

### View Fatwa Details

Click on any fatwa to see:
- Full original text
- All chunks
- Metadata
- Embedding IDs

### Reindex

Reindexing rebuilds the vector database from scratch.

**When to reindex**:
- After changing chunking parameters
- After changing embedding model
- If vector database is corrupted
- To optimize performance

**How to reindex**:

Web UI:
1. Go to dashboard
2. Click "إعادة الفهرسة" (Reindex)
3. Confirm

CLI:
```bash
python scripts/ingest.py --reindex
```

**Warning**: Reindexing deletes all embeddings and recreates them. This may take time for large datasets.

## Best Practices

### 1. Data Preparation

- **Clean text**: Remove formatting artifacts
- **Structure**: Use clear question-answer format
- **Metadata**: Include comprehensive metadata
- **Categories**: Use consistent category names
- **Sources**: Always cite original sources

### 2. JSON Files

- **Validation**: Validate JSON before upload
- **Encoding**: Use UTF-8 encoding
- **Size**: Split large files (<1000 fatwas per file)
- **Naming**: Use descriptive filenames

### 3. Bulk Ingestion

```bash
# Process entire directory
for file in /path/to/fatwas/*.json; do
  python scripts/ingest.py "$file"
done
```

### 4. Quality Control

After ingestion:
1. Check admin panel for correct count
2. Test search with sample questions
3. Review failed questions periodically
4. Update content based on user feedback

## Troubleshooting

### Upload Fails

**Symptom**: Error during file upload

**Solutions**:
- Check file format is JSON/PDF/TXT
- Validate JSON syntax
- Ensure file size < 50MB
- Check server logs for details

### No Search Results

**Symptom**: Questions return no relevant fatwas

**Solutions**:
- Verify fatwas were ingested (check admin panel)
- Check if chunks were created
- Verify embeddings in Chroma
- Try reindexing

### Low Quality Results

**Symptom**: Search returns irrelevant fatwas

**Solutions**:
- Improve fatwa text quality
- Add more diverse content
- Adjust chunking parameters
- Consider custom Arabic embeddings

### Slow Ingestion

**Symptom**: Ingestion takes very long

**Solutions**:
- Use smaller batch sizes
- Check system resources
- Optimize database connections
- Consider faster embedding model

## Advanced Configuration

Edit `apps/api/app/core/config.py`:

```python
# Chunking
CHUNK_SIZE = 500  # words per chunk
CHUNK_OVERLAP = 100  # word overlap

# Retrieval
TOP_K = 6  # number of chunks to retrieve
CONFIDENCE_THRESHOLD = 0.65  # minimum similarity score

# Embedding
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
```

## Sample Dataset

A sample dataset is included in `samples/sample_fatwas.json` with 5 example fatwas. Use it to test the system:

```bash
# Via CLI
python scripts/ingest.py samples/sample_fatwas.json

# Via Docker
docker compose exec api python scripts/ingest.py /app/samples/sample_fatwas.json
```

## Data Schema

### Database Tables

**fatwas**:
- Stores original fatwa text and metadata
- One record per fatwa

**fatwa_chunks**:
- Stores chunked text
- Multiple records per fatwa
- Links to Chroma via `embedding_id`

### Vector Store (Chroma)

**Collection**: `fatwas`

**Metadata per vector**:
- `fatwa_id`: Link to database
- `title`: Fatwa title
- `category`: Category
- `source_name`: Source name
- `chunk_index`: Chunk position

## Production Considerations

### Scale

- Small (<1000 fatwas): Current setup is fine
- Medium (1000-10000): Consider Pinecone or managed Chroma
- Large (>10000): Distributed vector database

### Backup

```bash
# Backup PostgreSQL
pg_dump futwa > backup.sql

# Backup Chroma
tar -czf chroma_backup.tar.gz apps/api/chroma_data/
```

### Migration

To switch vector databases:
1. Export fatwas from PostgreSQL
2. Configure new vector DB
3. Run reindex with new configuration
