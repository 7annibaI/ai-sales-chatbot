# Data Ingestion Guide

## Overview

Futwa AI supports ingesting fatwa content from multiple formats:
- PDF files (fatwa books)
- JSON files (pre-structured fatwas)
- Plain text files

## Ingestion Methods

### 1. Admin Dashboard Upload

The simplest method is through the admin dashboard:

1. Login at `/admin/login`
2. Click "رفع ملف جديد" (Upload new file)
3. Select your file (PDF, JSON, or TXT)
4. Wait for processing to complete

### 2. CLI Script

For bulk ingestion, use the CLI script:

```bash
# Ingest a single file
python scripts/ingest.py /path/to/file.json

# Ingest a folder
python scripts/ingest.py /path/to/folder/

# Ingest with category
python scripts/ingest.py /path/to/file.json --category worship

# Reindex all fatwas
python scripts/ingest.py --reindex
```

### 3. Docker Ingestion

```bash
# Copy files to container
docker cp samples/fatwas_sample.json futwa-api:/app/samples/

# Run ingestion
docker exec futwa-api python scripts/ingest.py /app/samples/fatwas_sample.json
```

## File Formats

### JSON Format

The recommended format for structured fatwas:

```json
{
  "fatwas": [
    {
      "title": "عنوان الفتوى",
      "title_ar": "عنوان الفتوى بالعربي",
      "content": "نص الفتوى الكامل...",
      "source_name": "اسم الكتاب أو المصدر",
      "category": "worship",
      "url": "رابط اختياري",
      "page_or_time": "ص 45"
    }
  ]
}
```

Or as a simple array:

```json
[
  {
    "title": "فتوى الصلاة",
    "content": "...",
    "source_name": "كتاب الفتاوى"
  }
]
```

### Categories

Available categories:
- `worship` - العبادات
- `transactions` - المعاملات
- `family` - الأسرة
- `ethics` - الأخلاق
- `beliefs` - العقيدة
- `general` - عام (default)

### PDF Files

PDFs are automatically processed:
1. Text is extracted using pypdf
2. Title is derived from filename
3. Content is chunked with overlap

### Text Files

Plain text files (`.txt`, `.md`):
- Entire content is treated as one fatwa
- Filename becomes the title
- Chunking is applied automatically

## Chunking Strategy

Text is chunked to optimize retrieval:

| Parameter | Default | Description |
|-----------|---------|-------------|
| chunk_size | 500 | Target words per chunk |
| overlap | 50 | Words overlap between chunks |

### Why Overlap?

Overlap ensures context isn't lost at chunk boundaries. When a question relates to content that spans two chunks, the overlap increases the chance of relevant retrieval.

## Metadata

Each chunk stores the following metadata:
- `fatwa_id`: Reference to parent fatwa
- `title`: Fatwa title
- `title_ar`: Arabic title
- `category`: Classification
- `source_name`: Source reference
- `url`: External link (if any)
- `page_or_time`: Page number or timestamp
- `chunk_index`: Position in sequence

## Reindexing

To rebuild the vector index:

```bash
# Via CLI
python scripts/ingest.py --reindex

# Via API
curl -X POST http://localhost:8000/admin/reindex \
  -H "Authorization: Bearer <token>"

# Via Admin Dashboard
Click "إعادة الفهرسة" button
```

## Best Practices

1. **Clean Content**: Remove headers, footers, and irrelevant text from PDFs
2. **Consistent Formatting**: Use JSON for structured content
3. **Proper Categories**: Assign appropriate categories for better filtering
4. **Source Attribution**: Always include source_name and page references
5. **Regular Reindexing**: After bulk changes, reindex for consistency

## Troubleshooting

### Common Issues

**PDF extraction fails**
- Ensure PDF is not scanned (OCR needed for scanned docs)
- Check file is not password protected

**Chunks too small/large**
- Adjust chunk_size in config
- Consider content-aware chunking for complex documents

**Arabic text issues**
- Ensure UTF-8 encoding
- Check for Unicode normalization issues
