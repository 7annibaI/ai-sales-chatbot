# Document Ingestion Guide

## Overview

The ingestion pipeline processes documents (PDF, JSON, TXT) and stores them in both the vector database (Chroma) and relational database (Postgres).

## Supported Formats

### PDF Files
- Extracts text using PyPDF2/pypdf
- Creates a single fatwa entry per PDF file
- Metadata: source_name, category, url (optional)

### JSON Files
- Expected format: Array of fatwa objects or single fatwa object
- Required fields: `content` or `text`
- Optional fields: `fatwa_id`, `title`, `category`, `source_name`, `url`, `page_or_time`

Example:
```json
[
  {
    "fatwa_id": "001",
    "title": "حكم الصلاة",
    "content": "نص الفتوى...",
    "source_name": "كتاب الفتاوى",
    "category": "الصلاة"
  }
]
```

### Text Files (.txt, .md)
- Plain text extraction
- Creates a single fatwa entry per file
- Metadata: source_name, category, url (optional)

## Chunking Strategy

- **Chunk Size**: 500 words (configurable)
- **Overlap**: 100 words between chunks
- Each chunk is stored with metadata linking it to the original fatwa

## Ingestion Methods

### 1. Admin Panel Upload

1. Login to `/admin`
2. Go to "رفع ملف" tab
3. Select file and optionally provide source name
4. Click "رفع"

### 2. CLI Script

```bash
cd apps/api
python scripts/ingest.py /path/to/folder --source-name "اسم المصدر" --category "الفئة" --url "https://example.com"
```

### 3. API Endpoint

```bash
curl -X POST http://localhost:8000/admin/upload \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -F "file=@document.pdf" \
  -F "source_name=اسم المصدر"
```

## Metadata Storage

Each fatwa and chunk stores:
- `fatwa_id`: Unique identifier
- `title`: Fatwa title
- `category`: Optional category
- `source_name`: Source name
- `url`: Optional URL
- `page_or_time`: Page number or timestamp
- `content`: Full text (fatwa) or chunk text
- `metadata`: Additional JSON metadata

## Re-indexing

To re-index all fatwas:
1. Use admin panel "Re-index" button (future feature)
2. Or delete and re-upload documents

## Best Practices

1. **Source Naming**: Use consistent source names for related documents
2. **Categories**: Use categories to organize fatwas
3. **URLs**: Include URLs if fatwas are available online
4. **Page Numbers**: Include page numbers for PDF sources
5. **Quality**: Ensure text extraction is accurate (check PDFs manually)

## Troubleshooting

### PDF Text Extraction Issues
- Some PDFs may have poor text extraction
- Consider OCR for scanned PDFs (not currently implemented)
- Check extracted text manually

### Large Files
- Very large files may take time to process
- Consider splitting into smaller files
- Monitor memory usage

### Duplicate Fatwas
- System checks for existing `fatwa_id`
- If found, updates existing fatwa and re-chunks
- Use unique `fatwa_id` values
