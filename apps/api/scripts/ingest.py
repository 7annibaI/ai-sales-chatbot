"""CLI script for ingesting fatwa documents."""
import sys
import os
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app.core.database import SessionLocal
from app.services.ingestion_service import IngestionService


def ingest_file(file_path: str, title: str = None, source_name: str = None, category: str = None, url: str = None):
    """Ingest a single file."""
    db = SessionLocal()
    ingestion_service = IngestionService()
    
    try:
        path = Path(file_path)
        
        if not path.exists():
            print(f"❌ File not found: {file_path}")
            return
        
        print(f"📄 Processing: {path.name}")
        
        if path.suffix == '.json':
            count = ingestion_service.ingest_json_file(str(path), db)
            print(f"✅ Ingested {count} fatwa(s) from JSON")
        
        elif path.suffix == '.pdf':
            if not title or not source_name:
                print("❌ PDF files require --title and --source-name")
                return
            
            count = ingestion_service.ingest_pdf_file(
                str(path), db, title, source_name, category, url
            )
            print(f"✅ Ingested {count} fatwa(s) from PDF")
        
        elif path.suffix == '.txt':
            if not title or not source_name:
                print("❌ Text files require --title and --source-name")
                return
            
            count = ingestion_service.ingest_text_file(
                str(path), db, title, source_name, category, url
            )
            print(f"✅ Ingested {count} fatwa(s) from text file")
        
        else:
            print(f"❌ Unsupported file type: {path.suffix}")
            return
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


def ingest_directory(dir_path: str):
    """Ingest all JSON files in a directory."""
    db = SessionLocal()
    ingestion_service = IngestionService()
    
    try:
        path = Path(dir_path)
        
        if not path.is_dir():
            print(f"❌ Not a directory: {dir_path}")
            return
        
        json_files = list(path.glob("*.json"))
        
        if not json_files:
            print(f"❌ No JSON files found in: {dir_path}")
            return
        
        total = 0
        for json_file in json_files:
            print(f"📄 Processing: {json_file.name}")
            count = ingestion_service.ingest_json_file(str(json_file), db)
            total += count
            print(f"✅ Ingested {count} fatwa(s)")
        
        print(f"\n🎉 Total: {total} fatwa(s) ingested from {len(json_files)} file(s)")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


def reindex_all():
    """Reindex all fatwas."""
    db = SessionLocal()
    ingestion_service = IngestionService()
    
    try:
        print("🔄 Reindexing all fatwas...")
        count = ingestion_service.reindex_all(db)
        print(f"✅ Reindexed {count} fatwa(s)")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Ingest fatwa documents into the system")
    parser.add_argument("path", nargs="?", help="File or directory path to ingest")
    parser.add_argument("--title", help="Title for PDF/text files")
    parser.add_argument("--source-name", help="Source name for PDF/text files")
    parser.add_argument("--category", help="Category for the fatwa")
    parser.add_argument("--url", help="URL reference for the fatwa")
    parser.add_argument("--reindex", action="store_true", help="Reindex all fatwas")
    
    args = parser.parse_args()
    
    if args.reindex:
        reindex_all()
    elif args.path:
        path = Path(args.path)
        
        if path.is_file():
            ingest_file(args.path, args.title, args.source_name, args.category, args.url)
        elif path.is_dir():
            ingest_directory(args.path)
        else:
            print(f"❌ Path not found: {args.path}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
