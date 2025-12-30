"""CLI script for ingesting documents."""
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy.orm import Session
from app.database import SessionLocal
from app.ingestion.processor import processor
import argparse


def ingest_folder(
    folder_path: str,
    source_name: str,
    category: str = None,
    url: str = None
):
    """Ingest all documents from a folder."""
    folder = Path(folder_path)
    if not folder.exists():
        print(f"Error: Folder {folder_path} does not exist")
        return
    
    db = SessionLocal()
    try:
        files = list(folder.glob("*"))
        pdf_files = [f for f in files if f.suffix.lower() == ".pdf"]
        json_files = [f for f in files if f.suffix.lower() == ".json"]
        txt_files = [f for f in files if f.suffix.lower() in [".txt", ".md"]]
        
        all_files = pdf_files + json_files + txt_files
        
        if not all_files:
            print(f"No supported files found in {folder_path}")
            return
        
        print(f"Found {len(all_files)} files to process")
        
        for file_path in all_files:
            print(f"Processing {file_path.name}...")
            try:
                file_ext = file_path.suffix.lower()
                
                if file_ext == ".pdf":
                    fatwas = processor.process_pdf(file_path, source_name, category, url)
                elif file_ext == ".json":
                    fatwas = processor.process_json(file_path, source_name)
                elif file_ext in [".txt", ".md"]:
                    fatwas = processor.process_txt(file_path, source_name, category, url)
                else:
                    print(f"Skipping unsupported file: {file_path.name}")
                    continue
                
                for fatwa_data in fatwas:
                    processor.ingest_fatwa(fatwa_data, db)
                    print(f"  ✓ Ingested fatwa: {fatwa_data['fatwa_id']}")
                
            except Exception as e:
                print(f"  ✗ Error processing {file_path.name}: {str(e)}")
                continue
        
        print(f"\nSuccessfully processed {len(all_files)} files")
        
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into Futwa AI")
    parser.add_argument("folder", help="Path to folder containing documents")
    parser.add_argument("--source-name", required=True, help="Source name for the documents")
    parser.add_argument("--category", help="Category for the documents")
    parser.add_argument("--url", help="URL for the source")
    
    args = parser.parse_args()
    
    ingest_folder(
        folder_path=args.folder,
        source_name=args.source_name,
        category=args.category,
        url=args.url
    )


if __name__ == "__main__":
    main()
