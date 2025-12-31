#!/usr/bin/env python3
"""Script to ingest fatwa sources from files or folders."""
import sys
import os
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.database import SessionLocal, engine, Base
from app.services.ingestion_service import IngestionService


def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest fatwa sources into the database and vector store"
    )
    parser.add_argument(
        "path",
        help="Path to file or folder to ingest"
    )
    parser.add_argument(
        "--source-name",
        help="Source name for the fatwas",
        default=None
    )
    parser.add_argument(
        "--category",
        help="Category for the fatwas",
        default="general",
        choices=["worship", "transactions", "family", "ethics", "beliefs", "general"]
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Reindex all existing fatwas"
    )
    
    args = parser.parse_args()
    
    # Create tables if they don't exist
    Base.metadata.create_all(bind=engine)
    
    db = SessionLocal()
    try:
        ingestion_service = IngestionService(db)
        
        if args.reindex:
            print("Reindexing all fatwas...")
            count = ingestion_service.reindex_all()
            print(f"Reindexed {count} chunks")
            return
        
        path = args.path
        
        if not os.path.exists(path):
            print(f"Error: Path does not exist: {path}")
            sys.exit(1)
        
        if os.path.isfile(path):
            print(f"Ingesting file: {path}")
            fatwas = ingestion_service.ingest_file(
                path,
                source_name=args.source_name,
                category=args.category
            )
            print(f"Ingested {len(fatwas)} fatwa(s)")
        else:
            print(f"Ingesting folder: {path}")
            fatwas = ingestion_service.ingest_folder(
                path,
                source_name=args.source_name,
                category=args.category
            )
            print(f"Ingested {len(fatwas)} fatwa(s)")
        
        # Show statistics
        stats = ingestion_service.rag_service.get_collection_stats()
        print(f"\nVector database now has {stats['total_chunks']} chunks")
        
    finally:
        db.close()


if __name__ == "__main__":
    main()
