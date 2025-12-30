import os
import json
from typing import List, Dict, Any
from llama_index.core import Document
from database import AsyncSessionLocal, Fatwa
from rag import ingest_documents
import asyncio

async def ingest_fatwa_data(fatwa_list: List[Dict[str, Any]]):
    """
    Ingests a list of fatwa dictionaries into both Postgres and ChromaDB.
    """
    
    # 1. Store in Postgres
    async with AsyncSessionLocal() as session:
        for item in fatwa_list:
            # Check if exists (naive check by title for now, ideally ID or hash)
            # For MVP we just insert. Real production needs deduplication.
            new_fatwa = Fatwa(
                title=item.get("title"),
                category=item.get("category"),
                source_name=item.get("source_name"),
                url=item.get("url"),
                page_or_time=item.get("page_or_time"),
                content_ar=item.get("content_ar"),
                metadata_json=item
            )
            session.add(new_fatwa)
        await session.commit()

    # 2. Create LlamaIndex Documents
    documents = []
    for item in fatwa_list:
        text = f"Title: {item.get('title')}\nQuestion/Answer: {item.get('content_ar')}"
        metadata = {
            "title": item.get("title"),
            "category": item.get("category"),
            "source_name": item.get("source_name"),
            "url": item.get("url"),
            "page_or_time": item.get("page_or_time"),
            "fatwa_id": str(item.get("id", ""))
        }
        # Filter None values from metadata
        metadata = {k: v for k, v in metadata.items() if v is not None}
        
        doc = Document(text=text, metadata=metadata)
        documents.append(doc)

    # 3. Ingest into Vector Store
    if documents:
        ingest_documents(documents)
    
    return len(documents)

if __name__ == "__main__":
    # Example usage for manual script execution
    # Load sample
    try:
        with open("/app/samples/fatwas.json", "r") as f:
            data = json.load(f)
            asyncio.run(ingest_fatwa_data(data))
            print("Ingestion complete.")
    except Exception as e:
        print(f"Error: {e}")
