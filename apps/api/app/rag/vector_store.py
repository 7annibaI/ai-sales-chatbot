"""Vector store management using Chroma."""
import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
from app.config import settings
import os
from app.rag.embeddings import embedding_model


class EmbeddingFunction:
    """Custom embedding function for Chroma."""
    def __call__(self, input_texts: List[str]) -> List[List[float]]:
        return embedding_model.embed_documents(input_texts)


class VectorStore:
    """Chroma vector store wrapper."""
    
    def __init__(self):
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_function = EmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="fatwas",
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(
        self,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: List[str]
    ):
        """Add documents to the vector store."""
        self.collection.add(
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
    
    def search(
        self,
        query_text: str,
        n_results: int = 6,
        min_score: float = 0.3
    ) -> List[Dict[str, Any]]:
        """Search for similar documents."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        # Format results
        formatted_results = []
        if results['ids'] and len(results['ids'][0]) > 0:
            for i in range(len(results['ids'][0])):
                result = {
                    'id': results['ids'][0][i],
                    'content': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i] if 'distances' in results else None
                }
                # Convert distance to similarity score (cosine distance -> similarity)
                if result['distance'] is not None:
                    similarity = 1 - result['distance']
                    result['similarity'] = similarity
                    if similarity >= min_score:
                        formatted_results.append(result)
                else:
                    formatted_results.append(result)
        
        return formatted_results
    
    def delete_by_fatwa_id(self, fatwa_id: str):
        """Delete all chunks for a fatwa."""
        # Get all chunks for this fatwa
        results = self.collection.get(
            where={"fatwa_id": fatwa_id}
        )
        if results['ids']:
            self.collection.delete(ids=results['ids'])
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        count = self.collection.count()
        return {
            "total_chunks": count
        }


vector_store = VectorStore()
