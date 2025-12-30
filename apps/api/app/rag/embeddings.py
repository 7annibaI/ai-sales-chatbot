"""Embedding generation."""
from sentence_transformers import SentenceTransformer
from typing import List
from app.config import settings
import os


class EmbeddingModel:
    """Wrapper for embedding model."""
    
    def __init__(self):
        model_name = settings.EMBEDDING_MODEL
        cache_dir = os.path.join(settings.CHROMA_PERSIST_DIR, "..", "models")
        os.makedirs(cache_dir, exist_ok=True)
        self.model = SentenceTransformer(model_name, cache_folder=cache_dir)
    
    def embed_query(self, text: str) -> List[float]:
        """Generate embedding for a query."""
        return self.model.encode(text, convert_to_numpy=True).tolist()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple documents."""
        return self.model.encode(texts, convert_to_numpy=True).tolist()


embedding_model = EmbeddingModel()
