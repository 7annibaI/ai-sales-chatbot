import os
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
from chromadb.config import Settings as ChromaSettings

# Configuration
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "/app/chroma_db")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Initialize Embedding Model
# using a multilingual model good for Arabic
Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL_NAME)

# Initialize Chroma
def get_vector_store():
    # Chroma client
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    chroma_collection = db.get_or_create_collection("fatwas")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    return vector_store

def get_index():
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    # Load index from storage if exists, else create empty (though typically we ingest separately)
    # LlamaIndex 'from_vector_store' is efficient as it doesn't load everything to memory
    index = VectorStoreIndex.from_vector_store(
        vector_store,
        storage_context=storage_context,
    )
    return index

def ingest_documents(documents):
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    return index
