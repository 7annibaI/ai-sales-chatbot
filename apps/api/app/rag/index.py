from __future__ import annotations

import os
import uuid
from functools import lru_cache
from typing import Any, Iterable

import chromadb
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.settings import Settings as LlamaSettings
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from app.core.config import get_settings


COLLECTION_NAME = "futwa_chunks"


@lru_cache
def _embedding_model() -> BaseEmbedding:
    settings = get_settings()
    # Fast, local ONNX embeddings (no torch). Default is multilingual.
    return FastEmbedEmbedding(model_name=settings.embedding_model)


def _configure_llama():
    LlamaSettings.embed_model = _embedding_model()


@lru_cache
def chroma_client() -> chromadb.PersistentClient:
    settings = get_settings()
    if settings.vector_db_provider.lower() != "chroma":
        raise RuntimeError("Only Chroma is supported in this MVP (set VECTOR_DB_PROVIDER=chroma).")
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def _vector_store() -> ChromaVectorStore:
    client = chroma_client()
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return ChromaVectorStore(chroma_collection=collection)


@lru_cache
def get_index() -> VectorStoreIndex:
    _configure_llama()
    vector_store = _vector_store()
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


def reset_index() -> None:
    client = chroma_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    # clear cached index so it rebuilds
    get_index.cache_clear()


def upsert_documents(docs: Iterable[Document]) -> None:
    index = get_index()
    for d in docs:
        index.insert(d)


def make_doc_id() -> str:
    return uuid.uuid4().hex


def to_document(text: str, *, doc_id: str, metadata: dict[str, Any]) -> Document:
    return Document(text=text, doc_id=doc_id, metadata=metadata)

