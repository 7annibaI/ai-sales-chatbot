from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(alias="DATABASE_URL")
    jwt_secret: str = Field(alias="JWT_SECRET")

    frontend_url: str = Field(default="http://localhost:3000", alias="FRONTEND_URL")
    cors_origins: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")

    chroma_persist_dir: str = Field(default="/data/chroma", alias="CHROMA_PERSIST_DIR")
    vector_db_provider: str = Field(default="chroma", alias="VECTOR_DB_PROVIDER")
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        alias="EMBEDDING_MODEL",
    )

    llm_provider: str = Field(default="extractive", alias="LLM_PROVIDER")
    llm_api_key: str = Field(default="", alias="LLM_API_KEY")

    rag_score_threshold: float = Field(default=0.55, alias="RAG_SCORE_THRESHOLD")
    rag_top_k: int = 6

    rate_limit_per_minute: int = Field(default=20, alias="RATE_LIMIT_PER_MINUTE")

    admin_seed_email: str = Field(default="admin@futwa.ai", alias="ADMIN_SEED_EMAIL")
    admin_seed_password: str = Field(default="admin12345", alias="ADMIN_SEED_PASSWORD")

    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

