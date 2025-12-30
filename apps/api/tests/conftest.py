from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def test_client(tmp_path: Path):
    db_path = tmp_path / "test.db"
    chroma_dir = tmp_path / "chroma"
    chroma_dir.mkdir(parents=True, exist_ok=True)

    os.environ["DATABASE_URL"] = f"sqlite+pysqlite:///{db_path}"
    os.environ["JWT_SECRET"] = "test-secret"
    os.environ["CORS_ORIGINS"] = "http://localhost:3000"
    os.environ["CHROMA_PERSIST_DIR"] = str(chroma_dir)
    os.environ["RAG_SCORE_THRESHOLD"] = "0.99"  # make refusal easy in tests unless we ingest

    # Reload settings/session/index to pick up env vars (they are cached/globals).
    from app.core import config as config_mod

    config_mod.get_settings.cache_clear()

    from app.db import session as session_mod

    importlib.reload(session_mod)

    from app.db.base import Base
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=session_mod.engine)

    from app.rag import index as index_mod

    index_mod.get_index.cache_clear()
    index_mod.chroma_client.cache_clear()
    index_mod.reset_index()

    from app.main import create_app

    app = create_app()
    client = TestClient(app)
    yield client

