from __future__ import annotations

from pathlib import Path


def test_chat_refuses_when_no_sources(test_client):
    r = test_client.post("/chat", json={"message": "ما حكم كذا؟", "session_id": "s1"})
    assert r.status_code == 200
    data = r.json()
    assert data["sources"] == []
    assert "لم أجد فتوى صريحة" in data["answer_ar"]
    assert data["confidence"] == "LOW"
    assert data["disclaimer"]


def test_admin_routes_are_protected(test_client):
    r = test_client.get("/admin/fatwas")
    assert r.status_code == 401


def test_ingestion_creates_chunks_and_metadata(test_client, tmp_path: Path):
    # Ingest sample json
    import json

    sample = tmp_path / "sample.json"
    content = "هذا نص فتوى تجريبية. " + ("كلمة " * 900)
    sample.write_text(
        json.dumps(
            [
                {
                    "fatwa_id": "demo-1",
                    "title": "فتوى تجريبية",
                    "category": "العبادات",
                    "source_name": "مجموعة تجريبية",
                    "url": "https://example.com/fatwa/demo-1",
                    "page_or_time": "ص 1",
                    "content": content,
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    from app.ingestion.service import ingest_path

    ingest_path(sample)

    # now /chat should find sources (we lower threshold for this test by reusing client env but set threshold low)
    import os
    from app.core import config as config_mod

    os.environ["RAG_SCORE_THRESHOLD"] = "0.0"
    config_mod.get_settings.cache_clear()

    r = test_client.post("/chat", json={"message": "فتوى تجريبية", "session_id": "s2"})
    assert r.status_code == 200
    data = r.json()
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["title"] == "فتوى تجريبية"
    assert data["sources"][0]["source_name"] == "مجموعة تجريبية"

