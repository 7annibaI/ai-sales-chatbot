from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from llama_index.core import Document

from app.db.session import db_session
from app.ingestion.chunking import chunk_text_words
from app.ingestion.parsers import ParsedFatwa, parse_json_file, parse_pdf_file, parse_text_file
from app.models.chunk import Chunk
from app.models.fatwa import Fatwa
from app.rag.index import make_doc_id, reset_index, to_document, upsert_documents


def _guess_source_name(path: Path) -> str:
    return path.stem


def _parse_any(path: Path) -> list[ParsedFatwa]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return parse_json_file(path)
    if suffix == ".pdf":
        return parse_pdf_file(path, source_name=_guess_source_name(path))
    return parse_text_file(path, source_name=_guess_source_name(path))


def ingest_path(path: Path) -> None:
    fatwas = _parse_any(path)
    if not fatwas:
        return

    docs: list[Document] = []
    now = datetime.now(UTC)
    now_iso = now.isoformat()

    with db_session() as db:
        for pf in fatwas:
            # upsert fatwa by fatwa_uid
            existing = db.query(Fatwa).filter(Fatwa.fatwa_uid == pf.fatwa_uid).one_or_none()
            if existing:
                f = existing
                f.title = pf.title
                f.category = pf.category
                f.source_name = pf.source_name
                f.url = pf.url
                f.page_or_time = pf.page_or_time
                f.content_text = pf.content_text
                # delete old chunks (will be re-created)
                db.query(Chunk).filter(Chunk.fatwa_id == f.id).delete()
                db.flush()
            else:
                f = Fatwa(
                    fatwa_uid=pf.fatwa_uid,
                    title=pf.title,
                    category=pf.category,
                    source_name=pf.source_name,
                    url=pf.url,
                    page_or_time=pf.page_or_time,
                    content_text=pf.content_text,
                )
                db.add(f)
                db.flush()

            chunks = chunk_text_words(pf.content_text)
            for ch in chunks:
                chroma_id = make_doc_id()
                db.add(
                    Chunk(
                        fatwa_id=f.id,
                        chunk_index=ch.index,
                        text=ch.text,
                        title=pf.title,
                        category=pf.category,
                        source_name=pf.source_name,
                        url=pf.url,
                        page_or_time=pf.page_or_time,
                        chroma_id=chroma_id,
                    )
                )
                docs.append(
                    to_document(
                        ch.text,
                        doc_id=chroma_id,
                        metadata={
                            "fatwa_uid": pf.fatwa_uid,
                            "title": pf.title,
                            "category": pf.category,
                            "source_name": pf.source_name,
                            "url": pf.url,
                            "page_or_time": pf.page_or_time,
                            "created_at": now_iso,
                            "chunk_index": ch.index,
                        },
                    )
                )

    upsert_documents(docs)

    try:
        os.unlink(str(path))
    except Exception:
        pass


def ingest_folder(folder: Path) -> None:
    for p in sorted(folder.glob("*")):
        if p.is_file():
            ingest_path(p)


def reindex_all() -> None:
    from sqlalchemy import select

    reset_index()
    docs: list[Document] = []
    with db_session() as db:
        rows = db.execute(select(Chunk)).scalars().all()
        for c in rows:
            docs.append(
                to_document(
                    c.text,
                    doc_id=c.chroma_id,
                    metadata={
                        "fatwa_id": c.fatwa_id,
                        "title": c.title,
                        "category": c.category,
                        "source_name": c.source_name,
                        "url": c.url,
                        "page_or_time": c.page_or_time,
                        "created_at": c.created_at.isoformat(),
                        "chunk_index": c.chunk_index,
                    },
                )
            )

    upsert_documents(docs)

