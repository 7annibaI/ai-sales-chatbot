from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from pypdf import PdfReader


@dataclass(frozen=True)
class ParsedFatwa:
    fatwa_uid: str
    title: str
    category: str
    source_name: str
    url: str | None
    page_or_time: str | None
    content_text: str


def parse_text_file(path: Path, *, source_name: str) -> list[ParsedFatwa]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [
        ParsedFatwa(
            fatwa_uid=path.stem,
            title=path.stem,
            category="",
            source_name=source_name,
            url=None,
            page_or_time=None,
            content_text=text,
        )
    ]


def parse_pdf_file(path: Path, *, source_name: str, url: str | None = None) -> list[ParsedFatwa]:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for i, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            parts.append(f"[صفحة {i}]\n{page_text}")
    full_text = "\n\n".join(parts).strip()
    if not full_text:
        return []
    return [
        ParsedFatwa(
            fatwa_uid=path.stem,
            title=path.stem,
            category="",
            source_name=source_name,
            url=url,
            page_or_time=None,
            content_text=full_text,
        )
    ]


def _as_str(v: Any) -> str:
    return "" if v is None else str(v)


def parse_json_file(path: Path) -> list[ParsedFatwa]:
    raw = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    items: Iterable[Any]
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict) and "items" in raw and isinstance(raw["items"], list):
        items = raw["items"]
    else:
        raise ValueError("JSON must be a list or {items:[...]}")

    out: list[ParsedFatwa] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        fatwa_uid = _as_str(it.get("fatwa_id") or it.get("fatwa_uid") or it.get("id") or "")
        if not fatwa_uid:
            continue
        out.append(
            ParsedFatwa(
                fatwa_uid=fatwa_uid,
                title=_as_str(it.get("title", "")),
                category=_as_str(it.get("category", "")),
                source_name=_as_str(it.get("source_name", "")),
                url=it.get("url"),
                page_or_time=_as_str(it.get("page_or_time") or it.get("page") or it.get("time") or "")
                or None,
                content_text=_as_str(it.get("content") or it.get("text") or ""),
            )
        )
    return [x for x in out if x.content_text.strip()]

