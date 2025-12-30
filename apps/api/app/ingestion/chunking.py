from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkedText:
    index: int
    text: str


def chunk_text_words(
    text: str,
    *,
    min_words: int = 300,
    max_words: int = 600,
    overlap_words: int = 80,
) -> list[ChunkedText]:
    words = [w for w in text.split() if w.strip()]
    if not words:
        return []

    chunks: list[ChunkedText] = []
    i = 0
    idx = 0
    while i < len(words):
        end = min(i + max_words, len(words))
        candidate = words[i:end]
        if len(candidate) < min_words and end < len(words):
            # extend a bit if too small and not last chunk
            end = min(i + min_words, len(words))
            candidate = words[i:end]

        chunk_text = " ".join(candidate).strip()
        if chunk_text:
            chunks.append(ChunkedText(index=idx, text=chunk_text))
            idx += 1

        if end >= len(words):
            break

        i = max(end - overlap_words, i + 1)

    return chunks

