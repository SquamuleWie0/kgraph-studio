"""L0: paragraph-first chunking. Split only when a paragraph exceeds the window,
and keep every chunk pointing back at its parent paragraph (small-to-big)."""

from __future__ import annotations


def paragraph_text(title: str, sentences: list[str]) -> str:
    return " ".join(s.strip() for s in sentences if s.strip())


def split(pid: str, text: str, max_words: int = 400, overlap: int = 64) -> list[dict]:
    words = text.split()
    if len(words) <= max_words:
        return [{"chunk_id": f"{pid}#0", "pid": pid, "text": text, "offset": 0}]

    chunks: list[dict] = []
    step = max(1, max_words - overlap)
    start = 0
    idx = 0
    while start < len(words):
        piece = words[start : start + max_words]
        chunks.append(
            {
                "chunk_id": f"{pid}#{idx}",
                "pid": pid,
                "text": " ".join(piece),
                "offset": start,
            }
        )
        idx += 1
        if start + max_words >= len(words):
            break
        start += step
    return chunks
