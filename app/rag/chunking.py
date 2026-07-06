from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Simple sliding-window word-based chunker with overlap so context
    isn't lost at chunk boundaries. Good enough for demo/portfolio use;
    swap for a semantic/markdown-aware splitter (e.g. langchain's
    RecursiveCharacterTextSplitter) in production.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start = end - overlap
    return chunks
