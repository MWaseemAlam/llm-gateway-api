from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import numpy as np

from app.rag.embeddings import EmbeddingModel


@dataclass
class StoredChunk:
    document_id: str
    chunk_index: int
    text: str
    vector: np.ndarray


@dataclass
class VectorStore:
    """
    In-memory cosine-similarity vector store.

    Same method signature (`upsert` / `search`) as you'd implement against
    Qdrant or pgvector, so swapping the backend in production means
    changing this one class - nothing upstream (RAG pipeline, routes)
    needs to change. Fine for demos/small corpora; not for production scale.
    """

    embedder: EmbeddingModel = field(default_factory=EmbeddingModel)
    _chunks: list[StoredChunk] = field(default_factory=list)

    def upsert(self, document_id: str, chunks: list[str]) -> int:
        vectors = self.embedder.embed_batch(chunks)
        for idx, (text, vector) in enumerate(zip(chunks, vectors)):
            self._chunks.append(
                StoredChunk(document_id=document_id, chunk_index=idx, text=text, vector=vector)
            )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[tuple[StoredChunk, float]]:
        if not self._chunks:
            return []

        query_vec = self.embedder.embed(query)
        matrix = np.stack([c.vector for c in self._chunks])
        scores = matrix @ query_vec  # vectors are already normalized -> cosine sim

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self._chunks[i], float(scores[i])) for i in top_indices]

    def delete_document(self, document_id: str) -> int:
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.document_id != document_id]
        return before - len(self._chunks)


def new_document_id() -> str:
    return str(uuid.uuid4())


# module-level singleton store (swap for a real DB-backed store in production)
_store = VectorStore()


def get_vector_store() -> VectorStore:
    return _store
