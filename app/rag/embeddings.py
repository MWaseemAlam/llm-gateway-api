from __future__ import annotations

import hashlib

import numpy as np


class EmbeddingModel:
    """
    Thin interface so the vector store never cares what produced the vectors.

    In production, swap `embed()` to call sentence-transformers
    (all-MiniLM-L6-v2) or an API-based embedding model (OpenAI
    text-embedding-3-small). This deterministic hash-based fallback keeps
    the project runnable with zero external downloads/API keys for demos,
    while keeping the exact same interface.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        # Deterministic pseudo-embedding: hash-seeded random vector, normalized.
        # Replace with a real model call for production semantic search quality.
        seed = int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=self.dim)
        return vec / np.linalg.norm(vec)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])
