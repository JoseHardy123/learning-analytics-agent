"""Embedding backends for semantic memory (ChromaDB)."""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from ..logging import get_logger

log = get_logger("memory.embedding")


class EmbeddingModel:
    """sentence-transformers wrapper; L2-normalised so cosine == dot product."""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int((getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension)())
        log.info("embedding model ready: %s (dim=%d)", model_name, self.dim)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class HashEmbedding:
    """Deterministic, dependency-free embedder for explicit test configurations.

    Not semantically meaningful. Select explicitly with embedding_model: hash.
    """

    dim = 256

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in str(text).split():
                digest = hashlib.md5(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[row, idx] += sign
            norm = np.linalg.norm(out[row]) + 1e-9
            out[row] /= norm
        return out

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def build_embedder(name: str, device: str = "cpu"):
    if name in ("hash", "stub", "none"):
        return HashEmbedding()
    return EmbeddingModel(name, device=device)
