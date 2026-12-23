"""Text embedders.

`HashingEmbedder` is a deterministic, dependency-free baseline (hashed unigrams and
bigrams). It is lexical, not semantic, so it is the floor that real embeddings have to
beat in the evaluation, and it lets tests and CI run with no model download.

`FastEmbedEmbedder` runs a real sentence-embedding model (default BAAI/bge-small-en-v1.5,
384 dimensions) locally on CPU through ONNX, so there is no per-query API cost.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for feature in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2_normalize(self._vector(text)[None, :])[0]


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise RuntimeError("EMBEDDER=fastembed needs the fastembed package: pip install fastembed") from exc
        self._model = TextEmbedding(model_name=model_name)
        self._batch_size = batch_size
        self.name = f"fastembed:{model_name}"
        self.dim = int(len(next(iter(self._model.query_embed("dimension probe")))))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = list(self._model.passage_embed(texts, batch_size=self._batch_size))
        return _l2_normalize(np.asarray(vectors, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vector = next(iter(self._model.query_embed(text)))
        return _l2_normalize(np.asarray(vector, dtype=np.float32)[None, :])[0]


def make_embedder(kind: str, model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown EMBEDDER {kind!r}; expected 'hashing' or 'fastembed'")
