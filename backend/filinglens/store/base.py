"""Storage interface. Two implementations: in-memory (with file persistence) and Postgres + pgvector."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from ..models import Chunk, Document


class EmbedderMismatchError(RuntimeError):
    """Raised when an index built with one embedder is queried or extended with another."""


class Store(ABC):
    @abstractmethod
    def has_checksum(self, checksum: str) -> bool: ...

    @abstractmethod
    def add_document(self, doc: Document, chunks: list[Chunk], embeddings: np.ndarray, embedder_name: str) -> None: ...

    @abstractmethod
    def delete_document(self, doc_id: str) -> None: ...

    @abstractmethod
    def keyword_search(self, query: str, k: int, company: str | None = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def vector_search(self, vector: np.ndarray, k: int, company: str | None = None) -> list[tuple[Chunk, float]]: ...

    @abstractmethod
    def first_chunk(self, doc_id: str) -> Chunk | None:
        """The first chunk of a document (lowest page, then ordinal), used to cite a filing as a whole."""

    @abstractmethod
    def list_companies(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def list_documents(self, company: str | None = None) -> list[Document]: ...

    @abstractmethod
    def stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def log_query(self, record: dict[str, Any]) -> None: ...

    def embedder_name(self) -> str | None:
        """Name of the embedder the index was built with, or None for an empty index."""
        return None

    def check_embedder(self, embedder_name: str) -> None:
        existing = self.embedder_name()
        if existing is not None and existing != embedder_name:
            raise EmbedderMismatchError(
                f"Index was built with embedder {existing!r} but {embedder_name!r} is configured. "
                "Re-ingest into a fresh index or switch EMBEDDER back."
            )

    def close(self) -> None:  # pragma: no cover - trivial
        pass
