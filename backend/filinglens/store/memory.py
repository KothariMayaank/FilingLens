"""In-memory store with optional persistence to a directory.

Good for development, tests, the evaluation grid (which builds many throwaway indexes)
and small deployments. Brute-force cosine search is fast enough for tens of thousands of
chunks; beyond that, use the Postgres store.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..bm25 import BM25
from ..models import Chunk, Document
from ..text import tokenize
from .base import Store


class MemoryStore(Store):
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.documents: dict[str, Document] = {}
        self.chunks: list[Chunk] = []
        self._vectors: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._bm25: BM25 | None = None
        self._embedder: str | None = None
        self._lock = threading.RLock()
        self.query_log: list[dict[str, Any]] = []
        if self.path and (self.path / "documents.jsonl").exists():
            self._load()

    # ----- persistence -------------------------------------------------
    def _load(self) -> None:
        assert self.path is not None
        meta = json.loads((self.path / "meta.json").read_text())
        self._embedder = meta.get("embedder")
        with (self.path / "documents.jsonl").open() as fh:
            for line in fh:
                doc = Document(**json.loads(line))
                self.documents[doc.doc_id] = doc
        with (self.path / "chunks.jsonl").open() as fh:
            self.chunks = [Chunk(**json.loads(line)) for line in fh]
        matrix = np.load(self.path / "embeddings.npy")
        self._vectors = list(matrix)
        self._invalidate()

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            self.path.mkdir(parents=True, exist_ok=True)
            tmp = self.path / ".tmp"
            tmp.mkdir(exist_ok=True)
            (tmp / "meta.json").write_text(json.dumps({"embedder": self._embedder}))
            with (tmp / "documents.jsonl").open("w") as fh:
                for doc in self.documents.values():
                    fh.write(json.dumps(asdict(doc)) + "\n")
            with (tmp / "chunks.jsonl").open("w") as fh:
                for chunk in self.chunks:
                    fh.write(json.dumps(asdict(chunk)) + "\n")
            dim = self._vectors[0].shape[0] if self._vectors else 0
            matrix = np.stack(self._vectors) if self._vectors else np.zeros((0, dim), dtype=np.float32)
            np.save(tmp / "embeddings.npy", matrix)
            for item in tmp.iterdir():  # swap files in only once all of them are written
                item.replace(self.path / item.name)
            tmp.rmdir()

    # ----- writes ------------------------------------------------------
    def _invalidate(self) -> None:
        self._matrix = None
        self._bm25 = None

    def embedder_name(self) -> str | None:
        return self._embedder

    def has_checksum(self, checksum: str) -> bool:
        return any(doc.checksum == checksum for doc in self.documents.values())

    def add_document(self, doc: Document, chunks: list[Chunk], embeddings: np.ndarray, embedder_name: str) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self._lock:
            self.check_embedder(embedder_name)
            if doc.doc_id in self.documents:
                self.delete_document(doc.doc_id)
            self._embedder = embedder_name
            self.documents[doc.doc_id] = doc
            self.chunks.extend(chunks)
            self._vectors.extend(np.asarray(embeddings, dtype=np.float32))
            self._invalidate()

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self.documents.pop(doc_id, None)
            keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
            self.chunks = [self.chunks[i] for i in keep]
            self._vectors = [self._vectors[i] for i in keep]
            self._invalidate()

    # ----- reads -------------------------------------------------------
    def _ensure_indexes(self) -> tuple[np.ndarray, BM25]:
        with self._lock:
            if self._matrix is None:
                self._matrix = np.stack(self._vectors) if self._vectors else np.zeros((0, 1), dtype=np.float32)
            if self._bm25 is None:
                bm25 = BM25()
                for chunk in self.chunks:
                    bm25.add(tokenize(chunk.search_text))
                self._bm25 = bm25
            return self._matrix, self._bm25

    def _mask(self, company: str | None) -> np.ndarray | None:
        if company is None:
            return None
        return np.fromiter((c.company == company for c in self.chunks), dtype=bool, count=len(self.chunks))

    @staticmethod
    def _top(scores: np.ndarray, k: int) -> list[int]:
        if k >= len(scores):
            order = np.argsort(-scores, kind="stable")
        else:
            part = np.argpartition(-scores, k)[:k]
            order = part[np.argsort(-scores[part], kind="stable")]
        return [int(i) for i in order]

    def keyword_search(self, query: str, k: int, company: str | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        _, bm25 = self._ensure_indexes()
        scores = bm25.scores(tokenize(query))
        mask = self._mask(company)
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        return [(self.chunks[i], float(scores[i])) for i in self._top(scores, k) if scores[i] > 0]

    def vector_search(self, vector: np.ndarray, k: int, company: str | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        matrix, _ = self._ensure_indexes()
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        mask = self._mask(company)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        return [(self.chunks[i], float(scores[i])) for i in self._top(scores, k) if np.isfinite(scores[i])]

    def first_chunk(self, doc_id: str) -> Chunk | None:
        chunks = [c for c in self.chunks if c.doc_id == doc_id]
        return min(chunks, key=lambda c: (c.page, c.ordinal)) if chunks else None

    def list_companies(self) -> list[dict[str, Any]]:
        docs_per: dict[str, int] = defaultdict(int)
        chunks_per: dict[str, int] = defaultdict(int)
        names: dict[str, str] = {}
        for doc in self.documents.values():
            docs_per[doc.company] += 1
            names[doc.company] = doc.company_name
        for chunk in self.chunks:
            chunks_per[chunk.company] += 1
        return [
            {"symbol": s, "name": names[s], "documents": docs_per[s], "chunks": chunks_per[s]}
            for s in sorted(names, key=lambda s: names[s].lower())
        ]

    def list_documents(self, company: str | None = None) -> list[Document]:
        docs = [d for d in self.documents.values() if company is None or d.company == company]
        return sorted(docs, key=lambda d: (d.company, d.filed_on or "", d.title))

    def stats(self) -> dict[str, Any]:
        return {
            "store": "memory",
            "companies": len({d.company for d in self.documents.values()}),
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "pages": sum(d.page_count for d in self.documents.values()),
            "embedder": self._embedder,
            "queries_logged": len(self.query_log),
        }

    def log_query(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.query_log.append(record)
            if self.path is not None:
                self.path.mkdir(parents=True, exist_ok=True)
                with (self.path / "query_log.jsonl").open("a") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
