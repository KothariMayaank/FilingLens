"""Postgres store: pgvector (HNSW, cosine) for semantic search and a generated tsvector
column (GIN) for keyword search, so both halves of hybrid retrieval run in one database.

Works with any Postgres that has the pgvector extension: local Docker
(pgvector/pgvector image), Supabase, Neon, RDS.
"""

from __future__ import annotations

import json
import threading
from datetime import date
from typing import Any

import numpy as np

from ..models import Chunk, Document
from ..text import tokenize
from .base import Store

_CHUNK_COLUMNS = """
    c.chunk_id, c.doc_id, c.page, c.ordinal, c.text, c.search_text,
    d.company, d.company_name, d.title, d.doc_type, d.filed_on, d.source_url, d.source_name
"""


def _schema(dim: int) -> list[str]:
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        """CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            company TEXT NOT NULL,
            company_name TEXT NOT NULL,
            title TEXT NOT NULL,
            doc_type TEXT NOT NULL,
            filed_on DATE,
            source_url TEXT,
            source_name TEXT NOT NULL,
            checksum TEXT NOT NULL UNIQUE,
            page_count INT NOT NULL,
            ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )""",
        "CREATE INDEX IF NOT EXISTS documents_company_idx ON documents (company)",
        f"""CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
            page INT NOT NULL,
            ordinal INT NOT NULL,
            text TEXT NOT NULL,
            search_text TEXT NOT NULL,
            tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
            embedding VECTOR({dim}) NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id)",
        "CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv)",
        "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)",
        """CREATE TABLE IF NOT EXISTS query_log (
            id BIGSERIAL PRIMARY KEY,
            ts TIMESTAMPTZ NOT NULL DEFAULT now(),
            question TEXT NOT NULL,
            company_filter TEXT,
            refused BOOLEAN NOT NULL,
            refusal_reason TEXT,
            n_citations INT NOT NULL,
            latency_ms INT NOT NULL,
            model TEXT,
            input_tokens INT,
            output_tokens INT,
            cost_usd DOUBLE PRECISION,
            client TEXT
        )""",
    ]


def _tsquery(query: str) -> str:
    """OR together the query's content words. websearch_to_tsquery ANDs them, which is too strict
    for natural-language questions; ts_rank_cd still rewards chunks that match more terms."""
    terms = sorted({t for t in tokenize(query) if t.isalnum()})
    return " | ".join(terms)


class PostgresStore(Store):
    def __init__(self, dsn: str, dim: int):
        import psycopg
        from pgvector.psycopg import register_vector

        self._lock = threading.Lock()
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.dim = dim
        for statement in _schema(dim):
            self.conn.execute(statement)
        register_vector(self.conn)
        self.conn.execute("SET hnsw.ef_search = 100")

    # ----- helpers -----------------------------------------------------
    @staticmethod
    def _row_to_chunk(row: tuple) -> Chunk:
        (chunk_id, doc_id, page, ordinal, text, search_text, company, company_name, title, doc_type, filed_on, source_url, source_name) = row[:13]
        return Chunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            page=page,
            ordinal=ordinal,
            text=text,
            search_text=search_text,
            company=company,
            company_name=company_name,
            title=title,
            doc_type=doc_type,
            filed_on=filed_on.isoformat() if isinstance(filed_on, date) else filed_on,
            source_url=source_url,
            source_name=source_name,
        )

    def embedder_name(self) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
        return row[0] if row else None

    # ----- writes ------------------------------------------------------
    def has_checksum(self, checksum: str) -> bool:
        with self._lock:
            return self.conn.execute("SELECT 1 FROM documents WHERE checksum = %s", (checksum,)).fetchone() is not None

    def add_document(self, doc: Document, chunks: list[Chunk], embeddings: np.ndarray, embedder_name: str) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"embedding dimension {embeddings.shape[1]} does not match table dimension {self.dim}")
        with self._lock:
            self.check_embedder(embedder_name)
            with self.conn.transaction():
                self.conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('embedder', %s) ON CONFLICT (key) DO NOTHING",
                    (embedder_name,),
                )
                self.conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc.doc_id,))
                self.conn.execute(
                    """INSERT INTO documents (doc_id, company, company_name, title, doc_type, filed_on,
                                              source_url, source_name, checksum, page_count)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (doc.doc_id, doc.company, doc.company_name, doc.title, doc.doc_type, doc.filed_on,
                     doc.source_url, doc.source_name, doc.checksum, doc.page_count),
                )
                with self.conn.cursor() as cur:
                    cur.executemany(
                        """INSERT INTO chunks (chunk_id, doc_id, page, ordinal, text, search_text, embedding)
                           VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                        [
                            (c.chunk_id, c.doc_id, c.page, c.ordinal, c.text, c.search_text, np.asarray(e, dtype=np.float32))
                            for c, e in zip(chunks, embeddings)
                        ],
                    )

    def delete_document(self, doc_id: str) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM documents WHERE doc_id = %s", (doc_id,))

    # ----- reads -------------------------------------------------------
    def keyword_search(self, query: str, k: int, company: str | None = None) -> list[tuple[Chunk, float]]:
        tsquery = _tsquery(query)
        if not tsquery:
            return []
        sql = f"""
            SELECT {_CHUNK_COLUMNS}, ts_rank_cd(c.tsv, q) AS score
            FROM chunks c JOIN documents d USING (doc_id), to_tsquery('english', %(q)s) q
            WHERE c.tsv @@ q AND (%(company)s::text IS NULL OR d.company = %(company)s)
            ORDER BY score DESC, c.chunk_id
            LIMIT %(k)s
        """
        with self._lock:
            rows = self.conn.execute(sql, {"q": tsquery, "company": company, "k": k}).fetchall()
        return [(self._row_to_chunk(r), float(r[13])) for r in rows]

    def vector_search(self, vector: np.ndarray, k: int, company: str | None = None) -> list[tuple[Chunk, float]]:
        sql = f"""
            SELECT {_CHUNK_COLUMNS}, 1 - (c.embedding <=> %(v)s) AS score
            FROM chunks c JOIN documents d USING (doc_id)
            WHERE (%(company)s::text IS NULL OR d.company = %(company)s)
            ORDER BY c.embedding <=> %(v)s
            LIMIT %(k)s
        """
        with self._lock:
            rows = self.conn.execute(sql, {"v": np.asarray(vector, dtype=np.float32), "company": company, "k": k}).fetchall()
        return [(self._row_to_chunk(r), float(r[13])) for r in rows]

    def first_chunk(self, doc_id: str) -> Chunk | None:
        sql = f"""SELECT {_CHUNK_COLUMNS} FROM chunks c JOIN documents d USING (doc_id)
                  WHERE c.doc_id = %s ORDER BY c.page, c.ordinal LIMIT 1"""
        with self._lock:
            row = self.conn.execute(sql, (doc_id,)).fetchone()
        return self._row_to_chunk(row) if row else None

    def list_companies(self) -> list[dict[str, Any]]:
        sql = """
            SELECT d.company, MAX(d.company_name), COUNT(DISTINCT d.doc_id), COUNT(c.chunk_id)
            FROM documents d LEFT JOIN chunks c USING (doc_id)
            GROUP BY d.company ORDER BY LOWER(MAX(d.company_name))
        """
        with self._lock:
            rows = self.conn.execute(sql).fetchall()
        return [{"symbol": r[0], "name": r[1], "documents": r[2], "chunks": r[3]} for r in rows]

    def list_documents(self, company: str | None = None) -> list[Document]:
        sql = """
            SELECT doc_id, company, company_name, title, doc_type, filed_on, source_url, source_name, checksum, page_count
            FROM documents WHERE (%(company)s::text IS NULL OR company = %(company)s)
            ORDER BY company, filed_on NULLS FIRST, title
        """
        with self._lock:
            rows = self.conn.execute(sql, {"company": company}).fetchall()
        return [
            Document(r[0], r[1], r[2], r[3], r[4], r[5].isoformat() if isinstance(r[5], date) else r[5], r[6], r[7], r[8], r[9])
            for r in rows
        ]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            companies, documents, pages = self.conn.execute(
                "SELECT COUNT(DISTINCT company), COUNT(*), COALESCE(SUM(page_count), 0) FROM documents"
            ).fetchone()
            (chunks,) = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            (queries,) = self.conn.execute("SELECT COUNT(*) FROM query_log").fetchone()
        return {
            "store": "postgres",
            "companies": companies,
            "documents": documents,
            "chunks": chunks,
            "pages": int(pages),
            "embedder": self.embedder_name(),
            "queries_logged": queries,
        }

    def log_query(self, record: dict[str, Any]) -> None:
        columns = ["question", "company_filter", "refused", "refusal_reason", "n_citations", "latency_ms",
                   "model", "input_tokens", "output_tokens", "cost_usd", "client"]
        values = [record.get(col) for col in columns]
        with self._lock:
            self.conn.execute(
                f"INSERT INTO query_log ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))})",
                values,
            )

    def recent_queries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            cur = self.conn.execute("SELECT * FROM query_log ORDER BY id DESC LIMIT %s", (limit,))
            names = [d.name for d in cur.description]
            return [json.loads(json.dumps(dict(zip(names, row)), default=str)) for row in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()
