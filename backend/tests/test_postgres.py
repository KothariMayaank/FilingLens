"""Postgres + pgvector store. Runs only when TEST_DATABASE_URL points at a database with pgvector
(CI starts one as a service container). The tables are dropped before and after."""

import os

import pytest

DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")

from .conftest import DEMO_CORPUS  # noqa: E402


def _reset(dsn):
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as conn:
        for table in ("query_log", "chunks", "documents", "meta"):
            conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")


@pytest.fixture
def pg_store(embedder):
    from filinglens.store.postgres import PostgresStore

    _reset(DSN)
    store = PostgresStore(DSN, embedder.dim)
    yield store
    store.close()
    _reset(DSN)


def test_postgres_store_matches_memory_store_behaviour(pg_store, embedder, demo_store):
    from filinglens.ingest import ingest_folder
    from filinglens.retrieval import RetrievalConfig, Retriever
    from filinglens.store import EmbedderMismatchError

    results = ingest_folder(pg_store, embedder, DEMO_CORPUS)
    assert [r.status for r in results] == ["added"] * 9
    assert [r.status for r in ingest_folder(pg_store, embedder, DEMO_CORPUS)] == ["skipped"] * 9

    stats = pg_store.stats()
    assert (stats["documents"], stats["chunks"]) == (9, demo_store.stats()["chunks"])
    assert [c["symbol"] for c in pg_store.list_companies()] == ["DSSL", "KAVTEX", "MALPOW"]

    retriever = Retriever(pg_store, embedder)
    for mode in ("bm25", "vector", "hybrid"):
        hits = retriever.retrieve("statutory auditors", RetrievalConfig(mode=mode, k=3), company="DSSL")
        assert hits and all(h.chunk.company == "DSSL" for h in hits)
        assert hits[0].chunk.page == 6

    doc = pg_store.list_documents("DSSL")[0]
    assert doc.filed_on and len(doc.checksum) == 64
    pg_store.delete_document(doc.doc_id)
    assert len(pg_store.list_documents("DSSL")) == 2

    pg_store.log_query({"question": "q", "refused": False, "n_citations": 1, "latency_ms": 5})
    assert pg_store.recent_queries(1)[0]["question"] == "q"

    with pytest.raises(EmbedderMismatchError):
        pg_store.check_embedder("some-other-embedder")
