from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))

from filinglens.embeddings import HashingEmbedder  # noqa: E402
from filinglens.ingest import ChunkingConfig, ingest_folder  # noqa: E402
from filinglens.store import MemoryStore  # noqa: E402

DEMO_CORPUS = BACKEND / "data" / "demo"
DEMO_QUESTIONS = BACKEND / "eval" / "demo_questions.jsonl"


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def demo_store(embedder) -> MemoryStore:
    store = MemoryStore()
    results = ingest_folder(store, embedder, DEMO_CORPUS, ChunkingConfig())
    assert all(r.status == "added" for r in results), [r for r in results if r.status != "added"]
    return store
