import json
import shutil

import numpy as np
import pytest

from filinglens.ingest import ChunkingConfig, DocMeta, ingest_folder, ingest_pdf, iter_folder
from filinglens.store import EmbedderMismatchError, MemoryStore

from .conftest import DEMO_CORPUS

PDF = DEMO_CORPUS / "DSSL" / "DSSL_annual_report_FY25.pdf"
META = DocMeta("DSSL", "Deccan Software Services Ltd", "Annual Report FY2024-25", "annual_report", "2025-07-05")


def test_ingest_is_idempotent_by_checksum(embedder):
    store = MemoryStore()
    first = ingest_pdf(store, embedder, PDF, META)
    assert first.status == "added" and first.pages == 6 and first.chunks >= 6
    again = ingest_pdf(store, embedder, PDF, META)
    assert again.status == "skipped"
    assert len(store.documents) == 1 and len(store.chunks) == first.chunks
    forced = ingest_pdf(store, embedder, PDF, META, force=True)
    assert forced.status == "added" and len(store.chunks) == first.chunks  # replaced, not duplicated


def test_chunks_carry_citation_metadata_and_context_header(embedder):
    store = MemoryStore()
    ingest_pdf(store, embedder, PDF, META, ChunkingConfig(contextual_headers=True))
    chunk = next(c for c in store.chunks if c.page == 2)
    assert chunk.chunk_id.startswith("DSSL-") and ":p2:" in chunk.chunk_id
    assert chunk.search_text.startswith("Deccan Software Services Ltd (DSSL) | Annual Report FY2024-25, filed 2025-07-05 | page 2")
    assert chunk.search_text.endswith(chunk.text)
    assert "SYNTHETIC DEMO DOCUMENT" not in chunk.text  # running footer stripped

    plain = MemoryStore()
    ingest_pdf(plain, embedder, PDF, META, ChunkingConfig(contextual_headers=False))
    assert all(c.search_text == c.text for c in plain.chunks)


def test_bad_files_fail_without_stopping_the_batch(embedder, tmp_path):
    folder = tmp_path / "ACME"
    folder.mkdir()
    (folder / "broken.pdf").write_bytes(b"not a pdf")
    shutil.copy(PDF, folder / "good.pdf")
    store = MemoryStore()
    results = {r.source: r for r in ingest_folder(store, embedder, tmp_path)}
    assert results["broken.pdf"].status == "failed"
    assert results["good.pdf"].status == "added"


def test_folder_metadata_from_sidecars_with_filename_fallback(tmp_path):
    folder = tmp_path / "acme"
    folder.mkdir()
    (folder / "company.json").write_text(json.dumps({"name": "Acme Industries Ltd"}))
    shutil.copy(PDF, folder / "annual_report_2025.pdf")
    shutil.copy(PDF, folder / "q2-results.pdf")
    (folder / "q2-results.json").write_text(json.dumps({"title": "Q2 results", "doc_type": "results", "filed_on": "2025-10-20"}))
    items = {path.name: meta for path, meta in iter_folder(tmp_path)}
    assert items["annual_report_2025.pdf"].title == "Annual report 2025"
    assert items["annual_report_2025.pdf"].company == "ACME"
    assert items["q2-results.pdf"].doc_type == "results"
    assert all(m.company_name == "Acme Industries Ltd" for m in items.values())


def test_memory_store_persists_and_reloads(embedder, tmp_path):
    store = MemoryStore(tmp_path / "index")
    ingest_pdf(store, embedder, PDF, META)
    store.save()
    reloaded = MemoryStore(tmp_path / "index")
    assert reloaded.stats()["chunks"] == store.stats()["chunks"]
    assert reloaded.embedder_name() == embedder.name
    q = embedder.embed_query("statutory auditors")
    assert [c.chunk_id for c, _ in reloaded.vector_search(q, 3)] == [c.chunk_id for c, _ in store.vector_search(q, 3)]
    assert reloaded.list_companies() == [{"symbol": "DSSL", "name": "Deccan Software Services Ltd", "documents": 1, "chunks": len(store.chunks)}]


def test_store_refuses_to_mix_embedders(embedder):
    store = MemoryStore()
    ingest_pdf(store, embedder, PDF, META)
    with pytest.raises(EmbedderMismatchError):
        store.check_embedder("fastembed:BAAI/bge-small-en-v1.5")


def test_delete_document_removes_its_chunks(embedder, demo_store):
    doc_id = next(d.doc_id for d in demo_store.list_documents("KAVTEX"))
    before = len(demo_store.chunks)
    demo_store.delete_document(doc_id)
    assert doc_id not in demo_store.documents
    assert all(c.doc_id != doc_id for c in demo_store.chunks) and len(demo_store.chunks) < before
    assert demo_store.vector_search(np.ones(embedder.dim, dtype=np.float32) / np.sqrt(embedder.dim), 100)
