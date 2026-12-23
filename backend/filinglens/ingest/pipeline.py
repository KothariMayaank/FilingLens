"""Ingest one PDF: extract, chunk, embed, store. Idempotent by file checksum."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from ..embeddings import Embedder
from ..models import Chunk, Document
from ..store import Store
from ..text import chunk_pages, context_header, extract_pdf_pages

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocMeta:
    company: str
    company_name: str
    title: str
    doc_type: str = "filing"
    filed_on: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class ChunkingConfig:
    size: int = 250
    overlap: int = 40
    contextual_headers: bool = True


@dataclass
class IngestResult:
    status: str  # "added", "skipped" (already indexed) or "failed"
    source: str
    doc_id: str | None = None
    chunks: int = 0
    pages: int = 0
    reason: str | None = None


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_chunks(doc: Document, pages: list[str], config: ChunkingConfig) -> list[Chunk]:
    chunks = []
    for page, ordinal, text in chunk_pages(pages, config.size, config.overlap):
        header = context_header(doc.company_name, doc.company, doc.title, doc.filed_on, page)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:p{page}:c{ordinal}",
                doc_id=doc.doc_id,
                page=page,
                ordinal=ordinal,
                text=text,
                search_text=f"{header}\n{text}" if config.contextual_headers else text,
                company=doc.company,
                company_name=doc.company_name,
                title=doc.title,
                doc_type=doc.doc_type,
                filed_on=doc.filed_on,
                source_url=doc.source_url,
                source_name=doc.source_name,
            )
        )
    return chunks


def ingest_pdf(
    store: Store,
    embedder: Embedder,
    path: str | Path,
    meta: DocMeta,
    config: ChunkingConfig = ChunkingConfig(),
    force: bool = False,
) -> IngestResult:
    path = Path(path)
    try:
        checksum = file_checksum(path)
        if not force and store.has_checksum(checksum):
            return IngestResult("skipped", path.name, reason="already indexed")

        pages = extract_pdf_pages(path)
        if not any(p.strip() for p in pages):
            return IngestResult("failed", path.name, pages=len(pages), reason="no extractable text (scanned PDF? needs OCR)")

        doc = Document(
            doc_id=f"{meta.company}-{checksum[:12]}",
            company=meta.company,
            company_name=meta.company_name,
            title=meta.title,
            doc_type=meta.doc_type,
            filed_on=meta.filed_on,
            source_url=meta.source_url,
            source_name=path.name,
            checksum=checksum,
            page_count=len(pages),
        )
        chunks = build_chunks(doc, pages, config)
        embeddings = embedder.embed_documents([c.search_text for c in chunks])
        store.add_document(doc, chunks, embeddings, embedder.name)
        log.info("indexed %s: %d pages, %d chunks", path.name, len(pages), len(chunks))
        return IngestResult("added", path.name, doc.doc_id, len(chunks), len(pages))
    except Exception as exc:  # one bad file must not stop a batch
        log.exception("failed to ingest %s", path)
        return IngestResult("failed", path.name, reason=f"{type(exc).__name__}: {exc}")
