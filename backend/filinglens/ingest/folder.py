"""Ingest PDFs from a folder laid out as <root>/<SYMBOL>/<file>.pdf.

Metadata for each PDF comes from an optional sidecar `<file>.json`:
    {"title": "...", "doc_type": "annual_report", "filed_on": "2025-07-14", "source_url": "https://..."}
and company names from an optional `<root>/<SYMBOL>/company.json`: {"name": "Infosys Ltd"}.
Anything missing falls back to sensible defaults derived from the file name.

This is the most reliable way to build the index: download annual reports and results
PDFs from the company's investor-relations page or the exchange, drop them in, run ingest.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..embeddings import Embedder
from ..store import Store
from .pipeline import ChunkingConfig, DocMeta, IngestResult, ingest_pdf


def _title_from_filename(path: Path) -> str:
    words = re.sub(r"[_\-]+", " ", path.stem).strip()
    return words[:1].upper() + words[1:] if words else path.name


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def iter_folder(root: str | Path, companies: dict[str, str] | None = None) -> list[tuple[Path, DocMeta]]:
    root = Path(root)
    companies = companies or {}
    items: list[tuple[Path, DocMeta]] = []
    for company_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        symbol = company_dir.name.upper()
        company_meta = _read_json(company_dir / "company.json")
        company_name = company_meta.get("name") or companies.get(symbol) or symbol
        for pdf in sorted(company_dir.glob("*.pdf")):
            sidecar = _read_json(pdf.with_suffix(".json"))
            items.append(
                (
                    pdf,
                    DocMeta(
                        company=symbol,
                        company_name=company_name,
                        title=sidecar.get("title") or _title_from_filename(pdf),
                        doc_type=sidecar.get("doc_type", "filing"),
                        filed_on=sidecar.get("filed_on"),
                        source_url=sidecar.get("source_url"),
                    ),
                )
            )
    return items


def ingest_folder(
    store: Store,
    embedder: Embedder,
    root: str | Path,
    config: ChunkingConfig = ChunkingConfig(),
    companies: dict[str, str] | None = None,
    force: bool = False,
) -> list[IngestResult]:
    return [ingest_pdf(store, embedder, path, meta, config, force) for path, meta in iter_folder(root, companies)]
