"""Answer questions about the filings themselves ("when was the last filing?", "which reports do you
have for TCS?") from document metadata.

Filing dates and titles live in each document's metadata, not in the PDF text, so passage search
cannot find them. These answers still cite a real page (the first page of each filing), and they
say plainly that they only cover what has been indexed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .models import Citation, Document
from .store import Store

_FILING_WORDS = r"(filings?|announcements?|disclosures?|documents?|reports?|results?|releases?|submissions?)"
_LATEST = re.compile(rf"\b(last|latest|most recent|newest|recent|recently)\b.*\b{_FILING_WORDS}\b", re.I)
_WHEN_FILED = re.compile(r"\bwhen\b.*\b(file|filed|filing|submitted|published|released)\b", re.I)
_LIST = re.compile(
    rf"\b(what|which|list|show|how many)\b.*\b{_FILING_WORDS}\b.*\b(have|indexed|available|are there|do you)\b"
    rf"|\b(list|show)\b.*\b{_FILING_WORDS}\b",
    re.I,
)

DOC_TYPE_WORDS = {
    "annual_report": ("annual report",),
    "results": ("result", "results"),
    "investor_presentation": ("presentation",),
    "call_transcript": ("transcript", "earnings call", "concall"),
}


@dataclass
class CatalogIntent:
    kind: str  # "latest" or "list"
    doc_type: str | None


def detect_intent(question: str) -> CatalogIntent | None:
    q = question.lower()
    if not (_LATEST.search(q) or _WHEN_FILED.search(q) or _LIST.search(q)):
        return None
    # "What was revenue in the latest results?" asks about content, not about the filing.
    if re.search(r"\b(revenue|profit|margin|ebitda|dividend|eps|growth|guidance|said|say)\b", q):
        return None
    doc_type = next((t for t, words in DOC_TYPE_WORDS.items() if any(w in q for w in words)), None)
    kind = "list" if _LIST.search(q) and not _LATEST.search(q) else "latest"
    return CatalogIntent(kind, doc_type)


def _fmt_date(iso: str | None) -> str:
    if not iso:
        return "an unrecorded date"
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%B %Y')}"


def _sorted(docs: list[Document]) -> list[Document]:
    return sorted(docs, key=lambda d: (d.filed_on or "", d.title), reverse=True)


def answer_from_catalog(store: Store, intent: CatalogIntent, company: str | None, limit: int = 5) -> tuple[str, list[Citation]] | None:
    docs = store.list_documents(company)
    if intent.doc_type:
        docs = [d for d in docs if d.doc_type == intent.doc_type]
    if not docs:
        return None
    docs = _sorted(docs)
    citations: list[Citation] = []
    for doc in docs[: (1 if intent.kind == "latest" and company else limit)]:
        chunk = store.first_chunk(doc.doc_id)
        if chunk is None:
            continue
        citations.append(Citation.from_chunk(len(citations) + 1, chunk))
    if not citations:
        return None

    scope = "indexed in FilingLens"
    if intent.kind == "latest" and company:
        doc = docs[0]
        text = (f"The most recent {doc.company_name} filing {scope} is \"{doc.title}\", "
                f"filed on {_fmt_date(doc.filed_on)} [1]. Filings added to the exchange after the last "
                f"ingest are not included.")
        return text, citations

    who = docs[0].company_name if company else "all companies"
    lines = [f"The most recent filings {scope} for {who}:"]
    for c in citations:
        doc = next(d for d in docs if d.doc_id == c.doc_id)
        prefix = "" if company else f"{doc.company_name}: "
        lines.append(f"{prefix}\"{doc.title}\", filed {_fmt_date(doc.filed_on)} [{c.number}].")
    if len(docs) > len(citations):
        lines.append(f"{len(docs) - len(citations)} older filings are also indexed.")
    return " ".join(lines), citations
