"""Plain data types shared across ingestion, retrieval, answering and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    company: str  # exchange symbol, e.g. "INFY"
    company_name: str
    title: str
    doc_type: str  # "annual_report", "results", "announcement", ...
    filed_on: str | None  # ISO date
    source_url: str | None
    source_name: str  # original file name; used to match evaluation evidence
    checksum: str  # sha256 of the file bytes; makes ingestion idempotent
    page_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    page: int  # 1-based; chunks never cross a page boundary, so citations are exact
    ordinal: int
    text: str  # what the reader sees
    search_text: str  # what gets indexed: text plus an optional context header
    company: str
    company_name: str
    title: str
    doc_type: str
    filed_on: str | None
    source_url: str | None
    source_name: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # rank in each retriever, for debugging


@dataclass
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    company: str
    company_name: str
    title: str
    doc_type: str
    filed_on: str | None
    page: int
    source_url: str | None
    source_name: str
    snippet: str

    @classmethod
    def from_chunk(cls, number: int, chunk: Chunk, snippet_chars: int = 600) -> "Citation":
        snippet = chunk.text if len(chunk.text) <= snippet_chars else chunk.text[:snippet_chars].rsplit(" ", 1)[0] + " ..."
        return cls(
            number=number,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            company=chunk.company,
            company_name=chunk.company_name,
            title=chunk.title,
            doc_type=chunk.doc_type,
            filed_on=chunk.filed_on,
            page=chunk.page,
            source_url=chunk.source_url,
            source_name=chunk.source_name,
            snippet=snippet,
        )


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    refused: bool
    refusal_reason: str | None
    company_filter: str | None
    model: str
    latency_ms: int
    usage: Usage
    retrieved: list[Hit] = field(default_factory=list)

    def to_dict(self, include_retrieved: bool = False) -> dict[str, Any]:
        data = {
            "question": self.question,
            "answer": self.answer,
            "citations": [asdict(c) for c in self.citations],
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "company_filter": self.company_filter,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "usage": asdict(self.usage),
        }
        if include_retrieved:
            data["retrieved"] = [
                {"chunk_id": h.chunk.chunk_id, "score": h.score, "ranks": h.ranks, "page": h.chunk.page, "title": h.chunk.title}
                for h in self.retrieved
            ]
        return data
