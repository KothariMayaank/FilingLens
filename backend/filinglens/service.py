"""Application service: wires store, retriever and generator together, and adds the
production concerns around a question: company auto-filtering, latency and cost
accounting, query logging and rate limiting. The HTTP API is a thin layer over this."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import json
from pathlib import Path

from .answer import Generator, finalize, make_generator
from .catalog import answer_from_catalog, detect_intent
from .config import Settings
from .embeddings import Embedder, make_embedder
from .llm import make_llm
from .models import Answer, Usage
from .retrieval import CrossEncoderReranker, RetrievalConfig, Retriever, detect_company
from .store import Store, make_store


def estimate_cost(input_tokens: int, output_tokens: int, price_in: float | None, price_out: float | None) -> float | None:
    if price_in is None or price_out is None:
        return None
    return round(input_tokens / 1_000_000 * price_in + output_tokens / 1_000_000 * price_out, 6)


def load_aliases(path: str) -> dict[str, list[str]]:
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {row["symbol"]: list(row.get("aliases", [])) for row in rows if "symbol" in row}


class RateLimiter:
    """Token bucket per client key: `per_minute` requests, refilled continuously."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.capacity = float(per_minute)
        self.refill_per_s = per_minute / 60.0
        self.clock = clock
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.capacity <= 0:
            return True
        now = self.clock()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            allowed = tokens >= 1.0
            self._buckets[key] = (tokens - 1.0 if allowed else tokens, now)
            if len(self._buckets) > 10_000:  # forget idle clients
                cutoff = now - 3600
                self._buckets = {k: v for k, v in self._buckets.items() if v[1] >= cutoff}
            return allowed


@dataclass
class FilingsService:
    store: Store
    embedder: Embedder
    retriever: Retriever
    generator: Generator
    settings: Settings
    aliases: dict[str, list[str]] | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "FilingsService":
        embedder = make_embedder(settings.embedder, settings.embedding_model)
        store = make_store(settings.store, index_dir=settings.index_dir, database_url=settings.database_url, dim=embedder.dim)
        store.check_embedder(embedder.name)
        reranker = CrossEncoderReranker(settings.reranker_model) if settings.rerank else None
        llm = None
        if settings.llm_provider != "extractive":
            llm = make_llm(
                settings.llm_provider,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                timeout=settings.llm_timeout_s,
            )
        generator = make_generator(settings.llm_provider, llm, settings.llm_max_tokens)
        return cls(store, embedder, Retriever(store, embedder, reranker), generator, settings,
                   load_aliases(settings.companies_file))

    def companies(self) -> list[dict]:
        """Indexed companies, with aliases from the company list attached."""
        aliases = self.aliases or {}
        return [{**c, "aliases": aliases.get(c["symbol"], [])} for c in self.store.list_companies()]

    @property
    def retrieval_config(self) -> RetrievalConfig:
        s = self.settings
        return RetrievalConfig(mode=s.retrieval_mode, k=s.top_k, candidates=s.candidates, rerank=s.rerank)

    def ask(self, question: str, company: str | None = None, client: str | None = None) -> Answer:
        started = time.perf_counter()
        question = question.strip()
        if company is None and self.settings.auto_company_filter:
            company = detect_company(question, self.companies())

        hits: list = []
        usage = Usage()
        model = self.generator.name
        # Questions about the filings themselves ("latest filing") are answered from document metadata.
        intent = detect_intent(question)
        catalog = answer_from_catalog(self.store, intent, company) if intent else None
        if catalog is None:
            hits = self.retriever.retrieve(question, self.retrieval_config, company)

        if catalog is not None:
            model = "filing-index"
            text, citations = catalog
            refused, reason = False, None
        elif not hits:
            text, citations, refused, reason = "", [], True, "no_relevant_documents"
        else:
            generation = self.generator.generate(question, hits)
            model = generation.model
            usage = Usage(
                generation.input_tokens,
                generation.output_tokens,
                estimate_cost(generation.input_tokens, generation.output_tokens,
                              self.settings.price_input_per_mtok, self.settings.price_output_per_mtok),
            )
            final = finalize(generation.text, hits, strict=self.settings.strict_citations)
            text, citations, refused, reason = final.text, final.citations, final.refused, final.refusal_reason

        answer = Answer(
            question=question,
            answer=text,
            citations=citations,
            refused=refused,
            refusal_reason=reason,
            company_filter=company,
            model=model,
            latency_ms=int((time.perf_counter() - started) * 1000),
            usage=usage,
            retrieved=hits,
        )
        try:
            self.store.log_query(
                {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "question": question,
                    "company_filter": company,
                    "refused": refused,
                    "refusal_reason": reason,
                    "n_citations": len(citations),
                    "latency_ms": answer.latency_ms,
                    "model": model,
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "cost_usd": usage.cost_usd,
                    "client": client,
                }
            )
        except Exception:  # logging must never break answering
            pass
        return answer
