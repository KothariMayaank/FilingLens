"""Hybrid retrieval: keyword (BM25 / Postgres full text) + vector search, fused with
reciprocal rank fusion, optionally re-ranked by a cross-encoder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .embeddings import Embedder
from .models import Chunk, Hit
from .store import Store
from .text import tokenize

MODES = ("bm25", "vector", "hybrid")


@dataclass
class RetrievalConfig:
    mode: str = "hybrid"
    k: int = 6
    candidates: int = 30
    rrf_k: int = 60
    rerank: bool = False

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """score(d) = sum over rankings of 1 / (k + rank(d)). Rank-based, so it needs no score calibration
    between BM25 (unbounded) and cosine similarity ([-1, 1])."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class CrossEncoderReranker:
    """Scores (question, chunk) pairs jointly. Slower than the first stage, so it only sees the top candidates."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("RERANK=true needs fastembed>=0.4: pip install fastembed") from exc
        self._model = TextCrossEncoder(model_name=model_name)
        self.name = f"cross-encoder:{model_name}"

    def rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if not hits:
            return hits
        scores = list(self._model.rerank(query, [h.chunk.search_text for h in hits]))
        reranked = []
        for position, (hit, score) in enumerate(sorted(zip(hits, scores), key=lambda pair: -pair[1]), start=1):
            reranked.append(Hit(hit.chunk, float(score), {**hit.ranks, "rerank": position}))
        return reranked


class Retriever:
    def __init__(self, store: Store, embedder: Embedder, reranker: Reranker | None = None):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, query: str, config: RetrievalConfig, company: str | None = None) -> list[Hit]:
        keyword: list[tuple[Chunk, float]] = []
        vector: list[tuple[Chunk, float]] = []
        if config.mode in ("bm25", "hybrid"):
            keyword = self.store.keyword_search(query, config.candidates, company)
        if config.mode in ("vector", "hybrid"):
            vector = self.store.vector_search(self.embedder.embed_query(query), config.candidates, company)

        if config.mode == "bm25":
            hits = [Hit(c, s, {"bm25": i}) for i, (c, s) in enumerate(keyword, start=1)]
        elif config.mode == "vector":
            hits = [Hit(c, s, {"vector": i}) for i, (c, s) in enumerate(vector, start=1)]
        else:
            by_id: dict[str, Chunk] = {}
            ranks: dict[str, dict[str, int]] = {}
            for name, results in (("bm25", keyword), ("vector", vector)):
                for rank, (chunk, _) in enumerate(results, start=1):
                    by_id[chunk.chunk_id] = chunk
                    ranks.setdefault(chunk.chunk_id, {})[name] = rank
            fused = reciprocal_rank_fusion(
                [[c.chunk_id for c, _ in keyword], [c.chunk_id for c, _ in vector]], k=config.rrf_k
            )
            ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
            hits = [Hit(by_id[cid], score, ranks[cid]) for cid, score in ordered]

        if config.rerank and self.reranker is not None:
            hits = self.reranker.rerank(query, hits[: config.candidates])
        return hits[: config.k]


_NAME_NOISE = {"ltd", "limited", "the", "india", "inc", "corporation", "corp", "company", "co", "plc", "and", "of"}


def _name_core(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if t not in _NAME_NOISE]


def detect_company(question: str, companies: list[dict[str, Any]]) -> str | None:
    """Return the one company the question is about, or None if it names zero or several.

    Matches the exchange symbol as a whole word, a listed alias ("RIL", "HDFC", any case), the full
    core of the name ("deccan software services"), or a distinctive first word of the name
    ("infosys") that no other company shares.
    Questions that name several companies are comparisons, so they are left unfiltered.
    """
    q_lower = question.lower()
    q_tokens = set(tokenize(question, keep_stopwords=True))
    first_words: dict[str, int] = {}
    cores = {}
    for company in companies:
        core = _name_core(company.get("name", ""))
        cores[company["symbol"]] = core
        if core:
            first_words[core[0]] = first_words.get(core[0], 0) + 1

    matched: set[str] = set()
    for company in companies:
        symbol = company["symbol"]
        core = cores[symbol]
        aliases = company.get("aliases") or []
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(symbol)}(?![A-Za-z0-9])", question):
            matched.add(symbol)
        elif any(re.search(rf"(?<![a-z0-9]){re.escape(a.lower())}(?![a-z0-9])", q_lower) for a in aliases):
            matched.add(symbol)
        elif core and " ".join(core) in q_lower:
            matched.add(symbol)
        elif core and len(core[0]) >= 5 and first_words[core[0]] == 1 and core[0] in q_tokens:
            matched.add(symbol)
    return matched.pop() if len(matched) == 1 else None
