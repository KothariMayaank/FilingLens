"""HTTP API (FastAPI). Run with: uvicorn filinglens.api:app --reload"""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .service import FilingsService, RateLimiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("filinglens.api")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


@lru_cache(maxsize=1)
def get_service() -> FilingsService:
    return FilingsService.from_settings(get_settings())


@lru_cache(maxsize=1)
def get_limiter() -> RateLimiter:
    return RateLimiter(get_settings().rate_limit_per_minute)


def client_key(request: Request) -> str:
    # Behind a proxy (Render, Fly, Vercel rewrites) the real client is the first X-Forwarded-For hop.
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def rate_limited(request: Request) -> str:
    key = client_key(request)
    if not get_limiter().allow(key):
        raise HTTPException(status_code=429, detail="Too many questions. Try again in a minute.")
    return key


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    company: str | None = Field(default=None, max_length=20)
    debug: bool = False


app = FastAPI(title="FilingLens", version=__version__, description="Cited answers from Indian company filings")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    service = get_service()
    return {"status": "ok", "version": __version__, "generator": service.generator.name, "embedder": service.embedder.name}


@app.get("/api/stats")
def stats() -> dict:
    return get_service().store.stats()


@app.get("/api/companies")
def companies() -> list[dict]:
    return get_service().store.list_companies()


@app.get("/api/documents")
def documents(company: str | None = Query(default=None, max_length=20)) -> list[dict]:
    return [d.to_dict() for d in get_service().store.list_documents(company)]


@app.get("/api/search")
def search(
    q: str = Query(min_length=2, max_length=500),
    company: str | None = Query(default=None, max_length=20),
    _: str = Depends(rate_limited),
) -> list[dict]:
    """Retrieval only, no generation: useful for debugging why an answer was or was not found."""
    service = get_service()
    hits = service.retriever.retrieve(q, service.retrieval_config, company)
    return [
        {"score": h.score, "ranks": h.ranks, "chunk_id": h.chunk.chunk_id, "company": h.chunk.company,
         "title": h.chunk.title, "page": h.chunk.page, "text": h.chunk.text}
        for h in hits
    ]


@app.post("/api/ask")
def ask(body: AskRequest, client: str = Depends(rate_limited)) -> dict:
    service = get_service()
    try:
        answer = service.ask(body.question, body.company or None, client=client)
    except Exception as exc:
        log.exception("ask failed")
        raise HTTPException(status_code=502, detail=f"Answering failed: {type(exc).__name__}") from exc
    log.info(
        "ask company=%s refused=%s citations=%d latency_ms=%d tokens=%d/%d",
        answer.company_filter, answer.refused, len(answer.citations), answer.latency_ms,
        answer.usage.input_tokens, answer.usage.output_tokens,
    )
    return answer.to_dict(include_retrieved=body.debug)
