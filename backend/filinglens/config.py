"""Runtime settings, read from environment variables.

Every setting has a default that works offline (in-memory store, hashing
embedder, extractive answerer), so the project runs with no keys and no
database. Production deployments switch to Postgres + real embeddings + an LLM
purely through environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def load_dotenv(paths: list[Path] | None = None) -> list[Path]:
    """Read KEY=VALUE lines from .env files into the environment without overriding variables
    that are already set. Looks in the repository root and backend/ by default. Returns the
    files it read."""
    if paths is None:
        paths = [BACKEND_DIR.parent / ".env", BACKEND_DIR / ".env"]
    read = []
    for path in paths:
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip().removeprefix("export ").strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key, value)
        read.append(path)
    return read


def _str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else default


def _float_or_none(name: str) -> float | None:
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else None


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: list[str]) -> list[str]:
    value = os.environ.get(name)
    if value in (None, ""):
        return default
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass
class Settings:
    # Storage
    store: str = "memory"  # "memory" (files under index_dir) or "postgres"
    index_dir: str = "./index"
    database_url: str = ""

    # Embeddings
    embedder: str = "hashing"  # "hashing" (offline baseline) or "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Answer generation
    llm_provider: str = "extractive"  # "extractive", "anthropic" or "openai" (any OpenAI-compatible API)
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_max_tokens: int = 600
    llm_timeout_s: int = 60
    strict_citations: bool = True

    # Chunking
    chunk_size: int = 250
    chunk_overlap: int = 40
    contextual_headers: bool = True

    # Retrieval
    retrieval_mode: str = "hybrid"  # "bm25", "vector" or "hybrid"
    top_k: int = 6
    candidates: int = 30
    rerank: bool = False
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    auto_company_filter: bool = True

    # Company list (symbols, names, BSE codes, aliases used to spot companies in questions)
    companies_file: str = str(BACKEND_DIR / "config" / "companies.json")

    # API
    rate_limit_per_minute: int = 20
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:3000"])

    # Cost tracking, in USD per million tokens. Left unset, cost is reported as unknown
    # rather than guessed: set these from your provider's current price page.
    price_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None

    @classmethod
    def from_env(cls, dotenv: bool = True) -> "Settings":
        if dotenv:
            load_dotenv()
        provider = _str("LLM_PROVIDER", "extractive")
        key_fallback = {
            "anthropic": os.environ.get("ANTHROPIC_API_KEY", ""),
            "openai": os.environ.get("OPENAI_API_KEY", ""),
        }.get(provider, "")
        return cls(
            store=_str("STORE", "memory"),
            index_dir=_str("INDEX_DIR", "./index"),
            database_url=_str("DATABASE_URL", ""),
            embedder=_str("EMBEDDER", "hashing"),
            embedding_model=_str("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
            llm_provider=provider,
            llm_model=_str("LLM_MODEL", ""),
            llm_base_url=_str("LLM_BASE_URL", ""),
            llm_api_key=_str("LLM_API_KEY", key_fallback),
            llm_max_tokens=_int("LLM_MAX_TOKENS", 600),
            llm_timeout_s=_int("LLM_TIMEOUT_S", 60),
            strict_citations=_bool("STRICT_CITATIONS", True),
            chunk_size=_int("CHUNK_SIZE", 250),
            chunk_overlap=_int("CHUNK_OVERLAP", 40),
            contextual_headers=_bool("CONTEXTUAL_HEADERS", True),
            retrieval_mode=_str("RETRIEVAL_MODE", "hybrid"),
            top_k=_int("TOP_K", 6),
            candidates=_int("CANDIDATES", 30),
            rerank=_bool("RERANK", False),
            reranker_model=_str("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
            auto_company_filter=_bool("AUTO_COMPANY_FILTER", True),
            companies_file=_str("COMPANIES_FILE", str(BACKEND_DIR / "config" / "companies.json")),
            rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 20),
            cors_origins=_list("CORS_ORIGINS", ["http://localhost:3000"]),
            price_input_per_mtok=_float_or_none("PRICE_INPUT_PER_MTOK"),
            price_output_per_mtok=_float_or_none("PRICE_OUTPUT_PER_MTOK"),
        )
