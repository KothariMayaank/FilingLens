from .base import EmbedderMismatchError, Store
from .memory import MemoryStore


def make_store(kind: str, *, index_dir: str = "./index", database_url: str = "", dim: int = 384) -> Store:
    if kind == "memory":
        return MemoryStore(index_dir)
    if kind == "postgres":
        if not database_url:
            raise ValueError("STORE=postgres needs DATABASE_URL")
        from .postgres import PostgresStore

        return PostgresStore(database_url, dim)
    raise ValueError(f"Unknown STORE {kind!r}; expected 'memory' or 'postgres'")


__all__ = ["EmbedderMismatchError", "MemoryStore", "Store", "make_store"]
