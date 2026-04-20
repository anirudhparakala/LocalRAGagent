"""Indexing layer — embedding, Qdrant, BM25, metadata denormalization.

Per CP-05, ADR-0004.
"""

from .embedder import embed_chunks, EmbedError
from .qdrant_store import QdrantStore, QdrantUpsertError
from .metadata_denorm import denormalize_metadata

__all__ = [
    "embed_chunks",
    "EmbedError",
    "QdrantStore",
    "QdrantUpsertError",
    "BM25Store",
    "BM25BuildError",
    "denormalize_metadata",
]


def __getattr__(name: str):
    """
    Lazy imports for optional/heavy dependencies.

    This keeps `import rag.index` cheap and prevents import-time failures when
    optional extras (e.g. BM25 deps) aren't installed, while preserving the
    public API for callers that do use them.
    """

    if name in {"BM25Store", "BM25BuildError"}:
        from .bm25_store import BM25BuildError, BM25Store  # local import by design

        return BM25Store if name == "BM25Store" else BM25BuildError

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
