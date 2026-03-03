"""Indexing layer — embedding, Qdrant, BM25, metadata denormalization.

Per CP-05, ADR-0004.
"""

from .embedder import embed_chunks, EmbedError
from .qdrant_store import QdrantStore, QdrantUpsertError
from .bm25_store import BM25Store, BM25BuildError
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
