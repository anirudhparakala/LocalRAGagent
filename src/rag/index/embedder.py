"""Ollama embedding via /api/embed (batch endpoint).

Per CP-05, ADR-0004 D7.
Uses /api/embed (Ollama ≥ 0.1.22) which accepts a list of texts in one call,
reducing N sequential HTTP round-trips to ceil(N / batch_size) batched calls.
"""

import httpx
import logging
from typing import List, Tuple

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)


class EmbedError(Exception):
    """Raised when Ollama embedding fails."""
    pass


def embed_chunks(
    chunks: List[ChunkRecord],
    config: dict,
) -> List[Tuple[ChunkRecord, List[float]]]:
    """Embed chunks via Ollama /api/embed (batched).

    Sends ceil(N / embed_batch_size) POST requests instead of N.
    Each request carries a list of texts; Ollama returns a list of vectors
    in the same order.

    Skips chunks that are:
    - duplicate-flagged (duplicate_of_chunk_id is set)
    - boilerplate-flagged (boilerplate_flag is True)
    - empty text_norm

    Per ADR-0004 D7: returns only chunks that were actually embedded.
    Skipped chunks are excluded from the result.

    Args:
        chunks: List of ChunkRecord objects
        config: CKBConfig.runtime dict

    Returns:
        List of (ChunkRecord, vector) tuples for embedded chunks only

    Raises:
        EmbedError: On Ollama API failure or response shape mismatch
    """
    if not chunks:
        return []

    # Get config values
    embedding_cfg = config.get("embedding", {})
    model_id = embedding_cfg.get("model_id", "snowflake-arctic-embed2:568m")
    ollama_host = embedding_cfg.get("host", "http://localhost:11434")
    batch_size = config.get("concurrency", {}).get("embed_batch_size", 32)
    ingest_keep_alive = embedding_cfg.get("ingest_keep_alive", "-1")
    skip_duplicates = config.get("dedup", {}).get("skip_embed_duplicates", True)
    skip_boilerplate = config.get("boilerplate", {}).get("exclude_from_index", True)

    # Filter chunks to embed
    chunks_to_embed = []
    for chunk in chunks:
        if skip_duplicates and chunk.duplicate_of_chunk_id is not None:
            continue
        if skip_boilerplate and chunk.boilerplate_flag:
            continue
        if not chunk.text_norm or chunk.text_norm.strip() == "":
            continue
        chunks_to_embed.append(chunk)

    if not chunks_to_embed:
        return []

    result = []
    url = f"{ollama_host}/api/embed"

    try:
        with httpx.Client(timeout=300.0) as client:
            for batch_start in range(0, len(chunks_to_embed), batch_size):
                batch = chunks_to_embed[batch_start:batch_start + batch_size]

                # Use embed_text (context-prefixed) if available, else fall back to text_norm
                texts = [
                    chunk.embed_text if chunk.embed_text is not None else chunk.text_norm
                    for chunk in batch
                ]

                logger.debug(
                    "Embedding batch %d-%d of %d chunks",
                    batch_start, batch_start + len(batch) - 1, len(chunks_to_embed)
                )

                response = client.post(
                    url,
                    json={
                        "model": model_id,
                        "input": texts,
                        "keep_alive": ingest_keep_alive,
                    },
                )
                response.raise_for_status()
                data = response.json()

                embeddings = data.get("embeddings")
                if not embeddings:
                    raise EmbedError(
                        f"No embeddings returned for batch {batch_start}-"
                        f"{batch_start + len(batch) - 1}"
                    )
                if len(embeddings) != len(batch):
                    raise EmbedError(
                        f"Batch size mismatch: sent {len(batch)} texts, "
                        f"got {len(embeddings)} embeddings"
                    )

                for chunk, embedding in zip(batch, embeddings):
                    result.append((chunk, embedding))

    except httpx.HTTPError as e:
        raise EmbedError(f"Ollama /api/embed failed: {e}") from e
    except EmbedError:
        raise
    except Exception as e:
        raise EmbedError(f"Embedding error: {e}") from e

    return result


def embed_query(text: str, config: dict) -> List[float]:
    """Embed a single query string via Ollama /api/embed.

    Uses the same model and endpoint as embed_chunks but operates on
    a single text. Returns embeddings[0] from the response list.

    Per CP-07 P1.
    Per spec_patch_latency L-3: uses keep_alive for VRAM sequencing.

    Args:
        text: Query text to embed
        config: CKBConfig.runtime dict (reads embedding.model_id,
                embedding.query_keep_alive, embedding.host)

    Returns:
        Embedding vector (list of floats, length = config embedding.dim)

    Raises:
        EmbedError: On Ollama API failure
    """
    embedding_config = config.get("embedding", {})
    model_id = embedding_config.get("model_id", "snowflake-arctic-embed2:568m")
    ollama_host = embedding_config.get("host", "http://localhost:11434")
    keep_alive = embedding_config.get("query_keep_alive", "0")  # Unload after query embedding

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                f"{ollama_host}/api/embed",
                json={
                    "model": model_id,
                    "input": text,
                    "keep_alive": keep_alive,
                },
            )
            response.raise_for_status()
            data = response.json()
            embeddings = data.get("embeddings")
            if not embeddings or not embeddings[0]:
                raise EmbedError("No embedding returned for query")
            return embeddings[0]
    except httpx.HTTPError as e:
        raise EmbedError(f"Ollama /api/embed failed for query: {e}") from e
