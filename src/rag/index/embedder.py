"""Ollama embedding via /api/embed.

Per CP-05, ADR-0004 D7.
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
    """Embed chunks via Ollama /api/embed.

    Batched by embed_batch_size from config. Skips chunks that are:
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
        EmbedError: On Ollama API failure
    """
    if not chunks:
        return []

    # Get config values
    model_id = config.get("embedding", {}).get("model_id", "snowflake-arctic-embed2:568m")
    batch_size = config.get("concurrency", {}).get("embed_batch_size", 32)
    skip_duplicates = config.get("dedup", {}).get("skip_embed_duplicates", True)
    skip_boilerplate = config.get("boilerplate", {}).get("exclude_from_index", True)

    # Filter chunks to embed
    chunks_to_embed = []
    for chunk in chunks:
        # Skip duplicates if configured
        if skip_duplicates and chunk.duplicate_of_chunk_id is not None:
            continue

        # Skip boilerplate if configured
        if skip_boilerplate and chunk.boilerplate_flag:
            continue

        # Skip empty text_norm
        if not chunk.text_norm or chunk.text_norm.strip() == "":
            continue

        chunks_to_embed.append(chunk)

    if not chunks_to_embed:
        return []

    # Embed chunks individually via Ollama /api/embeddings (v0.16.1 format)
    # Note: /api/embeddings doesn't support batching; must call once per chunk
    # snowflake-arctic-embed2:568m has 8K token context window (~32K chars)
    # Note: This model is slower (~20s per chunk), so use longer timeout
    result = []
    try:
        with httpx.Client(timeout=300.0) as client:
            for chunk in chunks_to_embed:
                # Debug: log chunk details before embedding
                text = chunk.text_norm
                logger.debug(
                    "Embedding chunk %s: text_norm_type=%s, len=%d, first_100=%s",
                    chunk.chunk_id,
                    type(text).__name__,
                    len(text) if text else 0,
                    repr(text[:100]) if text else "None"
                )

                response = client.post(
                    "http://localhost:11434/api/embeddings",
                    json={
                        "model": model_id,
                        "prompt": text,
                    }
                )
                response.raise_for_status()
                data = response.json()

                # Extract single embedding (response field is "embedding" singular)
                embedding = data.get("embedding")
                if not embedding:
                    raise EmbedError(f"No embedding returned for chunk {chunk.chunk_id}")

                result.append((chunk, embedding))

    except httpx.HTTPError as e:
        # Log failing chunk details and response body
        if 'chunk' in locals():
            logger.error(
                "Failed chunk: chunk_id=%s, text_norm_type=%s, len=%d, text=%s",
                chunk.chunk_id,
                type(chunk.text_norm).__name__,
                len(chunk.text_norm) if chunk.text_norm else 0,
                repr(chunk.text_norm[:500]) if chunk.text_norm else "None"
            )
        if 'response' in locals():
            try:
                error_body = response.text
                logger.error("Ollama error response: %s", error_body)
            except:
                pass
        raise EmbedError(f"Ollama /api/embeddings failed: {e}") from e
    except Exception as e:
        raise EmbedError(f"Embedding error: {e}") from e

    return result


def embed_query(text: str, config: dict) -> List[float]:
    """Embed a single query string via Ollama /api/embeddings.

    Uses the same model and endpoint as embed_chunks but operates on
    raw text (not a ChunkRecord). Single call, no batching.

    Per CP-07 P1.
    Per spec_patch_latency L-3: uses keep_alive for VRAM sequencing.

    Args:
        text: Query text to embed
        config: CKBConfig.runtime dict (reads embedding.model_id, embedding.query_keep_alive)

    Returns:
        Embedding vector (list of floats, length = config embedding.dim)

    Raises:
        EmbedError: On Ollama API failure
    """
    embedding_config = config.get("embedding", {})
    model_id = embedding_config.get("model_id", "snowflake-arctic-embed2:568m")
    keep_alive = embedding_config.get("query_keep_alive", "0")  # Unload after query embedding

    try:
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                "http://localhost:11434/api/embeddings",
                json={
                    "model": model_id,
                    "prompt": text,
                    "keep_alive": keep_alive,
                },
            )
            response.raise_for_status()
            data = response.json()
            embedding = data.get("embedding")
            if not embedding:
                raise EmbedError(f"No embedding returned for query")
            return embedding
    except httpx.HTTPError as e:
        raise EmbedError(f"Ollama /api/embeddings failed for query: {e}") from e
