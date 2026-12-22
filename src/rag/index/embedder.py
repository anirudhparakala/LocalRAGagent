"""In-process embedding via sentence-transformers.

Replaces the previous Ollama HTTP approach. The model is loaded once as a
module-level singleton and stays in memory for the process lifetime, giving
~10-30ms per query vs ~2200ms with Ollama's GGUF HTTP runner.
"""

import logging
import threading
from typing import List, Tuple

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_model = None
_model_name_loaded: str | None = None


class EmbedError(Exception):
    """Raised when embedding fails."""
    pass


def _get_model(model_name: str):
    global _model, _model_name_loaded
    if _model is None or _model_name_loaded != model_name:
        with _model_lock:
            if _model is None or _model_name_loaded != model_name:
                from sentence_transformers import SentenceTransformer
                logger.info("Loading embedding model %s ...", model_name)
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                _model = SentenceTransformer(model_name, trust_remote_code=True, device=device)
                _model_name_loaded = model_name
                logger.info("Embedding model loaded on %s.", device)
    return _model


def embed_query(text: str, config: dict) -> List[float]:
    """Embed a single query string in-process.

    Args:
        text:   Query text.
        config: CKBConfig.runtime dict.

    Returns:
        Normalized embedding vector (list of floats).

    Raises:
        EmbedError: on model or encoding failure.
    """
    embedding_cfg = config.get("embedding", {})
    model_name = embedding_cfg.get("model_id", "nomic-ai/nomic-embed-text-v1.5")
    query_prefix = embedding_cfg.get("query_prefix", "")

    try:
        model = _get_model(model_name)
        input_text = query_prefix + text if query_prefix else text
        vector = model.encode(input_text, normalize_embeddings=True)
        return vector.tolist()
    except Exception as e:
        raise EmbedError(f"embed_query failed: {e}") from e


def embed_chunks(
    chunks: List[ChunkRecord],
    config: dict,
) -> List[Tuple[ChunkRecord, List[float]]]:
    """Embed a list of chunks in-process (batched).

    Skips duplicate-flagged, boilerplate-flagged, and empty chunks.

    Args:
        chunks: List of ChunkRecord objects.
        config: CKBConfig.runtime dict.

    Returns:
        List of (ChunkRecord, vector) tuples for embedded chunks only.

    Raises:
        EmbedError: on model or encoding failure.
    """
    if not chunks:
        return []

    embedding_cfg = config.get("embedding", {})
    model_name = embedding_cfg.get("model_id", "nomic-ai/nomic-embed-text-v1.5")
    passage_prefix = embedding_cfg.get("passage_prefix", "")
    batch_size = config.get("concurrency", {}).get("embed_batch_size", 32)
    skip_duplicates = config.get("dedup", {}).get("skip_embed_duplicates", True)
    skip_boilerplate = config.get("boilerplate", {}).get("exclude_from_index", True)

    chunks_to_embed = [
        c for c in chunks
        if not (skip_duplicates and c.duplicate_of_chunk_id is not None)
        and not (skip_boilerplate and c.boilerplate_flag)
        and c.text_norm and c.text_norm.strip()
    ]

    if not chunks_to_embed:
        return []

    raw_texts = [
        c.embed_text if c.embed_text is not None else c.text_norm
        for c in chunks_to_embed
    ]
    texts = [passage_prefix + t if passage_prefix else t for t in raw_texts]

    try:
        model = _get_model(model_name)
        try:
            vectors = model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=batch_size,
                show_progress_bar=False,
            )
            return [(chunk, vec.tolist()) for chunk, vec in zip(chunks_to_embed, vectors)]
        except Exception as batch_err:
            # One bad chunk (e.g. OCR chunk triggering model tensor shape mismatch) failed
            # the whole batch. Retry individually so only the bad chunk is skipped.
            logger.warning("Batch encode failed (%s); retrying chunks individually.", batch_err)
            results = []
            for chunk, text in zip(chunks_to_embed, texts):
                try:
                    vec = model.encode(text, normalize_embeddings=True)
                    results.append((chunk, vec.tolist()))
                except Exception as chunk_err:
                    logger.error("Skipping chunk %s — encode failed: %s", chunk.chunk_id, chunk_err)
            return results
    except Exception as e:
        raise EmbedError(f"embed_chunks failed: {e}") from e
