"""In-process embedding via sentence-transformers.

Replaces the previous Ollama HTTP approach. The model is loaded once as a
module-level singleton and stays in memory for the process lifetime, giving
~10-30ms per query vs ~2200ms with Ollama's GGUF HTTP runner.
"""

import logging
import threading
import time
from typing import List, Tuple

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_model = None
_model_name_loaded: str | None = None


class EmbedError(Exception):
    """Raised when embedding fails."""
    pass


# ── Explicit Ollama query backend (CP-S03b) ──────────────────────────────────
# Selected only when config["embedding"]["backend"] == "ollama". Used by the
# benchmark CKBs, whose vectors were built through Ollama (snowflake-arctic-embed2).
# The HTTP client is created lazily so importing this module stays cheap.

_QUERY_CLIENT = None
_query_client_lock = threading.Lock()

_EVICT_POLL_INTERVAL_S = 0.05   # 50 ms between /api/ps checks
_EVICT_POLL_TIMEOUT_S = 3.0     # give up after 3 s (best-effort)


def _get_query_client():
    """Lazily create the shared httpx client used for Ollama query embedding."""
    global _QUERY_CLIENT
    if _QUERY_CLIENT is None:
        with _query_client_lock:
            if _QUERY_CLIENT is None:
                import httpx
                _QUERY_CLIENT = httpx.Client(
                    # 120 s: a cold load of the 568M embedding model on an 8 GB GPU
                    # (after the generation model was resident) can exceed 30 s.
                    timeout=httpx.Timeout(120.0),
                    limits=httpx.Limits(max_keepalive_connections=2),
                )
    return _QUERY_CLIENT


def _wait_for_embed_eviction(model_id: str, host: str) -> None:
    """Poll Ollama /api/ps until model_id is no longer running (best-effort).

    Called after an Ollama embed_query with keep_alive=0 so VRAM is freed before
    the generation model loads (8 GB GPU: both cannot coexist).
    """
    deadline = time.monotonic() + _EVICT_POLL_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            resp = _get_query_client().get(f"{host}/api/ps", timeout=2.0)
            if resp.status_code == 200:
                running = [m.get("name", "") for m in resp.json().get("models", [])]
                if not any(model_id in name for name in running):
                    # CUDA frees the buffer asynchronously; give it 500 ms.
                    time.sleep(0.5)
                    return
        except Exception:
            pass  # transient error - keep polling
        time.sleep(_EVICT_POLL_INTERVAL_S)
    logger.warning(
        "embed model '%s' did not evict within %.1fs; generation may OOM",
        model_id, _EVICT_POLL_TIMEOUT_S,
    )


def _embed_query_ollama(text: str, embedding_cfg: dict) -> List[float]:
    """Embed one query via Ollama POST {host}/api/embed (no query prefix)."""
    import httpx

    model_id = embedding_cfg.get("model_id", "snowflake-arctic-embed2:568m")
    host = embedding_cfg.get("host", "http://localhost:11434")
    keep_alive = embedding_cfg.get("query_keep_alive", 0)
    payload = {"model": model_id, "input": text, "keep_alive": keep_alive}
    url = f"{host}/api/embed"

    vector = None
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = _get_query_client().post(url, json=payload)
            response.raise_for_status()
            try:
                embeddings = response.json().get("embeddings")
                first = embeddings[0] if embeddings else None
            except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
                raise EmbedError(f"Malformed Ollama /api/embed response: {e}") from e
            if not first:
                raise EmbedError("No embedding returned for query")
            vector = first
            break
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 500 and attempt == 0:
                logger.warning("embed_query got 500 on attempt 1; retrying after 1s")
                time.sleep(1.0)
                last_exc = e
                continue
            raise EmbedError(f"Ollama /api/embed failed for query: {e}") from e
        except httpx.HTTPError as e:
            raise EmbedError(f"Ollama /api/embed failed for query: {e}") from e
    if vector is None:
        raise EmbedError(f"Ollama /api/embed failed after retry: {last_exc}") from last_exc

    # keep_alive=0 schedules eviction asynchronously; wait so the gen model can load.
    if keep_alive in (0, "0", "0s"):
        _wait_for_embed_eviction(model_id, host)

    return vector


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
        config: CKBConfig.runtime dict. ``embedding.backend == "ollama"``
                selects the Ollama /api/embed path (CP-S03b); otherwise the
                in-process sentence-transformers path is used.

    Returns:
        Normalized embedding vector (list of floats).

    Raises:
        EmbedError: on model, encoding or Ollama failure.
    """
    embedding_cfg = config.get("embedding", {})
    if embedding_cfg.get("backend") == "ollama":
        return _embed_query_ollama(text, embedding_cfg)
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
