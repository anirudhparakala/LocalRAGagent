"""Per-domain boilerplate suppression for Phase 1 ingest.

Per CP-11 spec §14.
Runs after bulk_insert_chunks (post-insert, cross-doc).
Compares the current document's chunks against paragraphs already seen
across prior documents in the same domain.

Scope: progressive (not retroactive). First N docs before the threshold
is crossed may include some boilerplate — degrades gracefully.
Retroactive flagging + Qdrant deletes deferred to CP-20.
"""

import sqlite3
import time
import logging
from dataclasses import dataclass
from typing import List

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)


@dataclass
class BoilerplateResult:
    boilerplate_count: int  # new chunks flagged as boilerplate
    checked_count: int      # total new chunks checked
    domains_queried: int    # distinct domains queried (always 1 per call)
    timing_ms: int          # wall-clock time for boilerplate stage


def suppress_boilerplate(
    conn: sqlite3.Connection,
    new_chunks: List[ChunkRecord],
    domain: str,
    config: dict,
) -> BoilerplateResult:
    """Detect and flag boilerplate chunks in the current document.

    Per CP-11 spec §14:
    - Queries prior docs in the same domain (excluding current doc_id).
    - Builds paragraph_freq: normalized_text → count of distinct prior doc_ids.
    - Flags chunks where:
        freq >= min_docs_floor  (absolute floor; either condition is sufficient)
      OR
        total_prior_docs > 0 AND freq / total_prior_docs >= min_freq_ratio
    - Updates SQLite boilerplate_flag = 1 via update_chunks_boilerplate().
    - Also sets chunk.boilerplate_flag = True on in-memory ChunkRecord objects
      (required so embed_chunks() skip logic sees the flag without re-reading DB).
    - boilerplate.adaptive config key is read but ignored in CP-11; adaptive
      threshold scaling is deferred to CP-20.

    Args:
        conn: SQLite connection.
        new_chunks: The current document's chunks (already inserted to SQLite).
                    All share the same doc_id. Empty list is a no-op.
        domain: Domain of the current source (e.g. "en.wikipedia.org").
        config: CKBConfig.runtime dict.

    Returns:
        BoilerplateResult with statistics.
    """
    start = time.time()

    if not new_chunks:
        return BoilerplateResult(
            boilerplate_count=0,
            checked_count=0,
            domains_queried=0,
            timing_ms=0,
        )

    boilerplate_cfg = config.get("boilerplate", {})
    min_docs_floor: int = boilerplate_cfg.get("min_docs_floor", 5)
    min_freq_ratio: float = boilerplate_cfg.get("min_freq_ratio", 0.30)

    current_doc_id = new_chunks[0].doc_id
    cursor = conn.cursor()

    # --- Count total distinct prior docs in this domain (excluding current doc) ---
    cursor.execute(
        """
        SELECT COUNT(DISTINCT d.doc_id)
        FROM doc d
        JOIN source s ON d.source_id = s.source_id
        WHERE s.domain = ?
          AND d.doc_id != ?
          AND d.active = 1
        """,
        (domain, current_doc_id),
    )
    row = cursor.fetchone()
    total_prior_docs: int = row[0] if row else 0

    if total_prior_docs == 0:
        # No prior docs in this domain — nothing can be boilerplate yet.
        return BoilerplateResult(
            boilerplate_count=0,
            checked_count=len(new_chunks),
            domains_queried=1,
            timing_ms=int((time.time() - start) * 1000),
        )

    # --- Query per-text_norm frequency across prior docs in this domain ---
    # Count distinct doc_ids that contain each text_norm value.
    cursor.execute(
        """
        SELECT c.text_norm, COUNT(DISTINCT d.doc_id) AS freq
        FROM chunk c
        JOIN doc d ON c.doc_id = d.doc_id
        JOIN source s ON d.source_id = s.source_id
        WHERE s.domain = ?
          AND d.doc_id != ?
          AND d.active = 1
          AND c.active = 1
          AND c.text_norm IS NOT NULL
        GROUP BY c.text_norm
        """,
        (domain, current_doc_id),
    )
    rows = cursor.fetchall()

    # Build paragraph_freq: normalized_text -> distinct prior doc count.
    # Normalization: lowercase + whitespace collapse (same as BM25 tokenization).
    paragraph_freq: dict = {}
    for text_norm_val, freq in rows:
        if text_norm_val:
            normalized = " ".join(text_norm_val.lower().split())
            paragraph_freq[normalized] = freq

    # --- Check each new chunk against the frequency map ---
    boilerplate_chunk_ids: List[str] = []
    boilerplate_records: List[ChunkRecord] = []

    for chunk in new_chunks:
        if not chunk.text_norm:
            continue

        normalized = " ".join(chunk.text_norm.lower().split())
        freq = paragraph_freq.get(normalized, 0)

        is_boilerplate = False

        # Condition 1: absolute floor
        if freq >= min_docs_floor:
            is_boilerplate = True

        # Condition 2: frequency ratio (only when prior docs exist)
        if not is_boilerplate and total_prior_docs > 0:
            if freq / total_prior_docs >= min_freq_ratio:
                is_boilerplate = True

        if is_boilerplate:
            boilerplate_chunk_ids.append(chunk.chunk_id)
            boilerplate_records.append(chunk)

    # --- Persist to SQLite and update in-memory objects ---
    if boilerplate_chunk_ids:
        from ..db.ops_chunk import update_chunks_boilerplate
        update_chunks_boilerplate(conn, boilerplate_chunk_ids)

        for chunk in boilerplate_records:
            chunk.boilerplate_flag = True

    boilerplate_count = len(boilerplate_chunk_ids)
    timing_ms = int((time.time() - start) * 1000)

    logger.debug(
        "Boilerplate: %d/%d chunks flagged for domain=%s (prior_docs=%d) in %d ms",
        boilerplate_count, len(new_chunks), domain, total_prior_docs, timing_ms,
    )

    return BoilerplateResult(
        boilerplate_count=boilerplate_count,
        checked_count=len(new_chunks),
        domains_queried=1,
        timing_ms=timing_ms,
    )
