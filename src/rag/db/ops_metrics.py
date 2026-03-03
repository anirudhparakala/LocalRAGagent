"""Metrics table operations for ingest performance tracking.

Per CP-06 specification.
"""

import sqlite3
from typing import Dict, Optional


def insert_metrics_source(
    conn: sqlite3.Connection,
    source_id: str,
    ingest_run_id: str,
    timings: Dict[str, int],
    chunk_count: int,
    extracted_chars: int,
    quality_tier: Optional[str],
    quality_score: Optional[float],
    failure_reason: Optional[str]
) -> None:
    """Insert metrics_source row with per-stage timings.

    Args:
        conn: SQLite connection
        source_id: Source identifier (foreign key)
        ingest_run_id: Ingest run identifier (foreign key)
        timings: Dict of stage_name -> time_ms (fetch_time_ms, parse_time_ms, etc.)
        chunk_count: Number of chunks produced (0 if failed)
        extracted_chars: Character count from text_raw
        quality_tier: Quality tier (OK, DEGRADED, FAILED, None if failed before quality)
        quality_score: Quality score [0, 1] or None
        failure_reason: Error reason if failed (from failure taxonomy)
    """
    cursor = conn.cursor()

    # Extract individual timing fields from timings dict
    fetch_time_ms = timings.get("fetch_time_ms", 0)
    parse_time_ms = timings.get("parse_time_ms", 0)
    normalize_time_ms = timings.get("normalize_time_ms", 0)
    quality_time_ms = timings.get("quality_time_ms", 0)
    chunk_time_ms = timings.get("chunk_time_ms", 0)
    validate_time_ms = timings.get("validate_time_ms", 0)
    dedup_time_ms = timings.get("dedup_time_ms", 0)
    boilerplate_time_ms = timings.get("boilerplate_time_ms", 0)
    embed_time_ms = timings.get("embed_time_ms", 0)
    qdrant_time_ms = timings.get("qdrant_time_ms", 0)
    ocr_time_ms = timings.get("ocr_time_ms", None)  # None for non-OCR paths
    total_time_ms = timings.get("total_time_ms", 0)
    # bm25 is CKB-level (orchestrator); graph_time_ms now populated by pipeline Stage 12.5
    bm25_time_ms = 0
    graph_time_ms = timings.get("graph_time_ms", 0)

    cursor.execute("""
        INSERT INTO metrics_source (
            source_id, ingest_run_id,
            fetch_time_ms, parse_time_ms, normalize_time_ms,
            quality_time_ms, chunk_time_ms, validate_time_ms,
            ocr_time_ms, dedup_time_ms, boilerplate_time_ms,
            embed_time_ms, qdrant_time_ms,
            bm25_time_ms, graph_time_ms,
            total_time_ms,
            chunk_count, extracted_chars,
            quality_tier, quality_score,
            failure_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        source_id, ingest_run_id,
        fetch_time_ms, parse_time_ms, normalize_time_ms,
        quality_time_ms, chunk_time_ms, validate_time_ms,
        ocr_time_ms, dedup_time_ms, boilerplate_time_ms,
        embed_time_ms, qdrant_time_ms,
        bm25_time_ms, graph_time_ms,
        total_time_ms,
        chunk_count, extracted_chars,
        quality_tier, quality_score,
        failure_reason
    ))

    conn.commit()
