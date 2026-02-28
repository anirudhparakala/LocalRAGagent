"""Ingest report generation.

Per CP-13 / PHASE1_CKB_BUILD_SPEC.md §19.
"""

import sqlite3
from dataclasses import dataclass
from typing import List


@dataclass
class IngestReport:
    """Ingest report aggregating per-source outcomes.

    Attributes:
        ingest_run_id: Ingest run identifier
        summary: Dict with aggregate counts
                 (sources_submitted, sources_done, ok_count,
                  degraded_count, failed_count, duplicate_count)
        sources: List of per-source dicts with §19.2 fields
    """
    ingest_run_id: str
    summary: dict
    sources: List[dict]


def generate_ingest_report(
    conn: sqlite3.Connection,
    ingest_run_id: str,
) -> IngestReport:
    """Generate ingest report for a completed ingest run.

    Queries source, doc, chunk, and metrics_source tables.
    All queries are scoped to ingest_run_id.

    Per-source dict keys (§19.2):
        url_original, url_final, status, fetch_method, parser_used,
        doc_type, quality_tier, quality_score, chunk_count, ocr_used,
        duplicates_skipped_count, boilerplate_excluded_count, error_reason

    Args:
        conn: SQLite connection
        ingest_run_id: Ingest run identifier

    Returns:
        IngestReport with summary and per-source rows (JSON-serializable)
    """
    # --- Summary counts ---
    sources_submitted = conn.execute(
        "SELECT COUNT(*) FROM source WHERE ingest_run_id = ?",
        (ingest_run_id,),
    ).fetchone()[0]

    sources_done = conn.execute(
        "SELECT COUNT(*) FROM source WHERE ingest_run_id = ? AND status = 'done'",
        (ingest_run_id,),
    ).fetchone()[0]

    ok_count = conn.execute(
        "SELECT COUNT(*) FROM source s "
        "LEFT JOIN doc d ON s.source_id = d.source_id "
        "WHERE s.ingest_run_id = ? AND d.quality_tier = 'OK'",
        (ingest_run_id,),
    ).fetchone()[0]

    degraded_count = conn.execute(
        "SELECT COUNT(*) FROM source s "
        "LEFT JOIN doc d ON s.source_id = d.source_id "
        "WHERE s.ingest_run_id = ? AND d.quality_tier = 'DEGRADED'",
        (ingest_run_id,),
    ).fetchone()[0]

    failed_count = conn.execute(
        "SELECT COUNT(*) FROM source WHERE ingest_run_id = ? AND status = 'failed'",
        (ingest_run_id,),
    ).fetchone()[0]

    summary = {
        "sources_submitted": sources_submitted,
        "sources_done": sources_done,
        "ok_count": ok_count,
        "degraded_count": degraded_count,
        "failed_count": failed_count,
        "duplicate_count": 0,  # source-level dedup deferred to CP-20
    }

    # --- Per-source rows ---
    rows = conn.execute(
        """
        SELECT
            s.url_original,
            s.url_final,
            s.status,
            s.fetch_method,
            s.error_reason,
            d.parser_used,
            d.doc_type,
            d.quality_tier,
            d.quality_score,
            d.ocr_used,
            m.chunk_count,
            COALESCE(
                (SELECT COUNT(*) FROM chunk c
                 WHERE c.doc_id = d.doc_id AND c.duplicate_of_chunk_id IS NOT NULL),
                0
            ) AS duplicates_skipped_count,
            COALESCE(
                (SELECT COUNT(*) FROM chunk c
                 WHERE c.doc_id = d.doc_id AND c.boilerplate_flag = 1),
                0
            ) AS boilerplate_excluded_count
        FROM source s
        LEFT JOIN doc d ON s.source_id = d.source_id
        LEFT JOIN metrics_source m ON s.source_id = m.source_id
        WHERE s.ingest_run_id = ?
        ORDER BY s.url_original
        """,
        (ingest_run_id,),
    ).fetchall()

    sources = []
    for row in rows:
        (
            url_original, url_final, status, fetch_method, error_reason,
            parser_used, doc_type, quality_tier, quality_score, ocr_used,
            chunk_count, duplicates_skipped_count, boilerplate_excluded_count,
        ) = row
        sources.append({
            "url_original": url_original,
            "url_final": url_final,
            "status": status,
            "fetch_method": fetch_method,
            "parser_used": parser_used,
            "doc_type": doc_type,
            "quality_tier": quality_tier,
            "quality_score": quality_score,
            "chunk_count": chunk_count,
            "ocr_used": bool(ocr_used) if ocr_used is not None else False,
            "duplicates_skipped_count": duplicates_skipped_count,
            "boilerplate_excluded_count": boilerplate_excluded_count,
            "error_reason": error_reason,
        })

    return IngestReport(
        ingest_run_id=ingest_run_id,
        summary=summary,
        sources=sources,
    )
