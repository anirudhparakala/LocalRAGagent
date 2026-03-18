"""Source table database operations."""

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from ..models.ids import generate_source_id


def insert_source(
    conn: sqlite3.Connection,
    ckb_id: str,
    ingest_run_id: str,
    url_original: str,
    canonical_url: str,
    domain: str,
    status: str = "pending"
) -> str:
    """Insert a new source row.

    Args:
        conn: SQLite connection
        ckb_id: CKB identifier
        ingest_run_id: Ingest run identifier
        url_original: Original URL as provided
        canonical_url: Canonicalized URL
        domain: Extracted domain
        status: Initial status (default: "pending")

    Returns:
        source_id
    """
    source_id = generate_source_id(canonical_url)

    conn.execute("""
        INSERT INTO source (
            source_id, ckb_id, ingest_run_id,
            url_original, canonical_url, domain,
            status
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        source_id, ckb_id, ingest_run_id,
        url_original, canonical_url, domain,
        status
    ))

    conn.commit()
    return source_id


def update_source_status(
    conn: sqlite3.Connection,
    source_id: str,
    status: str,
    error_reason: Optional[str] = None
) -> None:
    """Update source status.

    Args:
        conn: SQLite connection
        source_id: Source identifier
        status: New status value
        error_reason: Optional error reason for failed statuses
    """
    conn.execute("""
        UPDATE source
        SET status = ?, error_reason = ?
        WHERE source_id = ?
    """, (status, error_reason, source_id))

    conn.commit()


def update_source_fetch_result(
    conn: sqlite3.Connection,
    source_id: str,
    status: str,
    url_final: str,
    content_hash: str,
    etag: Optional[str] = None,
    last_modified: Optional[str] = None
) -> None:
    """Update source with fetch result metadata.

    Args:
        conn: SQLite connection
        source_id: Source identifier
        status: Status after fetch (e.g., "done")
        url_final: Final URL after redirects
        content_hash: SHA256 hash of content
        etag: ETag header if present
        last_modified: Last-Modified header if present
    """
    fetched_at = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        UPDATE source
        SET status = ?,
            url_final = ?,
            content_hash = ?,
            etag = ?,
            last_modified = ?,
            fetched_at = ?
        WHERE source_id = ?
    """, (status, url_final, content_hash, etag, last_modified, fetched_at, source_id))

    conn.commit()


def get_source_by_canonical_url(
    conn: sqlite3.Connection,
    ckb_id: str,
    canonical_url: str,
) -> Optional[dict]:
    """Return source row dict for (ckb_id, canonical_url), or None if not found.

    Always includes: source_id, content_hash (may be None), ingest_run_id, status.
    """
    conn.row_factory = sqlite3.Row
    cursor = conn.execute(
        "SELECT * FROM source WHERE ckb_id=? AND canonical_url=? LIMIT 1",
        (ckb_id, canonical_url),
    )
    row = cursor.fetchone()
    return dict(row) if row else None


def update_source_ingest_run(
    conn: sqlite3.Connection,
    source_id: str,
    ingest_run_id: str,
) -> None:
    """Update source.ingest_run_id to the current run.

    Called when re-ingesting an existing source (same canonical_url, new ingest_run).
    """
    conn.execute(
        "UPDATE source SET ingest_run_id=? WHERE source_id=?",
        (ingest_run_id, source_id),
    )
    conn.commit()


def get_source(conn: sqlite3.Connection, source_id: str) -> Optional[dict]:
    """Retrieve a source row by ID.

    Args:
        conn: SQLite connection
        source_id: Source identifier

    Returns:
        Dict of source fields or None if not found
    """
    conn.row_factory = sqlite3.Row
    cursor = conn.execute("""
        SELECT * FROM source WHERE source_id = ?
    """, (source_id,))

    row = cursor.fetchone()
    return dict(row) if row else None
