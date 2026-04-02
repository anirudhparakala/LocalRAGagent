"""CKB and ingest_run table operations.

Per CP-06 specification.
"""

import sqlite3
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any


def upsert_ckb(
    conn: sqlite3.Connection,
    ckb_id: str,
    name: str,
    config_version: str = "phase1_v1"
) -> None:
    """Insert or update CKB row.

    Idempotent — safe to call multiple times on the same ckb_id;
    does not reset a ready CKB.

    New rows are inserted with build_status='building'.
    Existing rows: 'pending'/'building' → 'building'; 'ready'/'failed' → preserved.

    Args:
        conn: SQLite connection
        ckb_id: CKB identifier
        name: Human-readable CKB name
        config_version: Config version string
    """
    now = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        INSERT INTO ckb (ckb_id, name, config_version, build_status, created_at, updated_at)
        VALUES (?, ?, ?, 'building', ?, ?)
        ON CONFLICT(ckb_id) DO UPDATE SET
            name = excluded.name,
            config_version = excluded.config_version,
            updated_at = excluded.updated_at,
            build_status = CASE
                WHEN ckb.build_status IN ('pending', 'building') THEN 'building'
                ELSE ckb.build_status
            END
    """, (ckb_id, name, config_version, now, now))

    conn.commit()


def update_ckb_status(
    conn: sqlite3.Connection,
    ckb_id: str,
    build_status: str
) -> None:
    """Update CKB build status.

    Args:
        conn: SQLite connection
        ckb_id: CKB identifier
        build_status: New status (ready, failed, building)
    """
    updated_at = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        UPDATE ckb
        SET build_status = ?, updated_at = ?
        WHERE ckb_id = ?
    """, (build_status, updated_at, ckb_id))

    conn.commit()


def insert_ingest_run(
    conn: sqlite3.Connection,
    ingest_run_id: str,
    ckb_id: str,
    status: str = "running"
) -> None:
    """Insert new ingest run record.

    Args:
        conn: SQLite connection
        ingest_run_id: Ingest run identifier
        ckb_id: CKB identifier (foreign key)
        status: Initial status (running, completed, failed)
    """
    started_at = datetime.now(timezone.utc).isoformat()

    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, status, started_at)
        VALUES (?, ?, ?, ?)
    """, (ingest_run_id, ckb_id, status, started_at))

    conn.commit()


def update_ingest_run(
    conn: sqlite3.Connection,
    ingest_run_id: str,
    status: str,
    stats_json: Optional[Dict[str, Any]] = None
) -> None:
    """Update ingest run status and stats.

    Args:
        conn: SQLite connection
        ingest_run_id: Ingest run identifier
        status: New status (completed, failed)
        stats_json: Optional stats dict (sources_ok, sources_degraded, sources_failed, total_chunks)
    """
    completed_at = datetime.now(timezone.utc).isoformat()
    stats_str = json.dumps(stats_json) if stats_json else None

    conn.execute("""
        UPDATE ingest_run
        SET status = ?, completed_at = ?, stats_json = ?
        WHERE ingest_run_id = ?
    """, (status, completed_at, stats_str, ingest_run_id))

    conn.commit()


def get_ingest_run(
    conn: sqlite3.Connection,
    ingest_run_id: str
) -> Optional[Dict[str, Any]]:
    """Retrieve ingest run by ID.

    Args:
        conn: SQLite connection
        ingest_run_id: Ingest run identifier

    Returns:
        Dict of ingest_run fields or None if not found
    """
    conn.row_factory = sqlite3.Row
    cursor = conn.execute("""
        SELECT * FROM ingest_run WHERE ingest_run_id = ?
    """, (ingest_run_id,))

    row = cursor.fetchone()
    if row is None:
        return None

    result = dict(row)
    # Deserialize stats_json if present
    if result.get("stats_json"):
        result["stats"] = json.loads(result["stats_json"])

    return result
