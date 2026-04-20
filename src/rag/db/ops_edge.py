"""Edge DB operations: bulk insert with Python-level dedup.

bulk_insert_edges() deduplicates in Python before any SQL:
  1. Group by (from_chunk_id, to_chunk_id or to_external_ref, edge_type).
     Provenance is NOT part of the grouping key.
  2. Within each group keep the highest-confidence record.
     Tie-break: provenance="structure" wins; then stable sort by provenance asc.
  3. INSERT OR IGNORE via executemany (handles idempotent re-runs on edge_id PK).
  4. Return actual insertion count via total_changes delta.
"""

import logging
import sqlite3
from typing import Dict, List, Optional, Tuple

from rag.models.edge import EdgeRecord

logger = logging.getLogger(__name__)


def bulk_insert_edges(conn: sqlite3.Connection, edges: List[EdgeRecord]) -> int:
    """Insert a list of edges into the edge table with Python-level dedup.

    Args:
        conn: SQLite connection (WAL mode, FK on — from connection.py factory).
        edges: List of EdgeRecord to insert.  May contain logical duplicates
               (same from/to/type with different provenance) — collapsed here.

    Returns:
        Number of rows actually inserted (may be less than len(edges) due to
        dedup or idempotent re-runs hitting existing edge_id PKs).
    """
    if not edges:
        return 0

    # ------------------------------------------------------------------
    # Step 1 + 2: Python-level dedup
    # ------------------------------------------------------------------
    groups: Dict[Tuple, List[EdgeRecord]] = {}
    for edge in edges:
        to_ref: Optional[str] = (
            edge.to_chunk_id if edge.to_chunk_id is not None else edge.to_external_ref
        )
        key = (edge.from_chunk_id, to_ref, edge.edge_type)
        groups.setdefault(key, []).append(edge)

    deduped: List[EdgeRecord] = [_pick_winner(group) for group in groups.values()]

    # ------------------------------------------------------------------
    # Step 3: INSERT OR IGNORE
    # ------------------------------------------------------------------
    sql = """
        INSERT OR IGNORE INTO edge
            (edge_id, ckb_id, from_chunk_id, to_chunk_id, to_external_ref,
             edge_type, suggested, active, confidence, provenance,
             evidence_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    rows = [
        (
            e.edge_id,
            e.ckb_id,
            e.from_chunk_id,
            e.to_chunk_id,
            e.to_external_ref,
            e.edge_type,
            e.suggested,
            e.active,
            e.confidence,
            e.provenance,
            e.evidence_json,
            e.created_at,
        )
        for e in deduped
    ]

    # ------------------------------------------------------------------
    # Step 4: count actual insertions via total_changes delta
    # ------------------------------------------------------------------
    before = conn.total_changes
    conn.executemany(sql, rows)
    after = conn.total_changes
    conn.commit()

    inserted = after - before
    logger.debug("bulk_insert_edges: %d rows inserted (%d after dedup)", inserted, len(deduped))
    return inserted


def delete_edges_for_chunks(conn: sqlite3.Connection, chunk_ids: List[str]) -> int:
    """Hard DELETE edges where from_chunk_id OR to_chunk_id is in chunk_ids.

    Returns count deleted. Returns 0 if chunk_ids is empty.
    """
    if not chunk_ids:
        return 0
    placeholders = ",".join("?" for _ in chunk_ids)
    params = list(chunk_ids) + list(chunk_ids)
    cursor = conn.execute(
        f"DELETE FROM edge WHERE from_chunk_id IN ({placeholders}) OR to_chunk_id IN ({placeholders})",
        params,
    )
    return cursor.rowcount


def deactivate_edges_by_chunks(
    conn: sqlite3.Connection,
    chunk_ids: List[str],
) -> int:
    """Set active=0 for all edges where from_chunk_id OR to_chunk_id is in chunk_ids.

    Returns count of deactivated edges. Returns 0 immediately if chunk_ids is empty.
    """
    if not chunk_ids:
        return 0
    placeholders = ",".join("?" for _ in chunk_ids)
    params = list(chunk_ids) + list(chunk_ids)
    before = conn.total_changes
    conn.execute(
        f"UPDATE edge SET active=0 WHERE from_chunk_id IN ({placeholders}) OR to_chunk_id IN ({placeholders})",
        params,
    )
    conn.commit()
    return conn.total_changes - before


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _pick_winner(group: List[EdgeRecord]) -> EdgeRecord:
    """Return the best EdgeRecord from a dedup group.

    Selection rules (applied in order):
      1. Highest confidence.
      2. Tie: provenance="structure" wins.
      3. Tie, no structure candidate: stable sort by provenance string ascending.
    """
    def _sort_key(e: EdgeRecord) -> Tuple:
        structure_first = 0 if e.provenance == "structure" else 1
        return (-e.confidence, structure_first, e.provenance)

    return sorted(group, key=_sort_key)[0]
