"""Content versioning for re-ingest: deactivate old doc/chunks/edges and Qdrant points.

Per CP-20 specification §4.3.
"""

import logging
import sqlite3

from ..db.ops_doc import update_doc_status
from ..db.ops_chunk import deactivate_chunks_by_doc
from ..db.ops_edge import deactivate_edges_by_chunks
from ..index.qdrant_store import QdrantStore
from ..models.ids import generate_qdrant_point_id

logger = logging.getLogger(__name__)


def handle_reingest(
    conn: sqlite3.Connection,
    source_id: str,
    ckb_id: str,
    qdrant_store: QdrantStore,
) -> int:
    """Deactivate current active doc/chunks/edges for source_id; delete their Qdrant points.

    Returns new doc_version = old_version + 1.

    Called after a content_hash change is confirmed by pipeline.py. Does NOT create
    the replacement doc — that is pipeline.py's responsibility.

    Three cases for the latest doc row:
      a) No row found → return 1 (truly first ingest; no prior doc at all)
      b) Row found, active=0 → prior ingest failed after inserting a doc row;
         skip deactivation (already inactive). Return found_version + 1.
      c) Row found, active=1 → full deactivation path. Return found_version + 1.
    """
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT doc_id, version, active FROM doc
        WHERE source_id=? AND ckb_id=?
        ORDER BY version DESC LIMIT 1
        """,
        (source_id, ckb_id),
    )
    row = cursor.fetchone()

    # Case (a): no prior doc at all
    if row is None:
        logger.debug("handle_reingest: no prior doc for source %s — returning version 1", source_id)
        return 1

    doc_id, found_version, active = row[0], row[1], row[2]

    # Case (b): prior doc exists but already inactive
    if not active:
        logger.debug(
            "handle_reingest: prior doc %s already inactive — returning version %d",
            doc_id, found_version + 1,
        )
        return found_version + 1

    # Case (c): active doc — deactivate doc, chunks, edges, Qdrant points
    logger.info(
        "handle_reingest: deactivating doc %s (version %d) for source %s",
        doc_id, found_version, source_id,
    )

    # Query chunk_ids BEFORE any deactivation so we can delete from Qdrant first.
    # Qdrant delete must precede SQLite deactivation: if Qdrant delete fails, SQLite
    # remains consistent (old chunks still active and retrievable). If we deactivated
    # SQLite first and Qdrant delete failed, stale Qdrant points with active=True
    # payload would be returned by dense retrieval despite being logically inactive.
    chunk_id_cursor = conn.cursor()
    chunk_id_cursor.execute("SELECT chunk_id FROM chunk WHERE doc_id=?", (doc_id,))
    chunk_ids = [row[0] for row in chunk_id_cursor.fetchall()]

    if chunk_ids:
        point_ids = [str(generate_qdrant_point_id(cid)) for cid in chunk_ids]
        try:
            qdrant_store.delete(point_ids)
            logger.info(
                "handle_reingest: deleted %d Qdrant points for doc %s",
                len(point_ids), doc_id,
            )
        except Exception as e:
            logger.warning(
                "handle_reingest: Qdrant delete failed for doc %s (non-fatal): %s",
                doc_id, e,
            )

    chunk_ids = deactivate_chunks_by_doc(conn, doc_id)
    deactivated_edges = deactivate_edges_by_chunks(conn, chunk_ids)
    update_doc_status(conn, doc_id, active=False)

    logger.info(
        "handle_reingest: deactivated %d chunks, %d edges for doc %s",
        len(chunk_ids), deactivated_edges, doc_id,
    )

    return found_version + 1
