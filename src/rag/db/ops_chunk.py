"""Chunk table operations.

Bulk insert chunks with inline vs file-path storage per §3.5.
inline_max_chars = 10000 from config.
"""

import sqlite3
import json
from pathlib import Path
from typing import List, Optional, Dict, Any

from ..models.chunk import ChunkRecord


def bulk_insert_chunks(
    conn: sqlite3.Connection,
    chunks: List[ChunkRecord],
    inline_max_chars: int = 10000,
    storage_base: Optional[Path] = None,
) -> int:
    """Insert multiple chunks into the chunk table.

    For chunks with text exceeding inline_max_chars, stores text to
    filesystem and saves the path instead.

    Args:
        conn: SQLite connection
        chunks: List of ChunkRecord objects
        inline_max_chars: Max chars to store inline (default 10000)
        storage_base: Base path for file storage (ckb/{ckb_id}/chunks/)

    Returns:
        Number of chunks inserted
    """
    if not chunks:
        return 0

    cursor = conn.cursor()
    inserted = 0

    for chunk in chunks:
        text_raw = chunk.text_raw
        text_norm = chunk.text_norm
        text_raw_path = None
        text_norm_path = None

        # File-path storage for large chunks
        if len(text_raw) > inline_max_chars or len(text_norm) > inline_max_chars:
            if storage_base:
                chunk_dir = storage_base / chunk.doc_id
                chunk_dir.mkdir(parents=True, exist_ok=True)

                raw_path = chunk_dir / f"{chunk.chunk_id}_raw.txt"
                norm_path = chunk_dir / f"{chunk.chunk_id}_norm.txt"
                raw_path.write_text(text_raw, encoding="utf-8")
                norm_path.write_text(text_norm, encoding="utf-8")

                text_raw_path = str(raw_path)
                text_norm_path = str(norm_path)
                text_raw = None
                text_norm = None

        metadata_str = json.dumps(chunk.metadata_json, ensure_ascii=False)

        cursor.execute("""
            INSERT OR REPLACE INTO chunk (
                chunk_id, doc_id, ckb_id, chunk_index, active,
                heading_path_json, chunk_type, page,
                element_index_start, element_index_end,
                start_offset, end_offset,
                text_raw, text_norm, text_raw_path, text_norm_path,
                duplicate_of_chunk_id, boilerplate_flag, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            chunk.chunk_id,
            chunk.doc_id,
            chunk.ckb_id,
            chunk.chunk_index,
            chunk.active,
            json.dumps(chunk.heading_path),
            chunk.chunk_type,
            chunk.page,
            chunk.element_index_start,
            chunk.element_index_end,
            chunk.start_offset,
            chunk.end_offset,
            text_raw,
            text_norm,
            text_raw_path,
            text_norm_path,
            chunk.duplicate_of_chunk_id,
            chunk.boilerplate_flag,
            metadata_str,
        ))
        inserted += 1

    conn.commit()
    return inserted


def get_chunks_by_doc(
    conn: sqlite3.Connection,
    doc_id: str,
) -> List[Dict[str, Any]]:
    """Retrieve all chunks for a document, ordered by chunk_index.

    Args:
        conn: SQLite connection
        doc_id: Document ID

    Returns:
        List of chunk dicts
    """
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM chunk WHERE doc_id = ? ORDER BY chunk_index",
        (doc_id,)
    )
    rows = cursor.fetchall()

    columns = [desc[0] for desc in cursor.description]
    result = []
    for row in rows:
        d = dict(zip(columns, row))
        if d.get("heading_path_json"):
            d["heading_path"] = json.loads(d["heading_path_json"])
        if d.get("metadata_json"):
            d["metadata"] = json.loads(d["metadata_json"])
        result.append(d)
    return result


def get_chunk(conn: sqlite3.Connection, chunk_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a single chunk by ID.

    Args:
        conn: SQLite connection
        chunk_id: Chunk ID

    Returns:
        Chunk dict or None
    """
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chunk WHERE chunk_id = ?", (chunk_id,))
    row = cursor.fetchone()
    if row is None:
        return None

    columns = [desc[0] for desc in cursor.description]
    d = dict(zip(columns, row))
    if d.get("heading_path_json"):
        d["heading_path"] = json.loads(d["heading_path_json"])
    if d.get("metadata_json"):
        d["metadata"] = json.loads(d["metadata_json"])
    return d


def deactivate_chunks_by_doc(
    conn: sqlite3.Connection,
    doc_id: str,
) -> List[str]:
    """Set active=0 for all chunks of doc_id. Returns list of deactivated chunk_ids.

    Two queries: SELECT to collect IDs, then UPDATE to deactivate.
    """
    cursor = conn.cursor()
    cursor.execute("SELECT chunk_id FROM chunk WHERE doc_id=?", (doc_id,))
    chunk_ids = [row[0] for row in cursor.fetchall()]
    if chunk_ids:
        cursor.execute("UPDATE chunk SET active=0 WHERE doc_id=?", (doc_id,))
        conn.commit()
    return chunk_ids


def update_chunks_dedup(
    conn: sqlite3.Connection,
    updates: List[tuple],
) -> None:
    """Set duplicate_of_chunk_id for a batch of chunks.

    Provided for CP-20 cross-CKB dedup. Not called in CP-11's pre-insert
    dedup path (which sets flags in-memory before bulk_insert_chunks).

    Args:
        conn: SQLite connection
        updates: List of (chunk_id, canonical_chunk_id) tuples
    """
    if not updates:
        return
    cursor = conn.cursor()
    cursor.executemany(
        "UPDATE chunk SET duplicate_of_chunk_id = ? WHERE chunk_id = ?",
        [(canonical_id, chunk_id) for chunk_id, canonical_id in updates],
    )
    conn.commit()


def update_chunks_boilerplate(
    conn: sqlite3.Connection,
    chunk_ids: List[str],
) -> None:
    """Set boilerplate_flag = 1 for the given chunk IDs.

    Guards against empty list (SQLite raises a syntax error on IN ()).

    Args:
        conn: SQLite connection
        chunk_ids: Chunk IDs to flag as boilerplate
    """
    if not chunk_ids:
        return
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in chunk_ids)
    cursor.execute(
        f"UPDATE chunk SET boilerplate_flag = 1 WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    conn.commit()


def get_chunk_ids_for_source(conn: sqlite3.Connection, source_id: str) -> List[str]:
    """Return all chunk_ids for a source (via source → doc → chunk join)."""
    cursor = conn.cursor()
    cursor.execute("""
        SELECT c.chunk_id
        FROM chunk c
        JOIN doc d ON c.doc_id = d.doc_id
        WHERE d.source_id = ?
    """, (source_id,))
    return [row[0] for row in cursor.fetchall()]


def delete_chunks_for_source(conn: sqlite3.Connection, source_id: str) -> int:
    """Hard DELETE all chunks for a source. Returns count deleted."""
    cursor = conn.cursor()
    cursor.execute("""
        DELETE FROM chunk
        WHERE doc_id IN (SELECT doc_id FROM doc WHERE source_id = ?)
    """, (source_id,))
    return cursor.rowcount


def get_chunks_by_ids_multi(
    conns: Dict[str, "sqlite3.Connection"],
    chunk_ids: List[str],
) -> List[Dict[str, Any]]:
    """Retrieve chunks across multiple CKB databases.

    Queries each DB in conns, unions results, deduplicates by chunk_id.
    Missing IDs are silently skipped (same contract as get_chunks_by_ids).
    """
    if not chunk_ids or not conns:
        return []
    seen: set = set()
    results: List[Dict[str, Any]] = []
    for conn in conns.values():
        for chunk in get_chunks_by_ids(conn, chunk_ids):
            cid = chunk["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                results.append(chunk)
    return results


def get_chunks_by_ids(
    conn: sqlite3.Connection,
    chunk_ids: List[str],
) -> List[Dict[str, Any]]:
    """Retrieve multiple chunks by their IDs.

    Handles file-path text storage: if text_raw is NULL and text_raw_path
    is set, reads text from file. Same for text_norm / text_norm_path.

    Per CP-07 P2.

    Args:
        conn: SQLite connection
        chunk_ids: List of chunk IDs to retrieve

    Returns:
        List of chunk dicts (same format as get_chunk), preserving
        input order. Missing IDs are silently skipped.
    """
    if not chunk_ids:
        return []

    cursor = conn.cursor()

    # Query all chunks by IDs
    placeholders = ",".join("?" for _ in chunk_ids)
    cursor.execute(
        f"SELECT * FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids
    )
    rows = cursor.fetchall()

    # Build chunk_id -> row mapping
    columns = [desc[0] for desc in cursor.description]
    chunk_map = {}
    for row in rows:
        d = dict(zip(columns, row))

        # Handle file-path storage for text_raw
        if d.get("text_raw") is None and d.get("text_raw_path"):
            text_raw_path_obj = Path(d["text_raw_path"])
            if text_raw_path_obj.exists():
                d["text_raw"] = text_raw_path_obj.read_text(encoding="utf-8")

        # Handle file-path storage for text_norm
        if d.get("text_norm") is None and d.get("text_norm_path"):
            text_norm_path_obj = Path(d["text_norm_path"])
            if text_norm_path_obj.exists():
                d["text_norm"] = text_norm_path_obj.read_text(encoding="utf-8")

        # Parse JSON fields
        if d.get("heading_path_json"):
            d["heading_path"] = json.loads(d["heading_path_json"])
        if d.get("metadata_json"):
            d["metadata"] = json.loads(d["metadata_json"])

        chunk_map[d["chunk_id"]] = d

    # Return in input order, skipping missing IDs
    result = []
    for chunk_id in chunk_ids:
        if chunk_id in chunk_map:
            result.append(chunk_map[chunk_id])

    return result
