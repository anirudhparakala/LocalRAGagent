"""Entity DB operations (CP-S02): entity / chunk_entity CRUD.

None of these functions commit; the caller owns the transaction so that the
backfill can make all writes for one CKB atomic.  Tables are created by
schema.ensure_entity_tables().
"""

import sqlite3
from typing import Iterator, List, Optional, Sequence, Tuple

from rag.models.ids import generate_entity_id

# (norm, label, mention_count)
EntityTuple = Tuple[str, str, int]

# SQLite's default bound-variable limit is 999 on older builds.
_IN_CHUNK = 500


def iter_chunks_for_extraction(
    conn: sqlite3.Connection,
    ckb_id: str,
    limit: Optional[int] = None,
) -> Iterator[Tuple[str, str]]:
    """Yield (chunk_id, text_norm) for active chunks with non-empty text_norm.

    Ordered by (doc_id, chunk_index, chunk_id) for determinism.

    Args:
        conn: SQLite connection
        ckb_id: CKB to read
        limit: Optional max number of chunks (smoke runs)
    """
    sql = (
        "SELECT chunk_id, text_norm FROM chunk "
        "WHERE ckb_id = ? AND active = 1 "
        "AND trim(coalesce(text_norm, '')) != '' "
        "ORDER BY doc_id, chunk_index, chunk_id"
    )
    params: Tuple = (ckb_id,)
    if limit is not None:
        sql += " LIMIT ?"
        params = (ckb_id, int(limit))
    cursor = conn.execute(sql, params)
    for row in cursor:
        yield row[0], row[1]


def has_chunk_entities(conn: sqlite3.Connection, ckb_id: str) -> bool:
    """True if the CKB already has at least one chunk_entity row."""
    row = conn.execute(
        "SELECT 1 FROM chunk_entity ce JOIN entity e ON e.entity_id = ce.entity_id "
        "WHERE e.ckb_id = ? LIMIT 1",
        (ckb_id,),
    ).fetchone()
    return row is not None


def delete_ckb_entities(conn: sqlite3.Connection, ckb_id: str) -> None:
    """Delete all entity and chunk_entity rows of one CKB (no commit)."""
    conn.execute(
        "DELETE FROM chunk_entity WHERE entity_id IN "
        "(SELECT entity_id FROM entity WHERE ckb_id = ?)",
        (ckb_id,),
    )
    conn.execute("DELETE FROM entity WHERE ckb_id = ?", (ckb_id,))


def insert_chunk_entities(
    conn: sqlite3.Connection,
    ckb_id: str,
    chunk_entities: Sequence[Tuple[str, Sequence[EntityTuple]]],
) -> int:
    """Insert entities and chunk->entity links (no commit).

    Entity rows are INSERT OR IGNORE (df left at 0 until recompute_df);
    chunk_entity rows are INSERT OR REPLACE by (chunk_id, entity_id).

    Args:
        conn: SQLite connection
        ckb_id: CKB the chunks belong to
        chunk_entities: [(chunk_id, [(norm, label, mention_count), ...]), ...]

    Returns:
        Number of chunk_entity rows written.
    """
    entity_rows: List[Tuple[str, str, str, str]] = []
    link_rows: List[Tuple[str, str, int]] = []
    for chunk_id, entities in chunk_entities:
        for norm, label, mention_count in entities:
            entity_id = generate_entity_id(ckb_id, norm, label)
            entity_rows.append((entity_id, ckb_id, norm, label))
            link_rows.append((chunk_id, entity_id, int(mention_count)))

    if not link_rows:
        return 0

    conn.executemany(
        "INSERT OR IGNORE INTO entity (entity_id, ckb_id, norm, label, df) "
        "VALUES (?, ?, ?, ?, 0)",
        entity_rows,
    )
    conn.executemany(
        "INSERT OR REPLACE INTO chunk_entity (chunk_id, entity_id, mention_count) "
        "VALUES (?, ?, ?)",
        link_rows,
    )
    return len(link_rows)


def recompute_df(
    conn: sqlite3.Connection,
    ckb_id: str,
    entity_ids: Optional[Sequence[str]] = None,
) -> None:
    """Recompute entity.df = number of distinct chunks per entity (no commit).

    Args:
        conn: SQLite connection
        ckb_id: CKB whose entities are updated
        entity_ids: Restrict to these entities (ingest hook); None = whole CKB.
    """
    update = (
        "UPDATE entity SET df = ("
        "SELECT COUNT(DISTINCT ce.chunk_id) FROM chunk_entity ce "
        "WHERE ce.entity_id = entity.entity_id) "
        "WHERE ckb_id = ?"
    )
    if entity_ids is None:
        conn.execute(update, (ckb_id,))
        return
    ids = sorted(set(entity_ids))
    for i in range(0, len(ids), _IN_CHUNK):
        part = ids[i : i + _IN_CHUNK]
        placeholders = ",".join("?" * len(part))
        conn.execute(
            f"{update} AND entity_id IN ({placeholders})",
            (ckb_id, *part),
        )


def count_entities(conn: sqlite3.Connection, ckb_id: str) -> int:
    """Number of distinct entities of a CKB."""
    return conn.execute(
        "SELECT COUNT(*) FROM entity WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()[0]


def count_chunk_entity_rows(conn: sqlite3.Connection, ckb_id: str) -> int:
    """Number of chunk_entity rows of a CKB."""
    return conn.execute(
        "SELECT COUNT(*) FROM chunk_entity ce JOIN entity e "
        "ON e.entity_id = ce.entity_id WHERE e.ckb_id = ?",
        (ckb_id,),
    ).fetchone()[0]
