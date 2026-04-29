"""Rebuild Qdrant index for a CKB from existing SQLite data.

Run this when Qdrant and SQLite are out of sync — e.g. after a failed
ingest, a manual DB edit, or after the embedding model was switched.
Reads all active chunks from SQLite, re-embeds them with the current
model, and recreates the Qdrant collection cleanly.

The backend must be STOPPED before running this (Qdrant uses an
exclusive file lock on the local storage directory).

Usage:
    python scripts/reindex_ckb.py stress_science
    python scripts/reindex_ckb.py stress_legal
    python scripts/reindex_ckb.py stress_science --dry-run   # just print chunk count
"""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO / "src"))

from rag.config import load_ckb_config
from rag.db.connection import get_db
from rag.index.embedder import embed_chunks
from rag.index.qdrant_store import QdrantStore
from rag.models.chunk import ChunkRecord


def load_chunks_from_sqlite(conn, ckb_id: str) -> list[ChunkRecord]:
    """Read all active, non-boilerplate, non-duplicate chunks from SQLite."""
    rows = conn.execute("""
        SELECT
            chunk_id, doc_id, ckb_id, chunk_index, active,
            heading_path_json, chunk_type, page,
            element_index_start, element_index_end,
            start_offset, end_offset,
            text_raw, text_norm, token_estimate,
            metadata_json, duplicate_of_chunk_id, boilerplate_flag
        FROM chunk
        WHERE ckb_id = ? AND active = 1
        ORDER BY doc_id, chunk_index ASC
    """, (ckb_id,)).fetchall()

    chunks = []
    for r in rows:
        try:
            heading_path = json.loads(r[5]) if r[5] else []
        except (json.JSONDecodeError, TypeError):
            heading_path = []
        try:
            metadata_json = json.loads(r[15]) if r[15] else {}
        except (json.JSONDecodeError, TypeError):
            metadata_json = {}

        chunks.append(ChunkRecord(
            chunk_id=r[0],
            doc_id=r[1],
            ckb_id=r[2],
            chunk_index=r[3],
            active=bool(r[4]),
            heading_path=heading_path,
            chunk_type=r[6] or "paragraph",
            page=r[7],
            element_index_start=r[8] or 0,
            element_index_end=r[9] or 0,
            start_offset=r[10],
            end_offset=r[11],
            text_raw=r[12] or "",
            text_norm=r[13] or "",
            token_estimate=r[14] or 0,
            metadata_json=metadata_json,
            duplicate_of_chunk_id=r[16],
            boilerplate_flag=bool(r[17]),
        ))
    return chunks


def verify_sync(store: QdrantStore, conn, n: int = 20) -> float:
    """Sample n Qdrant points and return fraction that exist in SQLite."""
    try:
        points, _ = store.client.scroll(store.collection_name, limit=n, with_payload=True)
        chunk_ids = [p.payload.get("chunk_id", "") for p in points if p.payload.get("chunk_id")]
    except Exception:
        return 0.0
    if not chunk_ids:
        return 1.0
    placeholders = ",".join("?" * len(chunk_ids))
    row = conn.execute(
        f"SELECT COUNT(*) FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchone()
    found = row[0] if row else 0
    return found / len(chunk_ids)


def main():
    parser = argparse.ArgumentParser(description="Rebuild Qdrant index from SQLite for a CKB")
    parser.add_argument("ckb_id", help="CKB identifier (e.g. stress_science)")
    parser.add_argument("--dry-run", action="store_true", help="Count chunks only, no embedding")
    args = parser.parse_args()

    ckb_id = args.ckb_id
    config = load_ckb_config(REPO / "config" / "ckb_config.yaml")
    base = config.ckb_base_dir
    db_path = base / ckb_id / "data.db"

    if not db_path.exists():
        print(f"ERROR: no database at {db_path}")
        sys.exit(1)

    conn = get_db(db_path)

    print(f"\n=== Reindex: {ckb_id} ===")
    print(f"DB: {db_path}")

    # Load chunks
    t0 = time.time()
    chunks = load_chunks_from_sqlite(conn, ckb_id)
    duplicates = sum(1 for c in chunks if c.duplicate_of_chunk_id is not None)
    boilerplate = sum(1 for c in chunks if c.boilerplate_flag)
    eligible = len(chunks) - duplicates - boilerplate
    print(f"\nChunks in SQLite (active=1): {len(chunks)}")
    print(f"  duplicates: {duplicates}")
    print(f"  boilerplate: {boilerplate}")
    print(f"  will embed: {eligible}")

    if args.dry_run:
        print("\n--dry-run: stopping here.")
        conn.close()
        return

    if eligible == 0:
        print("\nERROR: nothing to embed. Check that the CKB was ingested successfully.")
        conn.close()
        sys.exit(1)

    # Embed
    print(f"\nEmbedding {eligible} chunks (model loads on first call)...")
    t1 = time.time()
    embedded = embed_chunks(chunks, config.runtime)
    embed_ms = int((time.time() - t1) * 1000)
    print(f"Embedded {len(embedded)} chunks in {embed_ms}ms")

    # Recreate Qdrant collection
    store = QdrantStore(ckb_id, config.runtime, base_dir=base)
    print(f"\nRecreating Qdrant collection: {store.collection_name}")
    store.recreate_collection()

    # Upsert
    print(f"Upserting {len(embedded)} points...")
    t2 = time.time()
    store.upsert(embedded)
    upsert_ms = int((time.time() - t2) * 1000)
    print(f"Upserted in {upsert_ms}ms")

    # Verify sync
    match_rate = verify_sync(store, conn)
    print(f"\nSync check: {match_rate:.0%} of sampled Qdrant IDs exist in SQLite")
    if match_rate >= 0.80:
        print("OK — index is in sync.")
    else:
        print("WARNING — sync check failed. Something went wrong.")

    store.close()
    conn.close()

    total_ms = int((time.time() - t0) * 1000)
    print(f"\nTotal time: {total_ms}ms")
    print(f"\nNext step: start the backend and run the golden eval.")


if __name__ == "__main__":
    main()
