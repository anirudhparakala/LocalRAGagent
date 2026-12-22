"""Diagnostic: compare Qdrant vs SQLite for eval_govt_finance."""
import sys
sys.path.insert(0, ".")

from pathlib import Path
from qdrant_client import QdrantClient
from src.rag.db.connection import get_db

ckb_id = "eval_govt_finance"
qdrant_path = Path(f"ckb/{ckb_id}/qdrant")
db_path = Path(f"ckb/{ckb_id}/data.db")

print(f"Qdrant path: {qdrant_path}")
print(f"DB path: {db_path}")

client = QdrantClient(path=str(qdrant_path))
collections = [c.name for c in client.get_collections().collections]
print(f"Qdrant collections: {collections}")

if collections:
    col = collections[0]
    info = client.get_collection(col)
    print(f"Qdrant points_count: {info.points_count}")

    points, _ = client.scroll(col, limit=20, with_payload=True)
    qdrant_chunk_ids = [p.payload.get("chunk_id", "") for p in points if p.payload.get("chunk_id")]
    print(f"Sampled {len(qdrant_chunk_ids)} chunk_ids from Qdrant")

    db = get_db(db_path)
    sql_count = db.execute("SELECT COUNT(*) FROM chunk WHERE active=1").fetchone()[0]
    print(f"SQLite active chunks: {sql_count}")

    placeholders = ",".join("?" * len(qdrant_chunk_ids))
    found = db.execute(
        f"SELECT COUNT(*) FROM chunk WHERE chunk_id IN ({placeholders})", qdrant_chunk_ids
    ).fetchone()[0]
    print(f"Match: {found}/{len(qdrant_chunk_ids)} = {found/len(qdrant_chunk_ids)*100:.0f}%")

    # Show one non-matching chunk_id to understand the prefix pattern
    for cid in qdrant_chunk_ids:
        row = db.execute("SELECT chunk_id FROM chunk WHERE chunk_id=?", (cid,)).fetchone()
        if row is None:
            print(f"Missing from SQLite example: {cid!r}")
            break

    # Show one matching chunk_id
    for cid in qdrant_chunk_ids:
        row = db.execute("SELECT chunk_id FROM chunk WHERE chunk_id=?", (cid,)).fetchone()
        if row:
            print(f"Matching example: {cid!r}")
            break

    db.close()

client.close()
