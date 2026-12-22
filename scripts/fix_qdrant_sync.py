"""Remove stale Qdrant points that no longer exist in SQLite.

Run this when Qdrant has more points than SQLite active chunks (orphaned data
from a prior ingest that wasn't properly cleared during CKB deletion).

Usage:
    python scripts/fix_qdrant_sync.py [ckb_id]
    python scripts/fix_qdrant_sync.py eval_govt_finance
"""
import sys
sys.path.insert(0, ".")

from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import PointIdsList

from src.rag.db.connection import get_db
from src.rag.models.ids import generate_qdrant_point_id

ckb_id = sys.argv[1] if len(sys.argv) > 1 else "eval_govt_finance"
qdrant_path = Path(f"ckb/{ckb_id}/qdrant")
db_path = Path(f"ckb/{ckb_id}/data.db")

print(f"CKB: {ckb_id}")
print(f"Qdrant path: {qdrant_path}")

client = QdrantClient(path=str(qdrant_path))
collections = [c.name for c in client.get_collections().collections]
if not collections:
    print("No Qdrant collections found — nothing to fix.")
    client.close(); sys.exit(0)

col_name = collections[0]
info = client.get_collection(col_name)
print(f"Qdrant collection: {col_name}")
print(f"Qdrant total points: {info.points_count}")

# --- 1. Load all active chunk_ids from SQLite ---
db = get_db(db_path)
rows = db.execute("SELECT chunk_id FROM chunk WHERE active=1").fetchall()
db.close()
valid_chunk_ids = {r[0] for r in rows}
print(f"SQLite active chunks: {len(valid_chunk_ids)}")

# --- 2. Scroll ALL Qdrant points and find stale ones ---
stale_point_ids = []
offset = None
batch = 500
total_scanned = 0

while True:
    points, next_offset = client.scroll(
        col_name, limit=batch, offset=offset, with_payload=True
    )
    if not points:
        break
    for p in points:
        chunk_id = p.payload.get("chunk_id", "")
        if chunk_id not in valid_chunk_ids:
            stale_point_ids.append(str(p.id))
    total_scanned += len(points)
    if next_offset is None:
        break
    offset = next_offset

print(f"Scanned {total_scanned} Qdrant points")
print(f"Stale points to delete: {len(stale_point_ids)}")

if not stale_point_ids:
    print("Already in sync — nothing to delete.")
    client.close(); sys.exit(0)

# --- 3. Delete stale points in batches ---
DELETE_BATCH = 200
deleted = 0
for i in range(0, len(stale_point_ids), DELETE_BATCH):
    batch_ids = stale_point_ids[i:i + DELETE_BATCH]
    client.delete(col_name, points_selector=PointIdsList(points=batch_ids))
    deleted += len(batch_ids)
    print(f"  Deleted {deleted}/{len(stale_point_ids)} stale points...")

# --- 4. Verify ---
info2 = client.get_collection(col_name)
print(f"\nAfter fix:")
print(f"  Qdrant points: {info2.points_count}")
print(f"  SQLite chunks: {len(valid_chunk_ids)}")
print(f"  Match: {'OK' if info2.points_count == len(valid_chunk_ids) else 'MISMATCH'}")
client.close()
print("\nDone. Restart the server and re-run the eval.")
