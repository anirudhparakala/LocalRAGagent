"""Show what chunks Q10-Q13 are retrieving for stress_science."""
import sqlite3, json
from pathlib import Path

db = Path("ckb/stress_science/data.db")
conn = sqlite3.connect(db)
conn.row_factory = sqlite3.Row

# Inspect schema first
cols = [r[1] for r in conn.execute("PRAGMA table_info(chunk)").fetchall()]
print("chunk columns:", cols)

TARGET_CHUNKS = [
    ("Q10", "chk_d3c01c138dc1_001_0007"),
    ("Q11", "chk_d3c01c138dc1_001_0010"),
    ("Q12", "chk_d3c01c138dc1_001_0013"),
    ("Q10+1", "chk_d3c01c138dc1_001_0008"),
    ("Q10+2", "chk_d3c01c138dc1_001_0009"),
    ("Q11+1", "chk_d3c01c138dc1_001_0011"),
    ("Q11+2", "chk_d3c01c138dc1_001_0012"),
]

for label, cid in TARGET_CHUNKS:
    row = conn.execute("SELECT * FROM chunk WHERE chunk_id=?", (cid,)).fetchone()
    if not row:
        print(f"\n  {label} {cid}: NOT FOUND IN DB")
        continue
    d = dict(row)
    text = d.get("text_norm") or d.get("text_raw", "")
    print(f"\n{'='*60}")
    print(f"{label}  idx={d.get('chunk_index')}  tokens≈{d.get('token_estimate')}")
    print(f"TEXT ({len(text)} chars):\n{text[:800]}")
    if len(text) > 800:
        print(f"  ... [{len(text)-800} more chars]")

conn.close()
