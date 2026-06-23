"""Search for specific content in stress_science chunks to find where answers live."""
import sqlite3, io

conn = sqlite3.connect("ckb/stress_science/data.db")
conn.row_factory = sqlite3.Row

out = io.StringIO()

def search(term, label):
    rows = conn.execute(
        "SELECT chunk_id, chunk_index, text_norm FROM chunk WHERE text_norm LIKE ? LIMIT 5",
        (f"%{term}%",)
    ).fetchall()
    out.write(f"\n--- {label}: searching for '{term}' ---\n")
    if not rows:
        out.write("  NOT FOUND in any chunk\n")
    for r in rows:
        t = r["text_norm"] or ""
        idx = t.find(term)
        snippet = t[max(0, idx-80):idx+200]
        out.write(f"  chunk={r['chunk_id']}  idx={r['chunk_index']}\n")
        out.write(f"  ...{snippet}...\n\n")

# Q10: patch size and output size
search("72 x 72", "Q10 patch size (ascii x)")
search("input patch", "Q10 input patch")
search("output density", "Q10 output density")

# Q11: Fc6/Fc7/Fc8 neurons
search("Fc6", "Q11 Fc6")
search("Fc7", "Q11 Fc7")
search("4096", "Q11 4096 neurons")
search("fully-connected", "Q11 fully-connected")

# Q12: TRANCOS dataset stats
search("TRANCOS", "Q12 TRANCOS")
search("1244", "Q12 1244 images")
search("vehicles", "Q12 vehicles count")

conn.close()

result = out.getvalue()
with open("scripts/search_results.txt", "w", encoding="utf-8") as f:
    f.write(result)
print("done")
