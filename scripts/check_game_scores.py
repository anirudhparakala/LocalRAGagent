import sys
sys.path.insert(0, "src")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
from rag.config import load_ckb_config
from rag.ingest.parse_pdf import extract_tables_pymupdf4llm, extract_tables_pdfplumber

GAME_SCORES = {"13.76", "10.99", "17.77", "12.49", "11.41", "12.92"}

raw = (Path("pdfs") / "scientific.pdf").read_bytes()
config = load_ckb_config()

print("=== pymupdf4llm ===")
tables = extract_tables_pymupdf4llm(raw, config, "sci01")
print(f"Total tables: {len(tables)}")
for i, t in enumerate(tables):
    all_cells = [c for row in t.rows for c in row]
    found = [v for v in GAME_SCORES if any(v in c for c in all_cells)]
    print(f"[{i}] cols={len(t.headers)} rows={len(t.rows)} headers={t.headers}")
    print(f"     game_scores_present={found if found else 'NONE'}")
    if found:
        for row in t.rows:
            if any(v in c for c in row for v in GAME_SCORES):
                print(f"     matched row: {row}")

print()
print("=== pdfplumber ===")
tables2 = extract_tables_pdfplumber(raw, config, "sci01")
print(f"Total tables: {len(tables2)}")
for i, t in enumerate(tables2):
    all_cells = [c for row in t.rows for c in row]
    found = [v for v in GAME_SCORES if any(v in c for c in all_cells)]
    print(f"[{i}] cols={len(t.headers)} rows={len(t.rows)} headers={t.headers}")
    print(f"     game_scores_present={found if found else 'NONE'}")
