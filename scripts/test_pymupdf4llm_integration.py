"""Smoke tests for extract_tables_pymupdf4llm."""
import sys
sys.path.insert(0, "src")

from rag.ingest.parse_pdf import extract_tables_pymupdf4llm

PDF = "pdfs/scientific.pdf"
raw = open(PDF, "rb").read()

print("=== Test 1: Table count and structure ===")
tables = extract_tables_pymupdf4llm(raw, None, "2f98dc")
print(f"Tables found: {len(tables)}")
for t in tables:
    print(f"  {t.table_id}  page={t.page}  headers={t.headers}  rows={len(t.rows)}  conf={t.header_mapping_confidence}")

assert len(tables) > 0, "FAIL: no tables extracted"
print("PASS: tables extracted")

print()
print("=== Test 2: Method names present ===")
method_rows = []
for t in tables:
    for row in t.rows:
        if any(kw in c for c in row for kw in ("Hydra", "CCNN", "CNN")):
            method_rows.append((t.table_id, row))
            print(f"  METHOD ROW [{t.table_id}]: {row}")

assert method_rows, "FAIL: no method-name rows found (Hydra/CCNN missing)"
print("PASS: method names captured")

print()
print("=== Test 3: No empty-only tables ===")
for t in tables:
    all_empty = all(all(c == "" for c in row) for row in t.rows)
    assert not all_empty, f"FAIL: {t.table_id} is all-empty"
print("PASS: no empty-only tables")

print()
print("=== Test 4: table_id format ===")
for t in tables:
    assert t.table_id.startswith("tbl_2f98dc_"), f"FAIL: bad table_id {t.table_id}"
    assert t.page is not None and t.page >= 1, f"FAIL: bad page {t.page}"
print("PASS: table_id and page numbers correct")

print()
print("ALL TESTS PASSED")
