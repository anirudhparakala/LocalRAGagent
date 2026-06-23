"""Diagnostic: compare pdfplumber vs pymupdf4llm across all corpus PDFs.

Shows exactly what each extractor produces per PDF so we can make
informed decisions about dispatcher logic — not just pass specific tests.

Run:
    python scripts/diagnose_table_extractors.py
"""

import sys
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag.config import load_ckb_config
from rag.ingest.parse_pdf import (
    extract_tables_pdfplumber,
    extract_tables_pymupdf4llm,
)

PDFS = [
    ("scientific.pdf", "sci01"),
    ("Informe-AI-Now.pdf", "ain01"),
    ("government-in-the-sunshine-manual.pdf", "gov01"),
    ("law-enforcement-guide.pdf", "law01"),
]

PDFS_DIR = Path(__file__).parent.parent / "pdfs"
_NUMERIC = re.compile(r"^[\d.,% \-\+]+$")


def col_summary(tables):
    if not tables:
        return "  (no tables)"
    lines = []
    col_counts = [len(t.headers) for t in tables]
    lines.append(f"  total tables : {len(tables)}")
    lines.append(f"  col counts   : min={min(col_counts)} max={max(col_counts)} "
                 f"avg={sum(col_counts)/len(col_counts):.1f}")

    single = sum(1 for c in col_counts if c == 1)
    if single:
        lines.append(f"  single-col   : {single} ({single*100//len(tables)}%)")

    for i, t in enumerate(tables[:8]):  # show first 8 tables max
        first_col_vals = [row[0] if row else "" for row in t.rows[:3]]
        first_col_numeric = all(
            _NUMERIC.match(v.strip()) for v in first_col_vals if v.strip()
        )
        flag = " [!first-col-numeric]" if first_col_numeric and t.rows else ""
        lines.append(
            f"  [{i}] cols={len(t.headers)} rows={len(t.rows)} "
            f"headers={t.headers[:4]}{flag}"
        )
        if t.rows:
            lines.append(f"       sample_row[0]={t.rows[0][:4]}")

    if len(tables) > 8:
        lines.append(f"  ... (+{len(tables)-8} more tables)")
    return "\n".join(lines)


def first_col_all_numeric(tables):
    """True if every non-empty first-column cell across all tables is numeric."""
    found_any = False
    for t in tables:
        for row in t.rows:
            if not row:
                continue
            cell = row[0].strip() if row[0] else ""
            if not cell:
                continue
            found_any = True
            if not _NUMERIC.match(cell):
                return False
    return found_any


config = load_ckb_config()

for pdf_name, suffix in PDFS:
    pdf_path = PDFS_DIR / pdf_name
    if not pdf_path.exists():
        print(f"\n{'='*60}")
        print(f"SKIP: {pdf_name} not found")
        continue

    raw = pdf_path.read_bytes()

    print(f"\n{'='*60}")
    print(f"PDF: {pdf_name}")
    print(f"{'='*60}")

    # pdfplumber
    print("\n--- pdfplumber ---")
    try:
        pp_tables = extract_tables_pdfplumber(raw, config, suffix)
        print(col_summary(pp_tables))
        print(f"  first-col-all-numeric: {first_col_all_numeric(pp_tables)}")

        # After single-col filter (simulating the proposed guard)
        filtered = [t for t in pp_tables if len(t.headers) >= 2]
        print(f"  after len(headers)>=2 filter: {len(filtered)} tables remain")
    except Exception as e:
        print(f"  ERROR: {e}")
        pp_tables = []
        filtered = []

    # pymupdf4llm
    print("\n--- pymupdf4llm ---")
    try:
        mu_tables = extract_tables_pymupdf4llm(raw, config, suffix)
        print(col_summary(mu_tables))
        print(f"  first-col-all-numeric: {first_col_all_numeric(mu_tables)}")
    except Exception as e:
        print(f"  ERROR: {e}")
        mu_tables = []

    # Decision simulation
    print("\n--- dispatcher decision (current) ---")
    if pp_tables:
        print(f"  uses pdfplumber ({len(pp_tables)} tables)")
    else:
        print(f"  falls back to pymupdf4llm ({len(mu_tables)} tables)")

    print("\n--- dispatcher decision (proposed: single-col guard + numeric heuristic) ---")
    if filtered:
        if first_col_all_numeric(filtered):
            if mu_tables and max(len(t.headers) for t in mu_tables) > max(len(t.headers) for t in filtered):
                print(f"  heuristic fires → uses pymupdf4llm ({len(mu_tables)} tables)")
            else:
                print(f"  heuristic fires but pymupdf4llm not better → keeps pdfplumber ({len(filtered)} tables)")
        else:
            print(f"  keeps pdfplumber ({len(filtered)} tables, identity col present)")
    else:
        if mu_tables:
            print(f"  pdfplumber empty after filter → falls back to pymupdf4llm ({len(mu_tables)} tables)")
        else:
            print("  both empty → []")
