# Spec Patch: pymupdf4llm Table Extractor

## Context

pdfplumber's `extract_tables()` misses the leftmost column in academic PDF layouts —
specifically the method-name column in comparison tables. Confirmed on `scientific.pdf`:
`tbl_2f98dc_0003` has GAME 0/1/2 score columns but no method names. This causes Q12, Q14,
Q15 in the golden eval to return "not found" even though the data is in the PDF.

pymupdf4llm (already installed) correctly extracts full rows including method names.
Confirmed via `scripts/test_docling_tables.py`: Table 5 output includes
`| Hydra 2s | 333.73 | 425.26 |` — complete rows with method attribution.

---

## Scope

**Two files change:**

1. `src/rag/ingest/parse_pdf.py`
   - Add `extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix) -> list[TableStructure]`
   - Keep `extract_tables_pdfplumber()` in file (unused) — do not delete

2. `src/rag/ingest/rescue_pdf.py`
   - Update import: add `extract_tables_pymupdf4llm` alongside the existing
     `extract_tables_pdfplumber` import from `parse_pdf`
   - Replace all **4 call sites** of `extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)`
     with `extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)` — same arguments,
     same surrounding try/except structure

**Also change in `rescue_pdf.py`:** update the module-level docstring line that reads
`"- Table augmentation: pdfplumber table extraction (runs after viable step found)"`
to `"- Table augmentation: pymupdf4llm table extraction (runs after viable step found)"`.

**No changes to:** `table_handler.py`, `chunker.py`, `qdrant_store.py`, `ids.py`,
any model or schema file, `pipeline.py`.

---

## New Function Signature

```python
def extract_tables_pymupdf4llm(
    raw_bytes: bytes,
    config: CKBConfig,
    doc_id_suffix: str,
) -> List[TableStructure]:
```

Identical parameter list to `extract_tables_pdfplumber` — true drop-in at every call site.
`config` is accepted for interface parity; the current implementation does not read any
config key from it.

---

## Implementation Requirements

### Input handling
- At the top of the function body, add a lazy import: `import pymupdf4llm`.
  (`pymupdf4llm` is not currently imported anywhere in `parse_pdf.py`; placing the import
  inside the function body — with no wrapping `try/except` — ensures that an `ImportError`
  propagates naturally to the caller's `except Exception` block in `rescue_pdf.py`, which
  logs a warning and assigns `[]`.)
- Open the document in-memory: `doc = fitz.open(stream=raw_bytes, filetype="pdf")`.
  Do NOT write to a tempfile.
- Pass the `fitz.Document` to `pymupdf4llm.to_markdown(doc, page_chunks=True)`.
  `pymupdf4llm` 1.27.x wraps fitz and accepts a `fitz.Document` directly — confirmed for
  the installed version (`pymupdf4llm==1.27.2.3`).
- `page_chunks=True` returns a `list[dict]`, one dict per page.
- After `to_markdown()` returns and before processing page chunks, call `doc.close()`.
  (`fitz.Document` supports `doc.close()`; this matches the pattern in `parse_pdf_pymupdf()`
  at line 237. Do NOT use a `with` block — `fitz.open()` does not behave correctly as a
  context manager across all PyMuPDF versions; explicit `.close()` is the safe pattern.)

### Page chunk dict shape
Each dict has at minimum:
```python
{"text": "<markdown string for this page>", "metadata": {"page": <0-indexed int>}}
```
Page number in `TableStructure` is 1-indexed: `page = chunk["metadata"]["page"] + 1`.

### Markdown table parsing (per page)
For each page's markdown string:
1. Split into lines.
2. A table starts on the first line containing `|`.
3. Skip separator lines — split the line on `|`, strip each cell, drop empty-string tokens at both ends (same step as for headers), then check if **all remaining cells** match `^[-: ]+$`. A standard `|---|---|` row has boundary empty-strings that do not match the pattern, so the drop step is required before the regex check.
4. First non-separator `|` line → headers (split on `|`, strip each cell, drop empty string
   tokens at both ends produced by leading/trailing `|`).
5. Remaining non-separator `|` lines → data rows (same split and strip).
6. A table ends when a line with no `|` is encountered.
7. Multiple tables may appear on one page — treat each contiguous `|`-block as a separate
   table. Reset header/row collection at each new block.

### Filtering
- Drop tables where every cell in every row is empty after stripping.
- Drop tables with 0 data rows (header-only after separator removal).

### TableStructure fields

| Field | Value |
|---|---|
| `table_index` | 0-based integer, incremented per table **across the whole document** (not reset per page) |
| `table_id` | `f"tbl_{doc_id_suffix}_{table_index:04d}"` — same pattern as `extract_tables_pdfplumber` |
| `page` | 1-indexed page number |
| `caption` | `None` (pymupdf4llm does not extract captions) |
| `headers` | List of stripped strings from first non-separator row. If all headers are empty → `["Col_0", "Col_1", …]` |
| `rows` | List of lists of stripped strings |
| `header_mapping_confidence` | `1.0` if at least one header cell is non-empty; `0.4` if fell back to `Col_N` |
| `raw_html` | `None` (pymupdf4llm does not produce HTML) |

`table_index` and `table_id` use the same counter variable; increment it after each accepted
table regardless of which page it is on.

### Error handling
- Do NOT wrap the function body in `try/except`. Let exceptions propagate to the caller.
- This matches `extract_tables_pdfplumber`'s pattern exactly: rescue_pdf.py's 4 outer
  `except Exception` blocks are the error boundary — they log a warning and assign `[]`.
- The lazy `import pymupdf4llm` inside the function surfaces an `ImportError` as a plain
  exception, which the outer handler in rescue_pdf.py catches correctly.

### Call site replacement (rescue_pdf.py)
There are exactly 4 call sites in `rescue_pdf.py` (lines 95, 130, 196, 243 as of this
spec). All have the identical form:

```python
table_structures = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
```

Replace each with:

```python
table_structures = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
```

The surrounding try/except blocks and fallback-to-`[]` logic remain unchanged, **except** update each of the 4 warning log messages from `"pdfplumber table extraction failed: %s"` to `"table extraction failed: %s"` so they are not misleading when pymupdf4llm raises.

Update the import at the top of `rescue_pdf.py`: remove `extract_tables_pdfplumber` (it is unused in this file after all call sites are replaced — tests import it directly from `parse_pdf.py`, not via this module) and add `extract_tables_pymupdf4llm`:

```python
from .parse_pdf import (
    extract_tables_pymupdf4llm,
    ...
)
```

`extract_tables_pdfplumber` must be removed from this import; do not add a `noqa` comment or leave it as dead code.

---

## pyproject.toml
Add to dependencies:
```
"pymupdf4llm>=1.27,<2.0",
```
(Pin to `>=1.27,<2.0` to match the installed `1.27.2.3` and the confirmed API behaviour.
The upper bound guards against a future major-version API break in how `to_markdown()`
accepts a `fitz.Document`. `pymupdf4llm` is already present in
`requirements_frozen_20260427.txt`; this change makes it official in the project
dependency declaration.)

---

## Risks & Open Questions

1. **Table spanning pages**: if one visual table spans two pages, it becomes two
   `TableStructure` objects. Acceptable — same limitation as pdfplumber.

2. **Re-ingestion required**: after the code change, `scientific.pdf` must be re-ingested
   (delete source, re-add URL) to replace the broken table chunks in Qdrant.

---

## Test scope

All test changes below are in **`tests/test_cp09.py`**.

### Tests that are unaffected
These tests call `extract_tables_pdfplumber` directly; the function stays in the file and
its behaviour does not change:
- `test_extract_tables_pdfplumber` (line 388)
- `test_extract_and_chunk_tables` (line 822) — calls `extract_tables_pdfplumber` directly
  at line 826, then passes the result to the chunker; unaffected because pdfplumber is kept
- `test_empty_table_handling` (line 1160) — calls `extract_tables_pdfplumber` directly
  at line 1167; unaffected
- `test_table_extraction_parser_exception` (line 1179) — verifies that
  `extract_tables_pdfplumber` raises `pdfminer.PDFSyntaxError` on non-PDF bytes; the
  function still raises, so this test is unaffected

### Tests that will exercise the new extractor (required test updates listed below)
These tests call `pdf_rescue_ladder()` end-to-end; after the call site replacement they
will drive `extract_tables_pymupdf4llm` instead of `extract_tables_pdfplumber`:
- `test_pdf_rescue_ladder_with_tables` (line 650) — asserts
  `len(result.table_structures) >= 2`. The `pdf_with_tables` fixture is a ReportLab PDF
  with two graphical grid-bordered tables (not ASCII art). PyMuPDF's `find_tables()`
  should detect bordered ReportLab tables; this is unconfirmed on the fixture itself —
  only `scientific.pdf` was tested via `scripts/test_docling_tables.py`. **After
  implementing, run this test first.** If it fails (`table_structures` is empty), add a
  direct unit test for `extract_tables_pymupdf4llm` with the fixture and investigate
  whether the ReportLab grid lines are detectable. **Update the docstring** at line 651
  from `"""Test PDF rescue ladder populates table_structures from pdfplumber."""` to
  `"""Test PDF rescue ladder populates table_structures via table extractor."""`.
- `test_table_augmentation_when_step2_wins` (line 1730) — asserts `>= 1` table; holds.
  **Fix stale step assertion** (written for pre-PQ-01 ordering): change
  `result.step_succeeded == 2` → `result.step_succeeded == 1`. In the current ordering
  (PyMuPDF=1, pdfplumber=2, Unstructured=3), patching `parse_pdf_unstructured` makes step 3
  fail; PyMuPDF (step 1) wins. `parser_used == "pymupdf"` is already correct.
  **Fix stale function name**: rename to `test_table_augmentation_when_step1_wins`.
  **Fix stale docstrings**: outer docstring → `"""Table augmentation runs even when step 1 (PyMuPDF) wins."""`;
  inner docstring → `"""Patch Unstructured (step 3) to fail; PyMuPDF (step 1) wins normally."""`.
  **Fix stale inline assertion message** (line 1751): change
  `f"Step 1 forced to fail — expected step 2 (PyMuPDF), got {result.step_succeeded}"` →
  `f"Unstructured (step 3) patched to fail — expected step 1 (PyMuPDF) to win, got {result.step_succeeded}"`.
- `test_table_augmentation_when_step3_wins` (line 1762) — asserts `>= 1` table; holds.
  **Fix stale step assertion**: change `result.step_succeeded == 3` →
  `result.step_succeeded == 2`. Patching both `parse_pdf_pymupdf` (step 1) and
  `parse_pdf_unstructured` (step 3) leaves pdfplumber text (step 2) as the only viable step.
  `parser_used == "pdfplumber"` is already correct.
  **Fix stale function name**: rename to `test_table_augmentation_when_step2_wins`.
  **Fix stale docstrings**: outer docstring → `"""Table augmentation runs even when step 2 (pdfplumber text) wins."""`;
  inner docstring → `"""Patch PyMuPDF (step 1) and Unstructured (step 3) to fail; pdfplumber text (step 2) wins."""`.
  **Fix stale inline assertion message** (line 1785): change
  `f"Steps 1+2 forced to fail — expected step 3 (pdfplumber), got {result.step_succeeded}"` →
  `f"Steps 1+3 patched to fail — expected step 2 (pdfplumber text) to win, got {result.step_succeeded}"`.

### Additional stale test from PQ-01 step reorder (also required)

`test_pdf_rescue_ladder_step1_success` (line 629-647) was written when Unstructured was Step
1. Under the PQ-01 ordering (PyMuPDF=1, pdfplumber=2, Unstructured=3), PyMuPDF succeeds
first on the `simple_text_pdf` fixture (8 paragraphs, easily >1000 chars), so this test's
`parser_used == "unstructured_pdf"` assertion is wrong and the test fails.

Required changes:
- Line 630 docstring: change `"""Test PDF rescue ladder succeeds at step 1 with mocked
  Unstructured."""` → `"""Test PDF rescue ladder succeeds at step 1 (PyMuPDF)."""`
- Line 631: remove the `_make_mock_partition_module()` call — PyMuPDF runs without any mocking
  and Unstructured is never reached, so the mock is both wrong and unnecessary
- Line 643 assert message: change `"Should succeed at step 1 (unstructured)"` →
  `"Should succeed at step 1 (pymupdf)"`
- Line 644: change `assert result.parser_used == "unstructured_pdf"` →
  `assert result.parser_used == "pymupdf"`

`step_succeeded == 1` (line 643) is already correct — PyMuPDF is Step 1, no change needed.

All of the following must be applied as part of this patch: docstring at line 651; both
`step_succeeded` assertions; both function renames; all four docstring updates; both inline
assertion f-string message updates; all four changes to `test_pdf_rescue_ladder_step1_success`.

---

## Verification Steps

1. Run `python scripts/test_docling_tables.py` — confirm method names appear in pymupdf4llm
   output.
2. Re-ingest `scientific.pdf`.
3. Run `SELECT text_norm FROM chunks WHERE chunk_type='table_row' AND doc_id LIKE '%2f98dc%'`
   in SQLite — rows must contain method names (e.g. `Method: Hydra 2s`).
4. Re-run golden eval — expect Q14 and Q12/Q15 to flip from "not found" to correct.
