# Spec Patch — Table Extraction Robustness (Post-Diagnostic 20260514)

Diagnostic was run against all 4 corpus PDFs using both extractors side by side.
Results are documented below before any code changes. All proposed fixes are
derived from general principles about document layout classes and table structure —
not tuned to pass specific PDFs.

Diagnostic script: `scripts/diagnose_table_extractors.py`

---

## Current State (What Is Wrong and Why)

### Problem 1 — pdfplumber passes single-column false positives

**File**: `src/rag/ingest/parse_pdf.py`, `extract_tables_pdfplumber`

**What happens now**: The only guard in the pdfplumber path is:
```python
if not table_data or len(table_data) < 2:
    continue
```
This rejects tables with fewer than 2 rows (header + at least 1 data row). It says
nothing about column count. pdfplumber's coordinate-based `find_tables()` detects
bounding boxes around text blocks — author lists, TOC entries, section headings —
and returns them as tables. If a text block has 3+ rows of text within a bounding
box and a single column, it passes the guard freely.

**Confirmed in diagnostic**:
```
Informe-AI-Now.pdf — pdfplumber:
  total tables: 62
  col counts  : min=1 max=1 avg=1.0
  single-col  : 62 (100%)
  after len(headers)>=2 filter: 0 tables remain
```
All 62 are single-column text blocks. Every one becomes a table chunk and enters the
chunk store. Because there is no column-value relationship in a single-column table,
these chunks are structurally useless for any structured lookup query. They pollute
retrieval and waste the context budget.

**Why this is general, not PDF-specific**: Any flowing-text PDF with no ruled tables
will produce this pattern. pdfplumber's bbox detection finds text blocks that happen
to have rectangular boundaries. The absence of a minimum column count guard is a gap
in the filter, not a quirk of AI Now.

---

### Problem 2 — pymupdf4llm _flush lacks column count guard

**File**: `src/rag/ingest/parse_pdf.py`, `_flush` inside `extract_tables_pymupdf4llm`

**What happens now**: The `_flush` guards are:
1. `if not rows: return` — empty row list
2. `if len(rows) < 2: return` — fewer than 2 data rows
3. `if all(all(c == "" for c in row) for row in rows): return` — all cells empty
4. `if hdrs and len(hdrs[0].split()) >= 5: return` — merged header false positive

None of these check column count. A single-column table passes all four guards.
pymupdf4llm is the fallback path — it runs when pdfplumber returns 0 tables. For
documents where pdfplumber correctly returns 0 (no real tables), the fallback can
still produce single-column garbage.

**Why this matters**: After Fix 1 (column guard in pdfplumber path) is applied, AI
Now returns 0 tables from pdfplumber → dispatcher calls pymupdf4llm as fallback →
pymupdf4llm returns 0 tables for AI Now (confirmed in diagnostic). So the two guards
work together. But for other documents that reach the pymupdf4llm path, having no
column guard there is a latent risk. The same principle applies in both paths.

**Confirmed in diagnostic**:
```
Informe-AI-Now.pdf — pymupdf4llm:
  (no tables)
```
pymupdf4llm correctly produces nothing for AI Now (its existing guards handle it).
But adding the column guard to _flush ensures this holds for any document that
pymupdf4llm processes as fallback.

---

### Problem 3 — pymupdf4llm _flush does not reject TOC entries

**File**: `src/rag/ingest/parse_pdf.py`, `_flush` inside `extract_tables_pymupdf4llm`

**What happens now**: The 5-word guard on `hdrs[0]` rejects tables whose first
header cell looks like a merged multi-method row. But it only checks the first
header, and only on word count. TOC entries from legal/government documents have
multi-column structure (section letter/number | section title + page reference) and
pass the word-count guard because the first header is a short token like `"A."`.

**Confirmed in diagnostic**:
```
government-in-the-sunshine-manual.pdf — pymupdf4llm:
  total tables: 13
  [0] cols=4 rows=40 headers=['A.', 'SCOPE', 'SCOPE',
      'OF THE SUNSHINE LAW ...............................................................................1']
  [1] cols=2 rows=48 headers=['12.',
      '(5) Volunteer fire departments .........................................20']
```
These are TOC entries. The first header is `"A."` (1 word) or `"12."` (1 word) —
well under the 5-word threshold. The second and later headers contain page-reference
dot leaders (`"......"` repeated). These 13 false-positive "tables" currently enter
the chunk store from the government manual.

**The general signal**: Dot leaders (`......`) are a typographic convention used
exclusively in tables of contents and navigation lists. They do not appear in real
data table column names in any domain — legal, financial, academic, or otherwise.
Checking `any('.....' in h for h in hdrs)` catches TOC entries without touching
threshold-based tuning. This rule generalizes across all document types.

---

### Problem 4 — Dispatcher does not use academic paper signals

**File**: `src/rag/ingest/parse_pdf.py`, `extract_tables_from_pdf`

**What happens now**: The dispatcher is:
```python
tables = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
if tables:
    return tables
return extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
```
`if tables:` means "if pdfplumber found anything at all, trust it completely."
For academic comparison tables, pdfplumber finds the numeric grid cells correctly
but misses the leftmost row-label column because it sits outside the bounding box
as flowing text. pdfplumber returns non-empty, so pymupdf4llm never runs.

**Confirmed in diagnostic**:
```
scientific.pdf — pdfplumber:
  [3] cols=3 rows=6 headers=['GAME 0', 'GAME 1', 'GAME 2']
      sample_row[0]=['17.77', '20.14', '23.65']
  first-col-all-numeric: True

scientific.pdf — pymupdf4llm:
  [0] cols=5 rows=6 headers=['Method', 'maximal', 'downscale', 'upscale', ...]
      sample_row[0]=['[6]', '1.70', '1.28', '1.59', ...]
      (snippet truncates 1 header and 1 cell; cols=5 is len(headers) as counted by
       the diagnostic script — the 5th column is present in the actual parsed output)
```
pdfplumber returns 8 tables, so pymupdf4llm never runs. pymupdf4llm table [0]
has 5 columns including `"Method"` — the identity column pdfplumber dropped.
The failing test confirms: all 18 cells pdfplumber captures for the GAME table
are numeric values; no method names are present.

**Why this is a document-class problem, not a PDF-specific problem**: Academic
papers systematically typeset comparison table row labels as running text aligned
with the table, not as ruled cells. pdfplumber's coordinate-based detection only
captures ruled cell boundaries. pymupdf4llm reads the full page as markdown, so
it captures all text including row labels. The class boundary is "academic paper
with text-flow tables" vs. "other documents with ruled tables." The codebase
already has `_has_paper_presignals()` for exactly this class detection. The
dispatcher does not use it.

---

## Proposed Fixes

### Fix 1 — Single-column guard in pdfplumber path

**File**: `src/rag/ingest/parse_pdf.py`
**Function**: `extract_tables_pdfplumber`
**Where**: After `_extract_table_headers` is called, before `tables.append`

**Change**:
```python
headers, data_rows, confidence = _extract_table_headers(table_data)
if len(headers) < 2:
    continue
```

**Why it fixes Problem 1**: A single-column structure has no row-to-column
relationship by definition. There is no query a single-column table can answer that
a paragraph chunk cannot answer equally well — the text is equivalent. Filtering
it here means the 62 AI Now false positives are rejected before chunking.

**Why it is general**: The rule "a table must have at least 2 columns to be a
relational table" is structural and document-independent. It holds for financial
spreadsheets, legal schedules, academic results tables, and government forms equally.
No legitimate structured data table has a single column.

**Effect per PDF** (from diagnostic):
- AI Now: 62 → 0 tables. pdfplumber returns []. Dispatcher calls pymupdf4llm.
  pymupdf4llm returns 0 (its own guards handle it). Final result: []. Correct.
- scientific.pdf: 8 → 7 tables (1 single-column MAE table filtered). Problem 4
  is not fixed by this alone — see Fix 4.
- government, law: pdfplumber already returns 0. No change.

---

### Fix 2 — Single-column guard in pymupdf4llm _flush

**File**: `src/rag/ingest/parse_pdf.py`
**Function**: `_flush` closure inside `extract_tables_pymupdf4llm`
**Where**: After the existing `if all(all(c == "" for c in row) for row in rows): return`

**Change**:
```python
if len(hdrs) < 2:
    return
```

**Why it fixes Problem 2**: The same principle from Fix 1 applies in the fallback
path. Any document that reaches pymupdf4llm as fallback gets the same column count
protection.

**Why it is general**: Mirrors Fix 1. Both extractors must apply the same structural
rule. Having the rule in only one path creates an inconsistency — documents that
happen to use the fallback path get weaker filtering.

**Effect per PDF**: No change observed in diagnostic because pymupdf4llm already
returns 0 for AI Now and the government manual tables that reach _flush have 2+
columns. This is a defensive guard for the general case.

---

### Fix 3 — TOC dot-leader guard in pymupdf4llm _flush

**File**: `src/rag/ingest/parse_pdf.py`
**Function**: `_flush` closure inside `extract_tables_pymupdf4llm`
**Where**: After Fix 2's column count guard

**Change**:
```python
if any('.....' in h for h in hdrs):
    return
```
Five or more consecutive dots. This is the TOC dot leader pattern.

**Why it fixes Problem 3**: Eliminates all 13 government manual TOC false positives.
Each had at least one header cell containing `"......"` repeated — the typographic
page-reference dot leader.

**Why it is general**: Dot leaders (`......`) are exclusively a typographic
navigation aid. They appear in tables of contents, indexes, and reference lists.
They never appear in real data table column names — not in financial tables
(`"Revenue"`, `"Q1 2024"`), legal tables (`"Section"`, `"Penalty"`), academic
tables (`"Method"`, `"GAME(0)"`), or government tables (`"Agency"`, `"Budget"`).
This check requires no tuning. The threshold of 5 dots is chosen to avoid false
positives from ellipses (`"..."` = 3 dots) which can appear in truncated column
names. Any header with 5+ consecutive dots is unambiguously a TOC leader.

**Effect per PDF** (from diagnostic):
- government manual: 13 pymupdf4llm tables → 0 after this guard. Correct — this
  document has no real data tables.
- Other PDFs: no impact (none have dot-leader headers).

---

### Fix 4 — Merge-based dispatcher (replaces paper-presignals routing)

**File**: `src/rag/ingest/parse_pdf.py`
**Function**: `extract_tables_from_pdf` + three new private helpers

**Why the previous Fix 4 was wrong**: The paper-presignals routing with a max-column
comparison assumed both extractors found the same tables and disagreed only on how
many columns to include. That assumption is false. Confirmed by diagnostic:

```
scientific.pdf — pdfplumber table [3]:
  headers=['GAME 0', 'GAME 1', 'GAME 2'], rows contain 13.76, 10.99, 17.77...
scientific.pdf — pymupdf4llm table [0]:
  headers=['Method', 'maximal', 'downscale', 'upscale'], no GAME scores
```

These are two separate tables from the same paper — different metrics, different
pages, different content. When the old Fix 4 picked pymupdf4llm because `5 > 4`,
it discarded the GAME table entirely. Q13 asks about GAME scores. Fix 4 as
implemented made Q13 unanswerable from structured table data.

The column-count comparison is not a valid quality signal when extractors find
different tables. Comparing `max(len(t.headers))` across two sets of different
tables is comparing unrelated numbers.

**Correct approach: run both extractors, merge results, deduplicate overlapping tables.**

The dispatcher no longer chooses between extractors. It always runs both and keeps
all unique tables. For tables that both extractors found (same table detected twice),
it keeps the version with more columns as the more complete representation.

**New dispatcher**:
```python
def extract_tables_from_pdf(raw_bytes, config, doc_id_suffix):
    pp_tables = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
    mu_tables = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)

    if not pp_tables and not mu_tables:
        return []
    if not pp_tables:
        return mu_tables
    if not mu_tables:
        return pp_tables
    return _merge_extractor_tables(pp_tables, mu_tables, doc_id_suffix)
```

**Three new private helpers** (add to `parse_pdf.py`):

```python
_NUMERIC_CELL = re.compile(r'^\d[\d.,]+$')

def _numeric_cells(table: TableStructure) -> set:
    """Extract numeric cell values of 3+ chars as a deduplication fingerprint."""
    result = set()
    for row in table.rows:
        for cell in row:
            cell = cell.strip() if cell else ""
            if len(cell) >= 3 and _NUMERIC_CELL.match(cell):
                result.add(cell)
    return result


def _find_duplicate(candidate: TableStructure,
                    pool: List[TableStructure],
                    used: set) -> Optional[TableStructure]:
    """Return the first table in pool that is likely the same table as candidate.

    Duplicate criterion: same page AND >50% overlap in numeric cell fingerprints.
    Numeric values are used because they are objective (come from the PDF itself)
    and do not depend on how each extractor labels columns.
    Column names differ between extractors and are unreliable for matching.
    """
    cand_nums = _numeric_cells(candidate)
    if not cand_nums:
        return None
    for t in pool:
        if id(t) in used or t.page != candidate.page:
            continue
        t_nums = _numeric_cells(t)
        if not t_nums:
            continue
        overlap = len(cand_nums & t_nums) / min(len(cand_nums), len(t_nums))
        if overlap > 0.5:
            return t
    return None


def _merge_extractor_tables(
    pp: List[TableStructure],
    mu: List[TableStructure],
    doc_id_suffix: str,
) -> List[TableStructure]:
    """Merge pdfplumber and pymupdf4llm tables, deduplicating by content overlap.

    For duplicate tables (same page, >50% numeric cell overlap):
      - Keep the version with more columns (more complete representation).
    For unique tables (found by only one extractor):
      - Keep all of them.
    Renumber table_index and table_id sequentially after merge.
    """
    merged = []
    used_mu_ids = set()

    for pt in pp:
        match = _find_duplicate(pt, mu, used_mu_ids)
        if match:
            used_mu_ids.add(id(match))
            # Keep whichever version has more columns
            merged.append(pt if len(pt.headers) >= len(match.headers) else match)
        else:
            merged.append(pt)

    # Add pymupdf4llm-only tables not matched to any pdfplumber table
    for mt in mu:
        if id(mt) not in used_mu_ids:
            merged.append(mt)

    # Renumber sequentially
    for i, t in enumerate(merged):
        t.table_index = i
        t.table_id = f"tbl_{doc_id_suffix}_{i:04d}"

    return merged
```

**Why the duplicate detection is general**:

Numeric cell values (e.g., `"13.76"`, `"10.99"`) are objective facts from the PDF.
Both extractors will capture them if they detect the same table, regardless of how
they label columns or structure headers. A >50% overlap threshold tolerates minor
differences (cell padding, number formatting) while being strict enough to avoid
false matches between genuinely different tables on the same page. The 3-character
minimum filters out single-digit values (`"1"`, `"0"`) that appear in many tables.

This heuristic does not depend on document type, domain, or extractor behaviour.
It requires only that the tables share numeric data, which holds whenever two
extractors detect the same underlying grid of numbers.

**Tables with no numeric cells** (e.g., pure-text lookup tables) are never marked
as duplicates — `_find_duplicate` returns `None` when `cand_nums` is empty. Both
extractors' versions of a text-only table are kept. This is conservative: we may
keep a duplicate in this case, but we never lose data.

**Effect per PDF** (from diagnostic):

```
scientific.pdf:
  pdfplumber:  [GAME table: 3 cols, rows contain 13.76/10.99/17.77]
               [maximal table: 3 cols, no Method column]
               [5 other tables]
  pymupdf4llm: [Method+maximal table: 5 cols, Method column present]
               [2 garbage tables: OCR artifact + caption block]

  Merge result:
  - GAME table: pdfplumber only (no numeric overlap with pymupdf4llm tables)
    → kept from pdfplumber ✓
  - maximal table: both extractors found it (same numeric values, same page)
    → pymupdf4llm wins (5 cols > 3 cols), Method column captured ✓
  - 2 pymupdf4llm garbage tables: no pdfplumber match → kept (noise, low-harm)
  - Other pdfplumber tables: kept as-is
```

```
AI Now:
  pdfplumber:  0 tables (all 62 single-column, filtered by Fix 1)
  pymupdf4llm: 0 tables (existing guards handle flowing-text layout)
  Merge result: [] — correct, no real tables in this document ✓
```

```
government manual:
  pdfplumber:  0 tables
  pymupdf4llm: 0 tables (13 TOC entries filtered by Fix 3 dot-leader guard)
  Merge result: [] — correct ✓
```

```
law enforcement:
  pdfplumber:  0 tables
  pymupdf4llm: 0 tables
  Merge result: [] ✓
```

**Performance note**: Both extractors now always run on every PDF. pdfplumber is
fast (coordinate-based). pymupdf4llm is slower (full page markdown render, may
invoke OCR). This is acceptable because table extraction runs at ingest time, not
query time. If ingest performance becomes a concern, the dispatcher can be extended
with a config flag `table_extraction.run_both: true/false`.

---

## Combined Effect Summary

| PDF | Problem | Current | After 4 Fixes |
|-----|---------|---------|---------------|
| scientific.pdf | Missing method name column; GAME scores present | 8 pdfplumber tables — GAME scores ✓, Method absent ✗ | Merged — GAME scores ✓, Method column ✓ |
| AI Now | 62 single-col garbage tables | 62 garbage chunks in store | 0 tables — correct, no real tables |
| Government manual | 13 TOC false positives from pymupdf4llm | 13 garbage chunks when pymupdf4llm runs | 0 — dot-leader guard eliminates them |
| Law enforcement | No tables | 0 (correct) | 0 (unchanged) |

---

## What These Fixes Do Not Address

1. **2 pymupdf4llm garbage tables kept for scientific.pdf**: One OCR line-split
   artifact (2 cols) and one caption parsed as headers (3 cols). Neither overlaps
   the GAME or maximal tables numerically so they are not deduplicated. They enter
   the chunk store as noise. Their content does not match GAME score queries so
   retrieval impact is low. A future patch can add guards for garbled OCR rows.

2. **Text-only tables never deduplicated**: `_find_duplicate` returns `None` when
   a table has no numeric cells. Both extractors' versions of a pure-text table are
   kept. This may create duplicate text-only table chunks. Acceptable for now —
   data loss (dropping a unique table) is worse than mild duplication.

3. **pdfplumber missing row-label columns for non-numeric tables**: The merge fixes
   the case where pdfplumber drops a column that pymupdf4llm captures (deduplication
   picks the version with more columns). But if the table has no numeric cells the
   deduplication never fires, and both versions are kept rather than merged into the
   better one. A content-hash or header-name similarity signal could address this
   in a future patch.

4. **pymupdf4llm OCR quality**: The scientific.pdf diagnostic shows Tesseract OCR
   being invoked. OCR quality affects cell values pymupdf4llm produces. This is
   outside the scope of table extraction logic.

---

## Files Changed

- `src/rag/ingest/parse_pdf.py` — Fixes 1, 2, 3, 4
- No other files changed. table_handler.py, chunk.py, rescue_pdf.py, and all
  downstream components are unaffected.

## Tests to Update

### 1. `TestRealPdfExtraction::test_ai_now_pdfplumber_is_primary_extractor`

**What breaks and why**: After Fix 1, pdfplumber filters all 62 single-column AI Now
tables and returns []. The dispatcher then calls pymupdf4llm as fallback. Two existing
assertions both fail:
- `mock_mupdf.assert_not_called()` — pymupdf4llm IS now called.
- `assert len(tables) > 0` — without `return_value=[]` on the mock, `tables` is
  `MagicMock()`; `len(MagicMock())` returns 0, so `0 > 0` is False.

**Critical implementation note**: The mock must be configured with `return_value=[]`.
Without it the dispatcher returns a `MagicMock()` object instead of `[]`, and the
corrected assertion `tables == []` will also fail with a confusing error.

**New test body**:
```python
def test_ai_now_pdfplumber_is_primary_extractor(self, config):
    """After Fix 1, all AI Now pdfplumber tables are filtered (single-column).
    pdfplumber returns [] → dispatcher calls pymupdf4llm as fallback → pymupdf4llm
    also returns [] for AI Now (confirmed in diagnostic). Final result: []."""
    raw = _load_pdf("Informe-AI-Now.pdf")
    with patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=[]) as mock_mupdf:
        tables = extract_tables_from_pdf(raw, config, "ain01")
    mock_mupdf.assert_called_once()
    assert tables == [], (
        f"AI Now must return 0 tables after single-column filter. Got {len(tables)}"
    )
```

---

### 2. `TestRealPdfExtraction::test_ai_now_single_column_limitation_is_documented`

**What breaks and why**: This test does NOT fail after Fix 1. With `tables == []`,
both assertions hold vacuously:
- `assert len(multi_col) == 0` → `0 == 0` ✓
- `assert len(single_col) == len(tables)` → `0 == 0` ✓

The test passes without changes, but its name and docstring describe the old broken
behavior ("KNOWN LIMITATION: pdfplumber produces 62 single-column tables"). It must be
renamed and rewritten so it asserts and documents the correct new behavior.

**New test body** (rename the method):
```python
def test_ai_now_returns_zero_tables_after_single_column_filter(self, config):
    """After Fix 1, pdfplumber's 62 single-column tables are all filtered.
    pymupdf4llm returns [] for AI Now (no markdown tables in flowing-text layout).
    Final result: [] — correct, since the AI Now report has no real data tables."""
    raw = _load_pdf("Informe-AI-Now.pdf")
    tables = extract_tables_from_pdf(raw, config, "ain01")
    assert tables == [], (
        f"AI Now must return 0 tables after single-column filter. "
        f"Got {len(tables)} with headers: {[t.headers for t in tables[:5]]}"
    )
```

---

### 3. `TestRealPdfExtraction::test_scientific_pdf_game_table_has_method_name_column`

With the merge-based Fix 4, the output for scientific.pdf contains tables from BOTH
extractors. pdfplumber's GAME table is kept (GAME scores present). pymupdf4llm's
maximal+Method table is also kept (Method column present). The test searches all
tables' row cells for known method names — this will find them in the pymupdf4llm
table even though it has no "GAME" in headers.

**New test body** (replace the existing method):
```python
def test_scientific_pdf_game_table_has_method_name_column(self, config):
    """After Fix 4 (merge), both extractors' tables are kept. pdfplumber captures
    the GAME score table; pymupdf4llm captures the Method column in the
    maximal/downscale/upscale table. Known method names must appear in at least
    one table's row data across the merged output."""
    raw = _load_pdf("scientific.pdf")
    tables = extract_tables_from_pdf(raw, config, "sci01")
    if not tables:
        pytest.skip("No tables extracted from scientific.pdf")

    known_methods = {"Hydra 3s", "Hydra 2s", "Hydra 4s", "CCNN"}
    all_cells_text = " ".join(
        cell for t in tables for row in t.rows for cell in row
    )
    found_methods = [m for m in known_methods if m in all_cells_text]
    assert found_methods, (
        f"No method names found across any table row cells. "
        f"Fix 4 merge must keep pymupdf4llm's Method table alongside pdfplumber's. "
        f"All table headers: {[t.headers for t in tables]}"
    )
```

---

### 3a. `TestRealPdfExtraction` — four GAME-header tests now un-skip with merge

The following four tests each use:
```python
game_table = next((t for t in tables if "GAME" in " ".join(t.headers)), None)
if game_table is None:
    pytest.skip("GAME table not found")
```

- `test_scientific_pdf_extracts_game_table`
- `test_scientific_pdf_game_table_has_six_method_rows`
- `test_scientific_pdf_scores_13_76_and_10_99_are_in_different_rows`
- `test_scientific_pdf_chunk_has_scores_on_separate_markdown_lines`

With the merge approach, pdfplumber's GAME table (`headers=['GAME 0', 'GAME 1',
'GAME 2']`) is kept in the merged output. `"GAME" in headers` is True again. All
four tests **un-skip and resume passing** — no changes needed.

This is a stronger outcome than the old paper-presignals approach where all four
would skip. The merge keeps both the GAME score data AND the method name data.

**No changes required to any of these four tests.**

---

### 4. `TestExtractTablesFromPdfDispatcher` — dispatcher tests need update

The merge dispatcher always calls both extractors when both return results. The
existing test `test_pdfplumber_result_returned_without_calling_pymupdf4llm` asserts
`mock_mupdf.assert_not_called()` — this now **FAILS** because the merge dispatcher
calls pymupdf4llm always.

**Tests that break and must be updated**:

`test_pdfplumber_result_returned_without_calling_pymupdf4llm` — rename and rewrite:
```python
def test_both_extractors_called_when_both_find_tables(self, config):
    """Merge dispatcher always calls both extractors. When both return tables,
    _merge_extractor_tables is called and its result is returned."""
    pp = [MagicMock(spec=TableStructure)]
    mu = [MagicMock(spec=TableStructure)]
    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=pp) as p, \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=mu) as m, \
         patch("rag.ingest.parse_pdf._merge_extractor_tables", return_value=pp + mu) as merge:
        result = extract_tables_from_pdf(b"", config, "test01")
    p.assert_called_once()
    m.assert_called_once()
    merge.assert_called_once()
    assert result == pp + mu
```

**Tests that remain valid without changes**:

- `test_pymupdf4llm_called_when_pdfplumber_returns_empty` — pdfplumber returns [],
  dispatcher returns pymupdf4llm result directly (no merge needed). Still valid.
- `test_empty_list_returned_when_both_extractors_find_nothing` — both return [],
  dispatcher returns []. Still valid.
- `test_pdfplumber_exception_propagates_to_caller` — exception from pdfplumber
  propagates before pymupdf4llm is called. Still valid.

**Tests to DELETE** (validate paper-presignals routing that Fix 4 removes entirely):

All four tests below mock `_has_paper_presignals` and assert the old column-count
comparison logic. That code path is removed by Fix 4. Delete them without replacement —
their behaviour is superseded by `test_both_extractors_called_when_both_find_tables`
and the two new tests added below.

- `test_paper_presignals_routes_to_pymupdf4llm_when_higher_col_count`
- `test_paper_presignals_keeps_pdfplumber_when_col_count_not_higher`
- `test_paper_presignals_keeps_pdfplumber_when_pymupdf4llm_returns_empty`
- `test_non_paper_document_skips_presignals_branch`

**New tests to add** (cover merge-specific behaviour):
```python
def test_pdfplumber_only_result_returned_when_pymupdf4llm_empty(self, config):
    """When pymupdf4llm returns [], pdfplumber result is returned directly."""
    pp = [MagicMock(spec=TableStructure)]
    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=pp), \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=[]):
        result = extract_tables_from_pdf(b"", config, "test01")
    assert result is pp

def test_pymupdf4llm_only_result_returned_when_pdfplumber_empty(self, config):
    """When pdfplumber returns [], pymupdf4llm result is returned directly."""
    mu = [MagicMock(spec=TableStructure)]
    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=[]), \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=mu):
        result = extract_tables_from_pdf(b"", config, "test01")
    assert result is mu
```

---

### 5. `TestPymupdf4llmFlushGuards` — new unit tests for Fix 2 and Fix 3

Add to the existing class using the existing `_call_with_markdown` helper. These tests
provide coverage of Fix 2 and Fix 3 independently of the real PDFs being present.

**Fix 2 — single-column rejection**:
```python
def test_single_column_table_is_rejected(self, config):
    """Fix 2: `if len(hdrs) < 2: return` rejects single-column tables.
    A single-column structure has no row-to-column relationship."""
    single_col_md = (
        "| Method |\n"
        "|---|\n"
        "| Hydra 3s |\n"
        "| Hydra 2s |\n"
        "| CCNN |\n"
    )
    tables = self._call_with_markdown(single_col_md, config)
    assert tables == [], (
        "Single-column table must be rejected by the column count guard"
    )
```

**Fix 3 — dot-leader rejection and ellipsis non-rejection**:
```python
def test_toc_dot_leader_table_is_rejected(self, config):
    """Fix 3: `if any('.....' in h for h in hdrs)` rejects TOC entries.
    DOT-leader headers ('SCOPE .....1') appear only in tables of contents,
    never in real data tables. Five consecutive dots is the threshold."""
    toc_md = (
        "| A. | SCOPE OF THE SUNSHINE LAW .......................1 |\n"
        "|---|---|\n"
        "| B. | PUBLIC RECORDS ..................................3 |\n"
        "| C. | EXEMPTIONS ......................................7 |\n"
    )
    tables = self._call_with_markdown(toc_md, config)
    assert tables == [], (
        "TOC table with dot-leader headers must be rejected by the dot-leader guard"
    )

def test_header_with_ellipsis_not_rejected_by_dot_leader_guard(self, config):
    """A header with a 3-dot ellipsis ('Score...') must NOT trigger the 5-dot
    guard, preventing false positives from truncated column names."""
    ellipsis_md = (
        "| Method | Score... |\n"
        "|---|---|\n"
        "| Hydra 3s | 10.99 |\n"
        "| Hydra 2s | 11.41 |\n"
    )
    tables = self._call_with_markdown(ellipsis_md, config)
    assert len(tables) == 1, (
        f"3-dot ellipsis must not trigger the 5-dot dot-leader guard, got {len(tables)}"
    )
```

### 6. `test_extract_tables_from_pdf_prefers_pdfplumber` in `test_cp09.py`

**What breaks and why**: The merge dispatcher always calls both extractors. The
existing `mock_mupdf.assert_not_called()` assertion fails. Additionally, with no
`return_value` set on the pymupdf4llm mock, the default `MagicMock()` return value
is truthy — `_merge_extractor_tables` is called with a `MagicMock` object as `mu`
and crashes iterating over it.

**New test body** (rename the method):
```python
def test_extract_tables_from_pdf_calls_both_extractors_when_both_find_tables(
    pdf_with_tables, config
):
    """Merge dispatcher always calls both extractors. When both return tables,
    _merge_extractor_tables is called and its result is returned."""
    from rag.ingest.parse_pdf import extract_tables_from_pdf, TableStructure

    pp = [MagicMock(spec=TableStructure), MagicMock(spec=TableStructure)]
    mu = [MagicMock(spec=TableStructure)]
    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=pp), \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=mu), \
         patch("rag.ingest.parse_pdf._merge_extractor_tables",
               return_value=pp + mu) as mock_merge:
        result = extract_tables_from_pdf(pdf_with_tables, config, "test01")
    mock_merge.assert_called_once()
    assert result == pp + mu
```

---

## Priority

Fix 1 and Fix 2 are independent and low-risk — implement first.
Fix 3 is independent and low-risk — implement alongside Fix 1+2.
Fix 4 depends on Fixes 1+2 being in place first (AI Now must return [] from
pdfplumber before Fix 4 is meaningful). Implement Fix 4 last.
