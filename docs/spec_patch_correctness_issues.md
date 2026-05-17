# Spec Patch — Correctness Issues (Post-Eval 20260511)

Three correctness issues identified from golden eval runs. Each is independent.
Investigate in order — Issue 3 is likely the fastest fix.

---

## Issue 1: Anti-laundering false positive on cross-doc synthesis (Q20)

### Symptom
Q20 (cross-doc synthesis across two CKBs) consistently produces:
`[Note: Some citations could not be verified]`
after regeneration. The answer content is factually reasonable but the verifier
downgrades it to `status="downgraded"` every run.

### Where it happens
`src/rag/query/verifier.py` lines 143–173 — the anti-laundering check.

### Exact mechanism
1. `_build_outline_map` (generator.py:296) splits the answer into paragraph units.
2. For each unit, `citation_ids` are extracted via `re.findall(r"D\d+\.C\d+", text)`.
3. The verifier takes `unit.text_snippet` (first 200 chars of the paragraph) and
   extracts non-stopword tokens.
4. For each cited chunk, it extracts tokens from `chunk.text` (the raw chunk content).
5. If `len(overlap) / len(claim_tokens) == 0.0` → `severity="error"` → regeneration.
6. After one regeneration attempt (`max_revision_attempts=1`), if errors persist →
   appends "Note: Some citations could not be verified" to final output.

### Root cause
For synthesis answers the model legitimately **aggregates and paraphrases** content
from multiple chunks into a single paragraph. The resulting paragraph text shares few
exact tokens with any single cited chunk — the model combined them, not quoted them.
The check was designed to catch fabricated claims (zero lexical overlap with evidence),
but fires equally on valid synthesis paraphrasing.

Secondary: Q20 also sometimes uses parenthetical `(D1.C3)` format instead of
`[D1.C3]`. The verifier regex `D\d+\.C\d+` still extracts the ID correctly, so this
is not the primary trigger, but the model's format inconsistency on long synthesis
answers is a contributing symptom.

### What to investigate
- Is the anti-laundering check useful at all for synthesis-intent queries? The
  not-found gate already guards against off-topic retrieval. Anti-laundering was
  designed for lookup/factual queries where the model should be quoting, not
  synthesizing.
- Option A: Disable the anti-laundering check when `plan.intent` is `"synthesis"` or
  `"comparison"` or `"explanation"` (intents where paraphrasing is expected).
- Option B: Change the overlap check to operate at **document level** rather than
  **chunk level** — if ANY chunk from the cited document overlaps the claim, pass.
  This tolerates intra-doc chunk misattribution while still catching fabrication from
  uncited documents.
- Option C: Raise the zero-overlap check to a fractional threshold (e.g., fire only
  if `overlap_ratio < 0.05` rather than `== 0.0`). Very conservative but avoids
  false positives on paraphrasing.

---

## Issue 2: Q13 table reading — contradictory values in same answer

### Symptom
Q13 asks: "Which model achieved the best GAME(0) score on TRANCOS, and what was
that score?"

Correct answer: Hydra 3s, 10.99.

In eval_20260511_150213, the model produces:
> "the GAME(0) score for the Hydra 3s model was reported as **13.75** [D1.C4]"

Then in the bullet list immediately below:
> "Hydra 3s: **10.99**"

Both values appear in the same answer. The verifier does NOT catch this because both
numbers are present in the evidence (13.76 ≈ 13.75 is Method [6]'s score in Table 1).

### Root cause
Table 1 in the scientific PDF has these GAME(0) rows:
```
Method [5]:  17.77
Method [6]:  13.76   ← model picks this up as "Hydra 3s" in opener
CCNN:        12.49
Hydra 2s:    11.41
Hydra 3s:    10.99   ← correct, appears in bullet list
Hydra 4s:    12.92
```

The chunk containing Table 1 is stored as text. When the model generates its opening
summary sentence it confuses the Method [6] row (13.76 ≈ 13.75) with Hydra 3s. In
the structured bullet breakdown it correctly reads each row. This is a row-value
mis-association in the model's reading of a text-serialized table.

### What to investigate
- How is Table 1 stored in the chunk? Run a direct chunk lookup for the scientific CKB
  to see the raw `text_norm` of the chunk tagged as D1.C4 for Q13. If the table is
  serialized as prose or poorly aligned markdown, the model can't reliably parse row
  associations.
- The `table_parser` module (added in a prior commit per git log) — check whether it
  was applied during ingest of `scientific.pdf` and whether Table 1 got a structured
  representation or was left as raw text.
- If the table is raw text, re-ingest with structured table serialization (e.g.,
  each row as `"Model: Hydra 3s | GAME(0): 10.99 | GAME(1): ... "`) so row-to-value
  association is unambiguous to the model.

---

## Issue 3: "Not found in selected sources." prefix on partial answers (Q12, Q18)

### Symptom
Q12 asks about TRANCOS image count and evaluation metric. Q18 asks about Google
walkout count and name. Both produce:
> "Not found in selected sources."
as the opening line, then immediately answer with relevant content and citations.

Q18 example:
> "Not found in selected sources.
>
> The closest relevant information is that approximately 20,000 Google workers walked
> out globally on November 7, 2018, an action referred to as 'Walkout for Real Change'
> [D1.C5]."

### What is NOT happening
The not-found gate short-circuit at `generator.py:63-78` is **not** triggering —
both Q12 and Q18 show full generation timing (`generate=17-18s`) and have citations,
meaning Ollama was called normally. The "Not found" text is coming from the **model's
own generation**, not from the system's short-circuit path.

### Root cause
Grounding instruction Rule 7 (in `_build_grounding_instructions`) says:
```
"NOT FOUND" ESCAPE HATCH
7) Only output exactly: "Not found in selected sources." when BOTH are true:
   (a) No evidence block is relevant to the query intent, AND
   (b) You cannot extract any subtopic that reasonably answers any part of the query.
   If even 1 relevant subtopic exists, do NOT use "Not found". Instead answer with
   what is supported and clearly limit scope.
```

The model is violating condition (b): it HAS relevant content (D1.C5 for Q18, D1.C1
for Q12) but still prepends "Not found" before answering. It is treating "Not found"
as a hedge/caveat rather than an exclusive escape hatch, essentially producing a
malformed partial-answer pattern: `"Not found" + answer`.

The partial answer policy in config says:
```yaml
partial_answer:
  partial_answer_allowed: true
  behavior: "answer supported part with citations; label remainder as not found"
```

The model learned this partial-answer behavior but applies "Not found" as a preamble
rather than labeling only the unsupported *part* at the end.

### What to investigate
- Strengthen Rule 7 in `_build_grounding_instructions` to explicitly forbid using
  "Not found" as a sentence prefix when evidence exists. Candidate wording:
  ```
  7) If any relevant information exists in EVIDENCE, answer using it — do NOT prepend
     "Not found in selected sources." as a sentence. Only output that phrase as your
     ENTIRE and ONLY response when zero evidence blocks address any part of the query.
  ```
- Check whether Q12 and Q18 are genuinely partial-answer cases or whether the
  evidence actually contains the answer. For Q18, D1.C5 contains "20,000 Google
  workers" and "Walkout for Real Change" — this IS the answer, so "Not found" is
  entirely wrong. For Q12 (TRANCOS image count), check whether the chunk text
  contains the count (1244 images, 46796 annotations) — if it does, retrieval is
  failing to surface it; if it doesn't, the model is correct that the count is not
  in evidence but should still not prefix the GAME metric answer with "Not found".

---

## Priority order
3 → 1 → 2

Issue 3 is a one-line prompt fix with low regression risk.
Issue 1 requires a verifier logic decision (intent-aware or doc-level check).
Issue 2 requires investigating ingest-time table serialization before any fix.

---

## Confirmed Diagnoses and Proposed Fixes (Post-Investigation)

Investigation was run against live code and live DB (`ckb/stress_science/data.db`).
All three issues are independently confirmed. Fixes are self-contained — no schema
changes, no new dependencies, no pipeline topology changes.

---

### Fix 3: Rule 7 rewrite in `_build_grounding_instructions`

**File**: `src/rag/query/packager.py`
**Function**: `_build_grounding_instructions`
**Lines**: The Rule 7 block inside the `base` string (~lines 301-305)

**Confirmed root cause**: Two compounding defects:
1. The phrase `"Only output exactly: 'Not found...' when BOTH are true"` is syntactically
   ambiguous — model reads it as "include this phrase when condition met", not "this
   phrase is your entire response."
2. The `partial_answer` config block in `rag_config.yaml` is dead code — it is never
   read by `_build_grounding_instructions` and never injected into the prompt. The model
   has no instruction for partial answers other than the ambiguous Rule 7.

**Fix**: Replace Rule 7 with the following text (in-place string substitution):

```
"NOT FOUND" ESCAPE HATCH
7) If ANY evidence block contains information relevant to the query, answer using it.
   Do NOT output "Not found in selected sources." anywhere in the response — not as an
   opener, not as a prefix, not as a hedge — when evidence is present, even partially.
   Only output the single phrase "Not found in selected sources." as your ENTIRE and ONLY
   response when zero evidence blocks address any part of the query at all.
   PARTIAL ANSWERS: If evidence answers only some parts of the query, answer the supported
   parts with citations first, then add one closing sentence scoping what was not found —
   e.g. "The specific image count was not found in the selected sources." Never open with
   "Not found" when evidence exists.
```

**Scope**: One string change inside `_build_grounding_instructions`. No config changes.
No schema changes. Re-ingest not required.

---

### Fix 1: Union-pool anti-laundering check in `verify_answer`

**File**: `src/rag/query/verifier.py`
**Function**: `verify_answer`
**Lines**: 158–173 (the inner `for citation_id in unit.citation_ids:` loop only).
The outer loop setup at lines 145–157 — `unit_text`, `claim_tokens = _extract_tokens(unit_text)` —
is **preserved unchanged**. Only the inner for loop and its preceding comment are replaced.

**Confirmed root cause**: The inner loop checks each `citation_id` in a unit
independently against the unit's `text_snippet`. A synthesis paragraph citing N chunks
generates N independent zero-overlap checks — any single chunk with zero lexical overlap
fires `severity="error"`, even if the other cited chunks fully support the claim.
There is no intent-awareness and no path to add it (verifier never receives `plan.intent`).

**Fix**: Replace the per-citation inner loop with a union-pool check. Aggregate all
cited chunks' tokens for the unit into one set, then do a single overlap check:

```python
# Anti-laundering: union all cited chunks for this unit, one check
combined_evidence_tokens: Set[str] = set()
for citation_id in unit.citation_ids:
    combined_evidence_tokens |= _extract_tokens(
        citation_to_text.get(citation_id, "")
    )

if claim_tokens and combined_evidence_tokens:
    overlap_ratio = len(claim_tokens & combined_evidence_tokens) / len(claim_tokens)
    if overlap_ratio == 0.0:
        issues.append(VerificationIssue(
            issue_type="low_overlap",
            severity="error",
            detail="Zero overlap with any cited evidence (union pool)",
            unit_index=unit.unit_index,
        ))
```

**Why this is safe**: The check still fires on genuine fabrication (zero overlap with
the combined pool of ALL cited evidence). It only stops firing on valid synthesis where
the model paraphrased across multiple chunks whose union does share tokens with the
snippet. No threshold change, no intent-awareness needed, no schema changes.
`_extract_tokens` and `STOPWORDS` are unchanged.

---

### Fix 2: Bulletproof table extraction and serialization

**Files**: `src/rag/ingest/parse_pdf.py`, `src/rag/ingest/table_handler.py`, `src/rag/ingest/rescue_pdf.py`, `src/rag/models/chunk.py`
No changes to `pipeline.py`, retriever, DB schema, or any other file.

**Confirmed root cause** (two sub-problems, both verified in live DB
`ckb/stress_science/data.db`):

**Sub-problem A** (causes Q13 error): pymupdf4llm's markdown renderer collapses all
method names from the first column of academic comparison tables into a single merged
header cell. Every row serializes as
`"Method [5] [6] CCNN Hydra 2s Hydra 3s Hydra 4s: 13.76 | GAME 0: 16.72 | ..."` —
identical first-column key for every row, scores are indistinguishable by the model.
Verified: `chk_bef0b0685e84_001_0023` contains all method rows under the same key.

**Sub-problem B** (collateral garbage): pymupdf4llm false-positives on reference lists,
TOCs, and author blocks — any line containing `|` triggers the table parser. Verified:
90%+ of the 94 `table_row` chunks in the AI Now report are garbage
(`Col_0: CONTENTS\nABOUT THE AI NOW INSTITUTE...`), polluting retrieval.

**Architectural root cause**: row-per-chunk is inherently fragile — correctness depends
entirely on header extraction being perfect. For a product serving accounting and legal
firms where tables are primary content, this is not acceptable. The fix combines
extraction-layer guards with a serialization strategy that is correct even when header
extraction is imperfect.

Validated by 2024–2025 RAG engineering research: "structure matters more than token
count — breaking a coherent table across chunks degrades retrieval accuracy
significantly."

---

#### Part A — `parse_pdf.py`: extractor priority + extraction guards + caption detection

> **Implementation order constraint**: Parts A.1, A.2, and A.3 below must be implemented
> in a single atomic pass. A.1 adds a dispatcher that immediately calls
> `extract_tables_pdfplumber`; A.3 rewrites that function. If A.1 is committed without
> A.3, the dispatcher will call the stale `page.extract_tables()` version and the
> merged-header bug is not fixed. Implement all three together before any commit or test.

**1. Extractor priority swap**

Add a new public dispatcher function `extract_tables_from_pdf` in `parse_pdf.py`.
`rescue_pdf.py` calls this instead of `extract_tables_pymupdf4llm` directly (one-line
change per call site in `rescue_pdf.py`). Interface is identical:
`(raw_bytes, config, doc_id_suffix) → List[TableStructure]`.

Dispatcher order:
1. `extract_tables_pdfplumber` — primary (coordinate-based spatial detection)
2. `extract_tables_pymupdf4llm` — fallback if pdfplumber returns 0 tables
3. Return `[]` if both return 0 (no crash, pipeline continues with text chunks)

If `extract_tables_pdfplumber` raises an exception, allow it to propagate to the caller;
all four call sites in `rescue_pdf.py` already wrap the table extraction call in
`try/except Exception` and set `table_structures = []` on failure, so no exception
handling is needed inside the dispatcher itself.

pdfplumber uses coordinate-based cell detection rather than text rendering — it gets
cell boundaries right even for complex layouts. pymupdf4llm becomes the fallback for
documents where pdfplumber finds nothing (scanned PDFs converted to text, etc.).

**2. Extraction guards in `_flush` (pymupdf4llm path)**

Replace the entire guard block at the top of the `_flush` closure inside
`extract_tables_pymupdf4llm` with the sequence below. This is a complete
replacement of the existing guards (including the current `if not rows: return`
and `if all(all(c == ""...) ...): return`), not an additive insertion.
Everything after these guards (the header normalization and `tables.append` logic)
is unchanged.

```python
def _flush(page: int, hdrs: List[str], rows: List[List[str]]) -> None:
    nonlocal table_index
    if not rows:
        return
    if len(rows) < 2:                          # discard single-row false positives
        return
    if all(all(c == "" for c in row) for row in rows):
        return
    if hdrs and len(hdrs[0].split()) >= 5:     # discard merged-header tables
        return
    # ... rest of existing _flush logic unchanged (header normalization + tables.append)
```

Type annotations and `nonlocal table_index` are preserved exactly as in the existing
function — only the guard block at the top is replaced.

Guard rationale:
- `len(rows) < 2`: real data tables have at least 2 data rows; TOC/footnote/author
  blocks accidentally parsed as tables almost always produce 0 or 1 rows.
  **Note**: this guard deliberately excludes tables with exactly 1 data row on the
  pymupdf4llm fallback path. This is accepted because the primary pdfplumber path
  handles 1-data-row tables correctly (its guard is `len(table_data) < 2` where
  `table_data` includes the header row, so header + 1 data row = 2 rows → passes).
  Single-data-row tables are only lost when pdfplumber returns 0 tables and pymupdf4llm
  is used as fallback — an already-degraded extraction scenario.
- `len(hdrs[0].split()) >= 5`: checks whether the first header cell contains 5 or more
  whitespace-delimited tokens. The confirmed failing chunk `chk_bef0b0685e84_001_0023`
  has a merged header `"Method [5] [6] CCNN Hydra 2s Hydra 3s Hydra 4s"` = 7 tokens,
  well above this threshold. Threshold=5 is chosen over 4 because legitimate 4-word
  first-column headers exist in practice (`"Average Revenue per User"`, `"Net Present
  Value"` with a qualifier). Legitimate column headers in academic, legal, and financial
  tables are 1–4 words; only a collapsed multi-row key will reach 5+. Do not lower
  below 5 without re-running the diagnostic against `stress_science` and `stress_legal`.

**3. Caption detection (pdfplumber path only)**

Rewrite `extract_tables_pdfplumber` to use `page.find_tables()` (returns `Table`
objects with `.bbox`) instead of `page.extract_tables()`. For each found table,
call `table.extract()` on the returned `Table` object to obtain row data (same
structure as the old `page.extract_tables()` output — a list of rows, each a list
of cell strings). For caption scanning, crop the page region immediately above the
table using:

```python
caption_region = (
    table.bbox[0],
    max(0, table.bbox[1] - 60),
    table.bbox[2],
    table.bbox[1],
)
text_above = page.crop(caption_region).extract_text() or ""
```

(pdfplumber coordinate convention: `.bbox` is `(x0, top, x1, bottom)` where `top`
and `bottom` are distances from the page top, not the bottom.) Extract the first
match of `r'(?i)(table|figure|exhibit)\s*[\d\.]+[^.]*'` from `text_above` and
assign it as `TableStructure.caption`. If no match, `caption = None`.

`TableStructure.caption` already exists in the dataclass — it is just always `None`
today. No schema change. Caption detection is additive.

For the pymupdf4llm fallback path: no bbox data is available from markdown rendering,
so `caption = None` remains correct there.

After calling `table.extract()`, pass the raw row list to `_extract_table_headers(table_data)` —
the same helper already used in the current function. Its return values (`headers`, `data_rows`,
`confidence`) are used identically to today. The only structural changes to
`extract_tables_pdfplumber` are: (a) switching from `page.extract_tables()` to
`page.find_tables()` + `table.extract()` to gain `.bbox` for caption detection, and (b)
inserting the caption crop before calling `_extract_table_headers`. The existing early-continue
guard `if not table_data or len(table_data) < 2` now applies to the output of `table.extract()`
and is preserved unchanged.

---

#### Part B — `table_handler.py`: table-as-one-chunk serialization

Replace the current `extract_and_chunk_tables()` body with the logic below.
Function signature is unchanged: same inputs, same `List[ChunkRecord]` output.

**Token-budget branching**

```python
full_md = _serialize_table_markdown(table_struct)
# chars_per_token and max_tokens are already read from config at the top of
# extract_and_chunk_tables (existing variables — do not re-read or redefine them).
full_tokens = len(full_md) // chars_per_token

if full_tokens <= max_tokens:
    # Whole table fits — emit one chunk
    emit chunk_type="table", text=full_md
else:
    # Too large — emit header chunk + one chunk per row with header prefix
    emit chunk_type="table_header", text=header_row_md
    for each row:
        emit chunk_type="table_row", text=row_md_with_header_prefix
```

`max_tokens` is the existing `chunking.max_tokens` config value (default 800). Most
tables in financial statements, legal schedules, and academic papers fit within this.
Row-splitting only triggers for unusually large tables (full data appendices, 50+ rows).

**`header_row_md` format (table_header chunk text)**: The header chunk contains the caption
line (if present) + the markdown header row + the separator row, with no data rows.

```
[Table N — caption text here]   ← omit entirely if table_struct.caption is None
| col1     | col2    | col3    |
|----------|---------|---------|
```

This is built inline (not via `_serialize_table_markdown`), using `table_struct.caption`,
`table_struct.table_index + 1`, and `table_struct.headers` directly — the same values used
when building row chunks.

**`chunk_index` progression**: In the whole-table branch, one chunk is emitted and
`chunk_index` increments by 1. In the row-split branch, the header chunk is emitted first
(+1), then each data row chunk (+1 each), giving `1 + len(table_struct.rows)` increments
per table. The outer loop over `table_structures` carries the accumulated `chunk_index`
forward so all chunk IDs in the document remain globally sequential.

**Serialization format — `_serialize_table_markdown(table_struct) → str`**

`_serialize_table_markdown` is a **new private helper function** to be added in
`table_handler.py`. It is not a rename of any existing function. Write it from the
format rules below.

```
[Table N — caption text here]
| col1     | col2    | col3    |
|----------|---------|---------|
| val      | val     | val     |
| val      | val     | val     |
```

Rules:
- Line 1: `[Table N — caption]` only if `table_struct.caption` is not None.
  `N` = `table_struct.table_index + 1` (1-based). Omit line entirely if no caption.
- Header row: empty header cells substituted with `Col_N` (existing logic, unchanged).
- Separator row: `|---|---|...|`, one cell per column.
- Data rows: one markdown row per data row. Cell values are stripped of leading/trailing
  whitespace; internal newlines replaced with a single space.

For the row-split fallback, each `table_row` chunk text is:

```
[Table N — caption, continued]
| col1 | col2 | col3 |      ← full header row repeated
|------|------|------|      ← separator repeated
| val  | val  | val  |      ← single data row only
```

If `table_struct.caption is None`, the continuation header line is
`[Table N, continued]` (no em-dash, no caption text). If `table_struct.caption`
is not None, the line is `[Table N — caption_text, continued]` using an em-dash (—).

The model always sees the column headers even when retrieving a single row chunk.

> **Scope of `_serialize_table_markdown`**: This helper handles the **full-table case
> only** — it takes a complete `TableStructure` and returns the full markdown string
> (caption line + header row + separator + all data rows). It is **not** called for the
> row-split path. The per-row format (continuation header + single data row) is built
> **inline** inside `extract_and_chunk_tables` during the row-split branch, using the
> same column-header list from `table_struct.headers` directly. Do not attempt to reuse
> `_serialize_table_markdown` for individual row chunks.

**Row-split path truncation rule**

Each `table_row` chunk text in the row-split branch is assembled as four parts separated
by newlines: (1) continuation header line, (2) full markdown header row, (3) separator
row, (4) single data row. Parts 1–3 are always included at full length. Part 4 may be
truncated.

Compute `overhead_chars` as the total character count of parts 1–3 plus three newline
characters. Then:

```python
data_budget_chars = max_chars - overhead_chars
```

Build the data row as a markdown pipe row (`| val | val | ... |`). If
`len(data_row_md) > data_budget_chars`, truncate the **rightmost non-empty cell value**
with `"..."` until `len(data_row_md) <= data_budget_chars`. For each iteration of the
truncation loop: compute `target_chars = data_budget_chars - (len(data_row_md) - len(cell_value))`;
if `target_chars >= 3`, set that cell to `cell_value[:target_chars - 3] + "..."` and
exit the loop; if `target_chars < 3`, set that cell to `""` and move to the next
rightmost non-empty cell. If no non-empty cells remain, exit the truncation loop
immediately (the all-empty data row `| | ... |` is always shorter than
`data_budget_chars` in practice, satisfying the exit condition). Set
`metadata_json["truncated"] = True` whenever any cell is truncated. If
`data_budget_chars <= 0` (pathologically wide continuation header — extremely rare in
practice), emit parts 1–3 plus a single-cell empty data row `|  |` and set
`truncated=True`.

The integer-division formula (`len(full_md) // chars_per_token`) is used only for the
**branch decision** (whole-table vs row-split). The stored `token_estimate` field on the
resulting chunk always uses `estimate_tokens(text, config)`, consistent with every other
chunk type in the codebase.

**Chunk metadata**

Whole-table chunk (`chunk_type="table"`):
```python
metadata_json = {
    "citation_anchors": {"url": url_final, "title": title, "heading_path": heading_path},
    "table_id": table_struct.table_id,
    "table_index": table_struct.table_index,
    "row_count": len(table_struct.rows),
    "col_count": len(table_struct.headers),
    # optional keys added when present:
    "caption": table_struct.caption,   # only if not None
    "page": table_struct.page,         # only if not None
}
```

> **`page` placement change**: The current `table_caption` and `table_row` code stores
> `page` *inside* `citation_anchors` (i.e., `metadata["citation_anchors"]["page"]`). The
> new schema puts `page` at the **top level** of `metadata_json` for **all** chunk types
> emitted by this function — `table`, `table_header`, and `table_row` (row-split path).
> No downstream component reads `page` from `metadata_json` directly — it is always accessed
> via `chunk.page` on the `ChunkRecord` object, which is set from `table_struct.page` as
> a separate field. The structural change in `metadata_json` is therefore safe with no
> code changes outside `table_handler.py`.

> **`token_estimate` field**: For all new chunk types (`table`, `table_header`,
> `table_row`), set `token_estimate=estimate_tokens(text, config)` where `text` is the
> chunk's `text_norm` string. This is identical to the convention used for existing
> `table_row` chunks and all other chunk types in the codebase. Do not use the integer-
> division formula (`len(text) // chars_per_token`) for the stored field — that formula
> is only used for the budget-check comparison before choosing the branch.

Row-split chunks (`chunk_type="table_row"`): retain all existing fields
(`table_id`, `row_id`, `header_mapping_confidence`, `row_key`, `truncated`, `page`),
add `"table_index"`. `table_id` must be kept — it is the join key for downstream
table-level lookups and must not be dropped.

Header chunk (`chunk_type="table_header"`): full metadata dict, identical to the
whole-table chunk minus `row_count`:
```python
metadata_json = {
    "citation_anchors": {"url": url_final, "title": title, "heading_path": heading_path},
    "table_id": table_struct.table_id,
    "table_index": table_struct.table_index,
    "col_count": len(table_struct.headers),
    # optional keys added when present:
    "caption": table_struct.caption,   # only if not None
    "page": table_struct.page,         # only if not None
}
```

**Common fields for all new chunk types**

For `table`, `table_header`, and `table_row` (row-split) chunks, set the following
`ChunkRecord` fields identically to how the existing `table_row` and `table_caption`
chunks set them — they are not mentioned in the per-type metadata blocks above:

```python
text_raw         = text_norm      # <the chunk's text string — same value as text_norm>
element_index_start = 0
element_index_end   = 0
start_offset     = None
end_offset       = None
active           = True
```

Additionally, set `chunk_id = generate_chunk_id(doc_id, chunk_index)`, `doc_id = doc_id`,
`ckb_id = ckb_id`, `chunk_index = chunk_index`, and `heading_path = heading_path`,
identically to the existing `table_row` and `table_caption` chunk construction.

---

**`table_caption` chunk type retired**

The existing code emits a separate `table_caption` chunk before row chunks. With
table-as-one-chunk the caption is embedded in the first line. `table_caption` chunks
are no longer emitted. Existing DBs keep their old `table_caption` chunks — they are
not deleted and remain harmless. No schema migration needed.

**`_is_row_key` and `_TABLE_NUMBER_RE` in `table_handler.py`**

In the row-split path, continue calling `_is_row_key(row_data[0])` to compute `row_key`
for each `table_row` chunk's metadata, exactly as the current code does.

`_TABLE_NUMBER_RE` (the regex at the top of `table_handler.py`) is dead code after this
fix — it was used to extract table numbers from caption text during chunking, but captions
now arrive pre-set on `table_struct.caption` from the extraction layer. Remove
`_TABLE_NUMBER_RE` from `table_handler.py`.

---

#### Backward compatibility

- **`VALID_CHUNK_TYPES` in `src/rag/models/chunk.py`** (lines 59–72): Add `"table"` and
  `"table_header"` to the frozenset. Do **not** remove `"table_caption"` — existing chunks
  already stored in the DB still carry that type, and removing it would break any
  `chunk.chunk_type in VALID_CHUNK_TYPES` guard on a read-back chunk.
  `tests/test_cp01_cp04_integration.py:373` asserts `chunk.chunk_type in VALID_CHUNK_TYPES`
  over chunks produced by an end-to-end PDF ingest run and will fail without this change.
  Note: `tests/test_cp04.py:267` uses the HTML BeautifulSoup chunker and does NOT produce
  `"table"` chunks — it is unaffected by this update and requires no changes.
- `chunk_type="table"` and `chunk_type="table_header"` are new values. The chunker merge
  logic, retriever, BM25 store, and packager all treat chunk types uniformly — no
  filtering on `chunk_type` exists in those components beyond the frozenset listed above.
- `chunk_type="table_row"` continues to be emitted on the row-split path. Existing tests
  asserting `table_row` chunks remain valid for large-table cases.
- `chunk_type="table_caption"` stops being produced. See **Test update scope** below for
  the full list of tests that reference it.
- `rescue_pdf.py` changes: in the `from .parse_pdf import (...)` block at the top of the
  file, replace `extract_tables_pymupdf4llm` with `extract_tables_from_pdf`. Then replace
  `extract_tables_pymupdf4llm(...)` with `extract_tables_from_pdf(...)` at each of the four
  call sites (GROBID path ~line 96, PyMuPDF path ~line 131, pdfplumber path ~line 197,
  Unstructured path ~line 244). No other changes to `rescue_pdf.py`.

---

#### Test update scope

The following test files contain assertions targeting the old chunk-type scheme and must
be updated as part of implementing Fix 2. Tests not listed here require no changes.

**`tests/test_cq03.py`** — **no changes required.** These tests call `chunk_document` with
`DocumentElement(element_type="Table", text_as_html=...)`, which exercises the HTML table
chunker (BeautifulSoup path in the chunker), not `extract_and_chunk_tables`. Fix 2 only
changes the PDF table extraction pipeline (`table_handler.py`, `parse_pdf.py`). The HTML
table chunker is not modified and continues to emit `table_caption` and `table_row` chunks
correctly.

**`tests/test_cp09.py`** — integration tests that filter chunks by type. Update these
specific locations:

- Lines 843–860 (`test_extract_and_chunk_tables`): The `pdf_with_tables` fixture produces
  two within-budget tables (3 rows and 4 rows). Before rewriting this test, confirm the
  fixture tables fall within the 800-token (3,200-char) budget by running
  `extract_tables_pdfplumber` against the fixture and checking the markdown length of each
  table — a 4-column × 4-row table in markdown is typically ~200–300 chars, well within
  budget. If either table exceeds 3,200 chars when serialized, reduce the fixture row count
  to 3 per table to bring it within budget; the assertion logic below is unchanged.
  After Fix 2 both emit one `chunk_type="table"` chunk each — no `table_caption`
  or `table_row` chunks. Replace the entire block from `caption_chunks = ...` (line 843)
  through the end of the for-loop (line 860) with:

  ```python
  # Both tables fit within budget → one "table" chunk per table
  table_chunks = [c for c in chunks if c.chunk_type == "table"]
  assert len(table_chunks) >= 2, (
      f"Should have ≥2 whole-table chunks (one per table in fixture), got {len(table_chunks)}"
  )

  for chunk in table_chunks:
      assert chunk.text_norm, "Table chunk should have text"
      assert "|" in chunk.text_norm, "Table chunk should contain markdown rows"
      assert "table_id" in chunk.metadata_json
      assert "row_count" in chunk.metadata_json
      assert "col_count" in chunk.metadata_json
      assert chunk.metadata_json["row_count"] >= 1
  ```

- Line 1152: `["table_caption", "table_row"]` → `["table", "table_header", "table_row"]`.

- Lines 1684 and 1692–1694 (`test_table_chunk_index_continuity_nonzero_start`): The fixture
  is a 2-column, 3-row table with caption — well within the 800-token budget, so it emits one
  `chunk_type="table"` chunk. The total count drops from 4 to 1; the chunk_index continuity
  loop at lines 1686–1690 remains valid (still iterates over all chunks and checks
  `chunk_index == expected_idx`).
  - Line 1684: `assert len(chunks) == 4, ...` → `assert len(chunks) == 1, f"Expected 1 whole-table chunk, got {len(chunks)}"`
  - Lines 1692–1694: replace the comment + both type assertions with:

  ```python
  # Whole-table chunk: type "table", caption line embedded in text
  assert chunks[0].chunk_type == "table"
  assert "[Table 1" in chunks[0].text_norm, "Caption line should appear first in table chunk"
  ```

- Lines 2046–2053 (`test_chunk_document_delegates_table_structures_appended_last`):
  The fixture is a 3-column, 2-row table with caption — within budget, so it emits one
  `chunk_type="table"` chunk. Make the following three changes:
  - Line 2046: `("table_caption", "table_row")` → `("table",)`
  - Line 2047: `assert len(table_chunks) >= 3, (` → `assert len(table_chunks) >= 1, (`
  - Line 2048: update the message string to `"Must produce ≥1 whole-table chunk; "`
    (the old message referenced "1 caption + 2 rows" which no longer applies)
  - Line 2053: `not in ("table_caption", "table_row")` → `not in ("table",)`
- Line 2089 (`test_chunk_document_none_table_structures_produces_no_table_chunks`):
  Replace `("table_caption", "table_row")` with `("table", "table_header", "table_row")`
  — broadened to cover all table chunk types since the assertion is that count == 0 and
  no table chunks of any kind should be produced when `table_structures=None`.

- Lines 907–941 (`test_table_chunk_truncation`): The fixture is a no-caption, 2-column,
  1-row table whose single data cell is 5,000 chars. The whole-table markdown far exceeds
  the 3,200-char budget (800 tokens × 4 chars/token), so the row-split path fires and
  emits a `table_header` chunk (index 0) followed by a `table_row` chunk (index 1) with
  truncated data cells. Replace the block from `row_chunk = chunks[0]` (line 933) through
  the final assertion (line 941) with:

  ```python
  # Row-split path: table_header + (truncated) table_row
  assert len(chunks) == 2, (
      f"Row-split must emit table_header + table_row; got {len(chunks)} chunk(s)"
  )
  assert chunks[0].chunk_type == "table_header"
  assert chunks[1].chunk_type == "table_row"

  max_tokens = config.runtime.get("chunking", {}).get("max_tokens", 800)
  chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
  max_chars = max_tokens * chars_per_token

  assert len(chunks[1].text_norm) <= max_chars, "Row-split table_row must not exceed max_chars"
  assert chunks[1].metadata_json.get("truncated") is True, "Truncated cell must set truncated=True"
  ```

- Lines 1569–1606 (`test_table_chunk_short_row_padded`): The fixture is a no-caption,
  4-column, 1-row table where the single row has only 3 cells (Q3 is missing). The whole
  table is well within budget → one `chunk_type="table"` chunk is emitted. The current
  test checks for key:value format (`f"{header}:" in row_text`); the new markdown format
  does not use colons. Replace the body from `assert len(chunks) == 1` through the end
  of the test with:

  ```python
  assert len(chunks) == 1
  assert chunks[0].chunk_type == "table"
  row_text = chunks[0].text_norm
  # All four headers appear as markdown column headers
  for header in ["Product", "Q1", "Q2", "Q3"]:
      assert header in row_text, (
          f"Header '{header}' must appear in markdown table. Got: {row_text!r}"
      )
  # Data values present in markdown rows
  assert "WidgetA" in row_text
  assert "100" in row_text
  assert "120" in row_text
  # Q3 value is missing (empty cell) but column separator must still be present
  assert "|" in row_text, "Table chunk must contain markdown pipe characters"
  ```

- Lines 1609–1645 (`test_table_chunk_long_row_truncated_to_headers`): The fixture is a
  no-caption, 2-column table whose data row has 4 cells (2 extra beyond header count).
  The whole table is within budget → one `chunk_type="table"` chunk; extra cells are
  dropped by the existing pad/trim logic before markdown serialization. The current test
  checks for key:value format (`"Name: Alice" in row_text`); the new markdown format
  does not use colons. Replace the body from `assert len(chunks) == 1` through the end
  of the test with:

  ```python
  assert len(chunks) == 1
  assert chunks[0].chunk_type == "table"
  row_text = chunks[0].text_norm
  # Headers appear as markdown column headers
  assert "Name" in row_text
  assert "Score" in row_text
  # Within-header-count values appear in the markdown data row
  assert "Alice" in row_text
  assert "95" in row_text
  # Extra cells beyond header count must NOT appear
  assert "extra_col_A" not in row_text, (
      "Extra cells beyond header count must be dropped"
  )
  assert "extra_col_B" not in row_text
  ```

**`tests/test_cp06_integrate.py:165`** — the valid-types allowlist includes `"table_caption"`.
Replace `"table_caption"` with `"table"` and add `"table_header"` to that list.

**`tests/test_cp04.py`** — **no changes required.** `test_table_chunks_present` (line 375)
uses `fixture_rich_html` and exercises the HTML BeautifulSoup chunker, not
`extract_and_chunk_tables`. The HTML chunker is not modified by Fix 2 and continues to
emit `table_caption` and `table_row` chunks. Changing this test would break a
currently-passing assertion for the wrong code path.

Tests in `tests/test_cq02.py` require no changes — they call `_merge_small_chunks`
directly with synthetic `ChunkRecord` objects whose `text_norm` is `"x" * N`. They verify
merge count, chunk ordering, heading-boundary isolation, and `table_id` isolation only.
They do not call `extract_and_chunk_tables`, do not exercise PDF table extraction, and do
not check key:value or markdown text format. The row format change in Fix 2 does not
affect these tests.

**`tests/test_cp09.py` — new test required for `extract_tables_from_pdf` dispatcher**

Add a new test `test_extract_tables_from_pdf_falls_back_to_pymupdf4llm` after the
existing pdfplumber extraction tests. This test covers the dispatcher priority logic
added in Part A.1:

```python
def test_extract_tables_from_pdf_falls_back_to_pymupdf4llm(pdf_with_tables, config):
    """extract_tables_from_pdf uses pymupdf4llm when pdfplumber returns 0 tables."""
    from unittest.mock import patch
    from rag.ingest.parse_pdf import extract_tables_from_pdf

    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=[]) as mock_plumber, \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm") as mock_mupdf:
        mock_mupdf.return_value = [object()]  # non-empty sentinel
        result = extract_tables_from_pdf(pdf_with_tables, config, "test01")

    mock_plumber.assert_called_once()
    mock_mupdf.assert_called_once()
    assert len(result) == 1, "Should return pymupdf4llm result when pdfplumber returns []"


def test_extract_tables_from_pdf_prefers_pdfplumber(pdf_with_tables, config):
    """extract_tables_from_pdf returns pdfplumber result without calling pymupdf4llm."""
    from unittest.mock import patch, MagicMock
    from rag.ingest.parse_pdf import extract_tables_from_pdf

    plumber_tables = [MagicMock(), MagicMock()]
    with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=plumber_tables) as mock_plumber, \
         patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm") as mock_mupdf:
        result = extract_tables_from_pdf(pdf_with_tables, config, "test01")

    mock_plumber.assert_called_once()
    mock_mupdf.assert_not_called()
    assert result is plumber_tables
```

---

#### Re-ingest requirement

Re-ingest only PDF sources in CKBs that contain tables. Text-only and HTML sources
are unaffected. Existing `table_row` and `table_caption` chunks are superseded by the
versioning / re-ingest mechanism and replaced with new `table` chunks.

Affected CKBs confirmed by diagnostic: `stress_science`, `stress_legal`.
Benchmark CKBs (`bench_beir_*`, `bench_hotpotqa_*`) had zero `table_row` chunks
and require no re-ingest.

---

#### Testability

1. 3-column, 5-row PDF table with caption → one `chunk_type="table"` chunk; first line
   matches `[Table 1 — ...]`; markdown rows equal 5; no `table_header` or `table_caption`
   chunks emitted.
2. 4-column, 60-row PDF table → one `chunk_type="table_header"` chunk and 60
   `chunk_type="table_row"` chunks; the `table_header` chunk text contains the caption
   line (if present) + the markdown header row + the separator, with **no data rows**;
   each `table_row` chunk text begins with the continuation header line
   (`[Table N, continued]` or `[Table N — caption, continued]`), followed by the full
   header row, the separator row, and exactly one data row.
3. Table with blank first-column header → `Col_0` substituted; valid markdown, no crash.
4. Reference list / TOC misidentified as table (≤1 data rows) → 0 chunks emitted.
5. Merged-header table (`headers[0]` has ≥5 tokens, pymupdf4llm path) → 0 chunks emitted;
   source document retains its paragraph text chunks from the main parser.
6. `chunk_type` of every emitted chunk is in `VALID_CHUNK_TYPES` (i.e., `"table"`,
   `"table_header"`, and `"table_row"` are all present in the frozenset after the
   `chunk.py` update).
