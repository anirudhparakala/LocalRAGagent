# Spec Patch — Chunk Quality Improvements (CQ-01 through CQ-04)

Addresses defects and gaps identified by independent chunking strategy audit at CP-14 state.
Do NOT name these CP-15 through CP-21 — those checkpoints already exist in plan.md.
All four checkpoints are independent of each other and of the CP-15–CP-21 query track.
Primary file: `src/rag/ingest/chunker.py`. No new Python packages required (CQ-03 uses
BeautifulSoup which is already a transitive dependency via `unstructured`).

---

## SPEC VETTING

### 1. Requirements inventory

**CQ-01** (Accumulator heading-boundary flush + target_chars mid-stream flush):
- MUST: Flush `_ParaAccumulator` before updating heading_path on `title` elements
- MUST: Flush `_ParaAccumulator` before updating heading_path on `heading` elements
- MUST: Add `char_count` property to `_ParaAccumulator`
- MUST: Flush accumulator mid-stream when `char_count >= min_chars` and adding next paragraph would exceed `target_chars`
- MUST: New accumulator after mid-stream flush uses current snapshot `current_heading`, not the old heading

**CQ-02** (Small-chunk merging for `list_item` and `table_row`):
- MUST: New function `_merge_small_chunks(chunks, min_chars, max_chars)` in `chunker.py`
- MUST: Merge adjacent same-type (`list_item` or `table_row`) chunks below `min_chars`, up to `max_chars`
- MUST: Respect heading_path boundary — never merge across different sections
- MUST: Respect table boundary — `table_row` chunks from different tables never merged
- MUST: Called in `chunk_document()` after all chunks assembled, before ID assignment
- MUST: `merged_count` key in `metadata_json` on merged result

**CQ-03** (HTML table key-value formatting from `text_as_html`):
- MUST: In `_handle_table()`, detect `elem.metadata.get("text_as_html")`
- MUST: Use BeautifulSoup to extract headers and rows → format as `"Header: val | Header: val"`
- MUST: Caption detection stays on `text_norm` first-line logic (unchanged)
- MUST: Fall through to existing line-split if `text_as_html` absent, `<table>` not found, or 0 data rows extracted
- MUST: Graceful `ImportError` fallback for BeautifulSoup

**CQ-04** (Sentence boundary abbreviation filtering):
- MUST: `_ABBREV_SET` constant with ~40 common abbreviation stems
- MUST: `_MID_ABBREV_RE` pattern for dotted abbreviations (e.g., i.e., n.b.)
- MUST: `_split_sentences_safe(text)` that filters false-split candidates
- MUST: Replace `_SENTENCE_END.split()` in `_split_at_sentences()` with `_split_sentences_safe()`

---

### 2. Consistency check

- CQ-01 fixes a correctness bug in `_build_raw_chunks`; CQ-02 is a post-pass in `chunk_document()`; they compose without conflict — CQ-01 produces better-bounded paragraph chunks, CQ-02 then merges the still-undersized non-paragraph chunks.
- CQ-02's `_merge_small_chunks` runs BEFORE final ID assignment (Step 6 in `chunk_document()`); IDs are still assigned contiguously after the merge — no ID collision.
- CQ-03 modifies only `_handle_table()` which is only called for `spec_type == "table"`; no interaction with CQ-01 (paragraphs) or CQ-02 (which merges table_rows produced by `_handle_table` — these compose correctly because CQ-03 produces better-formatted rows first and CQ-02 merges them second).
- CQ-04 modifies only `_split_at_sentences()` and adds two constants. `_split_sentences_safe` is a drop-in replacement for `_SENTENCE_END.split()` with the same return type (`List[str]`).
- No changes to public interfaces (`chunk_document` signature, `ChunkRecord` fields, `validate_chunks` signature).
- No config schema changes required — all existing config keys (`chunking.min_tokens`, `chunking.max_tokens`, `chunking.target_tokens`, `token_estimation.chars_per_token`) are already present.

---

### 3. Testability check

All four checkpoints are testable with pure in-memory fixtures — no Ollama, no Qdrant, no SQLite required. Each test file constructs `DocumentElement` and `CKBConfig` objects directly and calls chunker functions. Each bug has a clear before/after observable: wrong heading_path, chunk count, text format, or split point.

---

### 4. Completeness check

- CQ-01: Fixes Bug #7 (heading flush) and the `target_chars` gap. Does NOT fix Bug #1 (min-chars floor on a single short document) — that is by design: a 300-char document with 1 paragraph legitimately produces 1 chunk; no split is possible when there is only one item in the accumulator. The spec does not promise a min-floor guarantee, only that the accumulator flushes at `target_chars` when there is enough content.
- CQ-02: Fixes Bug #2 (table rows) and Bug #8 (list_items) and Bug #10 (PDF table rows via the same pass). The pass runs on all chunk types including those produced by `table_handler.py` since they are part of `raw_chunks` by the time `_merge_small_chunks` is called.
- CQ-03: Fixes Bug #12 (HTML table lacks column context). Applies only when Unstructured stores `text_as_html` in element metadata — requires verification that `parse_html.py` copies this field.
- CQ-04: Fixes Bug #9 (abbreviation false-splits). Known limitation: a sentence ending with a single uppercase letter (rare) may not be split. This is an acceptable trade-off; true sentence-ending single letters are vanishingly rare in technical and legal prose.

---

### 5. Risks and ambiguities

| Risk | Checkpoint | Mitigation |
|------|-----------|------------|
| `elem.metadata.get("text_as_html")` may not be populated by `parse_html.py` | CQ-03 | Implementer MUST read `parse_html.py` element-to-`DocumentElement` conversion first; if the field is not copied, add it there. Fallback logic in `_handle_table` guarantees no regression if absent. |
| Mid-stream flush (CQ-01) may produce a final trailing chunk below `min_chars` | CQ-01 | Acceptable — the trailing chunk contains the genuine end-of-section content; forcing a merge would mix section content. |
| CQ-02 merge may join rows from logically separate tables if `element_index_start` is the same (PDF path hardcodes 0) | CQ-02 | The `table_id` key in PDF table chunk `metadata_json` is the primary group key; `element_index_start` is the fallback for HTML only. Spec requires checking `table_id` first. |
| BeautifulSoup parses only the first `<table>` tag | CQ-03 | If `text_as_html` wraps multiple nested tables, `soup.find("table")` returns the outermost. For typical HTML tables this is correct; deeply nested tables may lose inner structure. Acceptable limitation — rare and existing line-split fallback is no worse. |
| `_ABBREV_SET` false negatives for domain-specific abbreviations | CQ-04 | Set covers the most common cases; domain-specific ones (e.g., `Sec.`, `Art.` in legal docs) are not covered. A SHOULD note recommends extending the set per doc_type in a future checkpoint. |

---

### 6. Verdict

**APPROVABLE AS-IS**

---

Approve verdict?

---
---

## CQ-01 — Accumulator heading-boundary flush and target_chars mid-stream flush

**Root cause**: In `_build_raw_chunks()` (`chunker.py` lines 253–266), both `title` and `heading` branches execute `continue` before the accumulator flush check at line 269. Paragraphs from adjacent sections merge into one chunk carrying the first section's `heading_path`. Separately, `_ParaAccumulator.target_chars` is stored but never read, causing paragraph groups to grow to `max_chars` instead of `target_chars`.

**Files modified**: `src/rag/ingest/chunker.py`
**New files**: none
**Config changes**: none
**Tests**: `tests/test_cq01.py` (new)
**Commands**:
```
pytest tests/test_cq01.py -v
```

---

### Fix 1A — Flush accumulator before heading/title updates

| ID | Level | Requirement |
|----|-------|-------------|
| CQ01-M1 | MUST | In `_build_raw_chunks()`, in the `if spec_type == "title":` branch, insert the accumulator flush block as the FIRST statement of the branch body, BEFORE `heading_path = [elem.text.strip()]` |
| CQ01-M2 | MUST | In `_build_raw_chunks()`, in the `if spec_type == "heading":` branch, insert the accumulator flush block as the FIRST statement of the branch body, BEFORE `level = _infer_heading_level(elem)` |
| CQ01-M3 | MUST | The flush block in both M1 and M2 is identical: `if para_accum is not None: raw_chunks.extend(para_accum.flush(config)); para_accum = None` |
| CQ01-M4 | MUST | After the flush block, the existing heading_path update logic and `continue` are unchanged |
| CQ01-M5 | MUST | The existing flush at `# Flush paragraph accumulator if switching type` (original lines 268–271) MUST remain — it handles non-heading type transitions (e.g., paragraph → table, paragraph → code) |

**Exact before/after — `_build_raw_chunks()` title branch:**

```python
# BEFORE (line 253)
if spec_type == "title":
    heading_path = [elem.text.strip()]
    heading_levels = [0]
    continue

# AFTER
if spec_type == "title":
    if para_accum is not None:
        raw_chunks.extend(para_accum.flush(config))
        para_accum = None
    heading_path = [elem.text.strip()]
    heading_levels = [0]
    continue
```

**Exact before/after — `_build_raw_chunks()` heading branch:**

```python
# BEFORE (line 258)
if spec_type == "heading":
    level = _infer_heading_level(elem)
    while heading_levels and heading_levels[-1] >= level:
        heading_path.pop()
        heading_levels.pop()
    heading_path.append(elem.text.strip())
    heading_levels.append(level)
    continue

# AFTER
if spec_type == "heading":
    if para_accum is not None:
        raw_chunks.extend(para_accum.flush(config))
        para_accum = None
    level = _infer_heading_level(elem)
    while heading_levels and heading_levels[-1] >= level:
        heading_path.pop()
        heading_levels.pop()
    heading_path.append(elem.text.strip())
    heading_levels.append(level)
    continue
```

---

### Fix 1B — Target_chars mid-stream flush and `char_count` property

| ID | Level | Requirement |
|----|-------|-------------|
| CQ01-M6 | MUST | Add a `char_count` read-only property to `_ParaAccumulator` (after `__init__`) that returns `self._char_count` |
| CQ01-M7 | MUST | In the `if spec_type == "paragraph":` block in `_build_raw_chunks()`, insert a mid-stream flush check AFTER the `if para_accum is None: ...` branch and BEFORE `para_accum.add(elem, text_raw, text_norm)` |
| CQ01-M8 | MUST | The mid-stream flush check fires if and only if ALL three conditions hold: (1) `para_accum is not None`, (2) `para_accum.char_count >= min_chars`, (3) `para_accum.char_count + len(text_norm) > target_chars` |
| CQ01-M9 | MUST | When the check fires: (1) flush the current accumulator into `raw_chunks`, (2) create a NEW `_ParaAccumulator` using `current_heading` (the snapshot from line 273 — the heading active at this iteration, which reflects any headings updated since the previous accumulator was created), (3) assign the new accumulator to `para_accum` |
| CQ01-M10 | MUST | The new `_ParaAccumulator` is initialized with the same `doc_id`, `ckb_id`, `url_final`, `title`, `target_chars`, `max_chars`, `min_chars` as the original, but with the fresh `current_heading` |
| CQ01-M11 | MUST | After the mid-stream flush and new accumulator creation (or after the original `if para_accum is None` branch), call `para_accum.add(elem, text_raw, text_norm)` unconditionally — the element is always added |
| CQ01-M12 | MUST | `_ParaAccumulator.__init__()`, `add()`, and `flush()` are NOT modified beyond adding the `char_count` property in M6 |

**Exact before/after — paragraph block in `_build_raw_chunks()`:**

```python
# BEFORE (lines 342–349)
if spec_type == "paragraph":
    if para_accum is None:
        para_accum = _ParaAccumulator(
            current_heading, doc_id, ckb_id, url_final, title,
            target_chars, max_chars, min_chars
        )
    para_accum.add(elem, text_raw, text_norm)
    continue

# AFTER
if spec_type == "paragraph":
    if para_accum is None:
        para_accum = _ParaAccumulator(
            current_heading, doc_id, ckb_id, url_final, title,
            target_chars, max_chars, min_chars
        )
    elif (para_accum.char_count >= min_chars
          and para_accum.char_count + len(text_norm) > target_chars):
        raw_chunks.extend(para_accum.flush(config))
        para_accum = _ParaAccumulator(
            current_heading, doc_id, ckb_id, url_final, title,
            target_chars, max_chars, min_chars
        )
    para_accum.add(elem, text_raw, text_norm)
    continue
```

**Exact addition to `_ParaAccumulator` class (insert after `__init__`, before `add`):**

```python
@property
def char_count(self) -> int:
    return self._char_count
```

---

### Acceptance tests — CQ-01

| ID | Scenario | Assertion |
|----|----------|-----------|
| T01a | 2 paragraphs under `h2 "Section A"`, then `h2 "Section B"`, then 2 paragraphs (all paragraphs 200 chars each) | At least 2 chunks produced; the chunk(s) from Section A have `heading_path == ["Section A"]`; the chunk(s) from Section B have `heading_path == ["Section B"]`; no chunk has text from both sections |
| T01b | Title element followed by `h2 "Sub"` followed by 1 paragraph | Paragraph chunk has `heading_path == ["Sub"]` (not `[]`) |
| T01c | 8 paragraphs each 200 chars; config: `target_tokens=200` (→`target_chars=800`), `min_tokens=120` (→`min_chars=480`) | At least 2 chunks produced (800 chars × 2 = first 4 paragraphs flush at target, next 4 flush at end); each chunk ≤ `max_chars` |
| T01d | 2 paragraphs each 200 chars (total 400 chars); `target_chars=800`, `min_chars=480` | 1 chunk (total < min_chars, mid-stream check never fires, accumulator flushes at end) |
| T01e | `h2 "A"`, 1 para (200 chars), `h2 "B"`, 1 para (200 chars) — no other elements | 2 chunks; each with correct `heading_path`; accumulator flushed before each heading update |
| T01f | `h2 "A"`, 5 paras × 200 chars, `h2 "B"`, 5 paras × 200 chars; `target_chars=600`, `min_chars=480` | Section A produces ≥2 chunks all with `heading_path == ["A"]`; Section B produces ≥2 chunks all with `heading_path == ["B"]` |

---
---

## CQ-02 — Small-chunk merging for list_item and table_row

**Root cause**: Each `list_item` element and each text-line in `_handle_table()` produces one chunk regardless of size. A 10-item list produces 10 chunks of ~5–15 tokens each, far below `min_tokens=120`. Same problem in the PDF table path (`table_handler.py`) which also emits one chunk per row. No merging pass exists anywhere in the pipeline.

**Files modified**: `src/rag/ingest/chunker.py`
**New files**: none
**Config changes**: none (uses existing `chunking.min_tokens`, `chunking.max_tokens`, `token_estimation.chars_per_token`)
**Tests**: `tests/test_cq02.py` (new)
**Commands**:
```
pytest tests/test_cq02.py -v
```

---

### Requirements

| ID | Level | Requirement |
|----|-------|-------------|
| CQ02-M1 | MUST | Add function `_merge_small_chunks(chunks: List[ChunkRecord], min_chars: int, max_chars: int) -> List[ChunkRecord]` to `chunker.py`. The function MUST NOT mutate the input list |
| CQ02-M2 | MUST | Only `chunk_type` values `"list_item"` and `"table_row"` participate in merging. All other chunk types pass through unchanged and act as natural merge-group terminators |
| CQ02-M3 | MUST | Two adjacent chunks `A` (current) and `B` (next) are merge-eligible if and only if ALL of: (1) `A.chunk_type == B.chunk_type`, (2) `A.chunk_type in {"list_item", "table_row"}`, (3) `A.heading_path == B.heading_path` (list equality), (4) if `A.chunk_type == "table_row"`: the table group keys match (see M4), (5) `len(A.text_norm) < min_chars`, (6) `len(A.text_norm) + 1 + len(B.text_norm) <= max_chars` (the +1 accounts for the `"\n"` separator) |
| CQ02-M4 | MUST | Table group key for a chunk: `chunk.metadata_json.get("table_id")` if that key is present and non-`None`, otherwise `chunk.element_index_start`. Two `table_row` chunks have matching group keys if `_table_group_key(A) == _table_group_key(B)`. For `list_item` chunks the group key check (M3 condition 4) is unconditionally True (skipped) |
| CQ02-M5 | MUST | When merging `A` into `B` (absorbing B into A), produce a result with: `text_norm = A.text_norm + "\n" + B.text_norm`, `text_raw = A.text_raw + "\n" + B.text_raw`, `element_index_end = B.element_index_end`, `end_offset = B.end_offset`. All other fields (`chunk_id`, `doc_id`, `ckb_id`, `chunk_type`, `heading_path`, `active`, `page`, `element_index_start`, `start_offset`) taken from `A`. `metadata_json` is a shallow copy of `A.metadata_json` with key `"merged_count"` set to `A.metadata_json.get("merged_count", 1) + 1` |
| CQ02-M6 | MUST | Merging is greedy: after merging `A` with `B`, immediately check if the result is still merge-eligible with `C` (the next chunk); continue absorbing while M3 conditions hold |
| CQ02-M7 | MUST | A chunk that does NOT satisfy M3(5) (i.e., `len(A.text_norm) >= min_chars`) is emitted as-is; it is NOT a merge source but it does act as a group terminator (M2) |
| CQ02-M8 | MUST | A merge-eligible chunk `A` that has no following merge-eligible `B` (end of list, different type, different heading, different table, or would exceed max_chars) is emitted as-is — even if still below `min_chars`. The merge cannot synthesize content that does not exist |
| CQ02-M9 | MUST | `_merge_small_chunks()` is called in `chunk_document()` immediately AFTER the `if table_structures:` block (line 144 appends PDF table chunks) and BEFORE `# Step 6: Assign contiguous 0-based indices and IDs`. The call is: `raw_chunks = _merge_small_chunks(raw_chunks, min_chars, max_chars)` |
| CQ02-M10 | MUST | `_merge_small_chunks` does NOT require a `config` parameter — callers pass the already-computed `min_chars` and `max_chars` integers (both computed earlier in `chunk_document()`) |
| CQ02-S1 | SHOULD | `"merged_count"` in `metadata_json` reflects the total number of source chunks merged into the result; a chunk that was never merged has no `"merged_count"` key (omit the key, not `"merged_count": 1`) |

**Exact insertion point in `chunk_document()` (between current lines 144 and 146):**

```python
    raw_chunks.extend(table_chunks)

# NEW: merge undersized list_item and table_row chunks
raw_chunks = _merge_small_chunks(raw_chunks, min_chars, max_chars)

# Step 6: Assign contiguous 0-based indices and IDs
```

**Algorithm sketch for `_merge_small_chunks` (non-normative, implementer may deviate if requirements are met):**

```python
def _merge_small_chunks(
    chunks: List[ChunkRecord],
    min_chars: int,
    max_chars: int,
) -> List[ChunkRecord]:
    result = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type not in ("list_item", "table_row"):
            result.append(chunk)
            i += 1
            continue
        # Greedy merge loop
        while i + 1 < len(chunks):
            nxt = chunks[i + 1]
            if not _merge_eligible(chunk, nxt, min_chars, max_chars):
                break
            chunk = _do_merge(chunk, nxt)
            i += 1
        result.append(chunk)
        i += 1
    return result
```

where `_merge_eligible` implements M3 and `_do_merge` implements M5. Both are private helpers. They MAY be inlined rather than separate functions if the implementer prefers.

---

### Acceptance tests — CQ-02

| ID | Scenario | Assertion |
|----|----------|-----------|
| T02a | 10 `list_item` chunks each 48 chars; `min_chars=480`, `max_chars=3200` | ≤2 chunks total; all `chunk_type == "list_item"`; each result `len(text_norm) <= max_chars`; `"merged_count"` key present on merged results |
| T02b | 5 `list_item` chunks (40 chars, heading A), then 5 `list_item` chunks (40 chars, heading B) | 2 result chunks, one per heading; no cross-section merge |
| T02c | `list_item` (40 chars) immediately followed by `table_row` (40 chars) | 2 separate chunks — type mismatch prevents merge |
| T02d | `list_item` (600 chars), then `list_item` (40 chars) — same heading | First emitted unchanged (≥min_chars, not a merge source); second emitted as-is (no preceding small chunk to grow into) |
| T02e | 5 `table_row` chunks from table A (`element_index_start=1`, no `table_id` key), 5 `table_row` chunks from table B (`element_index_start=2`, no `table_id` key), same heading | 2 result chunks — group keys differ, no cross-table merge |
| T02f | 5 `table_row` chunks with `metadata_json={"table_id": "t1"}` (40 chars each), then 5 with `metadata_json={"table_id": "t2"}` (40 chars each), all `element_index_start=0` | 2 result chunks — `table_id` used as group key, no cross-table merge |
| T02g | 10 `list_item` chunks each 100 chars; `min_chars=480`, `max_chars=350` | Chunks too large individually once merged: 100+1+100 = 201 ≤ 350 → merge pairs; 201+1+100 = 302 ≤ 350 → continue if possible; assert none exceed max_chars |
| T02h | 1 `list_item` chunk (40 chars); no other chunks | 1 chunk unchanged (no adjacent chunk to merge with) |

---
---

## CQ-03 — HTML table key-value formatting from text_as_html

**Root cause**: `_handle_table()` splits an HTML table's plain-text representation by newline, producing one bare `table_row` chunk per line with no column-header context. The PDF table path (`table_handler.py`) already formats rows as `"Header1: val1 | Header2: val2"`. The HTML path does not, making HTML table retrieval significantly worse.

**Files modified**: `src/rag/ingest/chunker.py`
**New files**: none
**Config changes**: none
**Tests**: `tests/test_cq03.py` (new)
**Dependencies**: `beautifulsoup4` — transitive via `unstructured`; verify it is importable at implement time. If not listed in `pyproject.toml`, add it explicitly.
**Commands**:
```
pytest tests/test_cq03.py -v
```

---

### Pre-implementation check (MUST verify before writing code)

| ID | Level | Requirement |
|----|-------|-------------|
| CQ03-PRE1 | MUST | Read `src/rag/ingest/parse_html.py` to confirm that `DocumentElement.metadata` contains `"text_as_html"` for `Table`-type elements. If `parse_html.py` converts Unstructured's `Element.metadata.text_as_html` to the dict, the key name MUST match exactly. If the field is absent, add `"text_as_html": getattr(elem.metadata, "text_as_html", None)` (or equivalent) to the `DocumentElement` metadata dict in `parse_html.py` as part of CQ-03 implementation |
| CQ03-PRE2 | MUST | Confirm `from bs4 import BeautifulSoup` does not raise `ImportError` in the project environment. If it does, add `beautifulsoup4` to `pyproject.toml` dependencies |

---

### Requirements

| ID | Level | Requirement |
|----|-------|-------------|
| CQ03-M1 | MUST | In `_handle_table()`, at the top of the function body (after `text = elem.text or ""`), add: `text_as_html = (elem.metadata or {}).get("text_as_html") or ""` |
| CQ03-M2 | MUST | If `text_as_html` is non-empty, attempt the HTML-structured extraction path (M3–M10). If extraction succeeds and produces ≥1 formatted row, return those rows as `table_row` chunks (plus any caption chunk from M11) WITHOUT falling through to the line-split logic |
| CQ03-M3 | MUST | HTML extraction: inside a `try/except ImportError` block, import `from bs4 import BeautifulSoup`. On `ImportError`, log `logger.warning("beautifulsoup4 not available; falling back to line-split for table")` and fall through to line-split |
| CQ03-M4 | MUST | Parse: `soup = BeautifulSoup(text_as_html, "html.parser"); tbl = soup.find("table")`. If `tbl is None`, fall through to line-split |
| CQ03-M5 | MUST | Extract rows: `rows = tbl.find_all("tr")`. If `len(rows) == 0`, fall through to line-split |
| CQ03-M6 | MUST | Detect headers: if `rows[0].find("th")` is not None, then `headers = [th.get_text(separator=" ", strip=True) for th in rows[0].find_all("th")]` and `data_rows = rows[1:]`. Otherwise `headers = []` and `data_rows = rows` |
| CQ03-M7 | MUST | For each row `r` in `data_rows`: extract `cells = [cell.get_text(separator=" ", strip=True) for cell in r.find_all(["td", "th"])]`. If `cells` is empty, skip the row. If `headers` is non-empty, pad `cells` with `""` on the right or truncate on the right to match `len(headers)` |
| CQ03-M8 | MUST | Format the row text: if `headers` non-empty: `row_text = " | ".join(f"{h}: {v}" for h, v in zip(headers, cells))`. If `headers` empty: `row_text = " | ".join(c for c in cells if c)`. Strip `row_text`; skip if empty after strip |
| CQ03-M9 | MUST | Truncate `row_text` to `max_chars - 3` with `"..."` appended if `len(row_text) > max_chars`; set `metadata_json["truncated"] = True` on that chunk |
| CQ03-M10 | MUST | Emit each formatted row as a `table_row` chunk using `_make_chunk(row_text, row_text, "table_row", heading_path, elem, doc_id, ckb_id, url_final, title, config)` |
| CQ03-M11 | MUST | Caption detection is UNCHANGED: still operates on `text_norm` (the element's `.text` field, normalized). The existing `_TABLE_NUMBER_RE` check on the first line of `text_norm` runs BEFORE the HTML extraction path. If a caption is found, emit it as a `table_caption` chunk and proceed with either the HTML-extraction or line-split path for data rows. The HTML extraction is never responsible for caption detection |
| CQ03-M12 | MUST | If the HTML extraction produces 0 formatted rows (all rows were empty after stripping), fall through to the existing line-split logic |
| CQ03-M13 | MUST | The existing line-split logic (current `_handle_table` body) is completely unchanged and serves as the fallback for all cases where HTML extraction is not applicable or fails |
| CQ03-S1 | SHOULD | `logger.debug("table kv_extraction: %d headers, %d data_rows for elem %s", len(headers), len(data_rows), elem.element_id)` when HTML extraction path is taken |

**Structural change to `_handle_table()` (non-normative sketch):**

```python
def _handle_table(elem, heading_path, doc_id, ckb_id, url_final, title, max_chars, config):
    text = elem.text or ""
    text_norm = _normalize_chunk_text(text)
    lines = [l for l in text_norm.split("\n") if l.strip()]

    if not lines:
        return []

    chunks = []

    # Caption detection (UNCHANGED — always on text_norm)
    caption_text = ""
    data_lines = lines
    m = _TABLE_NUMBER_RE.match(lines[0])
    if m or lines[0].lower().startswith("table"):
        caption_text = lines[0]
        data_lines = lines[1:]
    if caption_text:
        cap_chunk = _make_chunk(caption_text, caption_text, "table_caption", ...)
        if m:
            cap_chunk.metadata_json["citation_anchors"]["table_number"] = f"Table {m.group(2)}"
        chunks.append(cap_chunk)

    # NEW: HTML-structured extraction
    text_as_html = (elem.metadata or {}).get("text_as_html") or ""
    if text_as_html:
        html_rows = _extract_html_table_rows(text_as_html, elem, heading_path,
                                             doc_id, ckb_id, url_final, title,
                                             max_chars, config)
        if html_rows:
            chunks.extend(html_rows)
            return chunks if chunks else [fallback_chunk]

    # EXISTING line-split fallback (unchanged)
    for line in data_lines:
        ...
```

where `_extract_html_table_rows` is a private helper (or inlined) implementing M3–M10.

---

### Acceptance tests — CQ-03

| ID | Scenario | Assertion |
|----|----------|-----------|
| T03a | Table element with `metadata["text_as_html"] = "<table><tr><th>Name</th><th>Age</th></tr><tr><td>Alice</td><td>30</td></tr></table>"` | 1 `table_row` chunk; `text_norm == "Name: Alice \| Age: 30"` |
| T03b | Table element with `metadata["text_as_html"] = "<table><tr><td>Alice</td><td>30</td></tr></table>"` (no `<th>`) | 1 `table_row` chunk; `text_norm == "Alice \| 30"` |
| T03c | Table element with no `"text_as_html"` key in metadata | Falls through to line-split; output identical to current behavior |
| T03d | Table element with `text_as_html` containing no `<table>` tag | Falls through to line-split; no exception raised |
| T03e | Table element with `text_as_html`; first line of `text.text` matches `_TABLE_NUMBER_RE` ("Table 1: Results") | `table_caption` chunk emitted first; `table_row` chunks follow with key-value format |
| T03f | Table with 5 data rows and 3 headers | 5 `table_row` chunks; each formatted as `"H1: v1 \| H2: v2 \| H3: v3"` |
| T03g | Row with fewer cells than headers | Missing cells padded with `""`: `"H1: v1 \| H2: \| H3: "` |
| T03h | Row text exceeds `max_chars` after key-value formatting | Text truncated to `max_chars - 3 + "..."`, `metadata_json["truncated"] = True` |

---
---

## CQ-04 — Sentence boundary false-split on abbreviations

**Root cause**: `_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z\d"\u201c([])')` has no awareness of abbreviations. It splits at "Dr. Smith", "Fig. 3", "e.g. The", "U.S. forces", "No. 1" wherever the pattern `.` + whitespace + uppercase/digit occurs. Oversized paragraph and blockquote splits produce semantically incoherent chunk boundaries in technical and legal text.

**Files modified**: `src/rag/ingest/chunker.py`
**New files**: none
**Config changes**: none
**Tests**: `tests/test_cq04.py` (new)
**Commands**:
```
pytest tests/test_cq04.py -v
```

---

### Requirements

| ID | Level | Requirement |
|----|-------|-------------|
| CQ04-M1 | MUST | Add module-level constant `_ABBREV_SET: frozenset` immediately after the `_SENTENCE_END` definition (line 70). Value: `frozenset({"dr", "mr", "mrs", "ms", "prof", "rev", "gen", "col", "sgt", "ave", "blvd", "st", "vs", "etc", "cf", "fig", "figs", "eq", "eqs", "no", "vol", "ch", "pp", "para", "ed", "eds", "trans", "approx", "dept", "gov", "sen", "rep", "corp", "ltd", "inc", "co", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec"})` — all lowercase, no trailing periods |
| CQ04-M2 | MUST | Add module-level pattern `_MID_ABBREV_RE: re.Pattern` immediately after `_ABBREV_SET`: `re.compile(r'^[a-z](\.[a-z])+\.?$')` — matches abbreviations with internal dots such as `e.g.`, `i.e.`, `n.b.`, `a.k.a.`, `u.s.` |
| CQ04-M3 | MUST | Add function `_split_sentences_safe(text: str) -> List[str]` to `chunker.py`. The function MUST: (1) on empty `text`, return `[""]`; (2) find all regex matches: `matches = list(_SENTENCE_END.finditer(text))`; (3) if `matches` is empty, return `[text]`; (4) for each match `m`, extract the preceding word: `prev_tokens = text[:m.start()].split()`, `preceding_word = prev_tokens[-1] if prev_tokens else ""`; (5) strip any trailing punctuation from `preceding_word` to get `stem = preceding_word.rstrip(".!?,;:'\"")` ; (6) classify as a false-split if ANY of: (a) `stem.lower() in _ABBREV_SET`, (b) `len(stem) == 1` (single letter — initial, e.g. "J"), (c) `_MID_ABBREV_RE.match(preceding_word.lower()) is not None`; (7) collect only non-false-split matches as `valid_splits`; (8) if `valid_splits` is empty, return `[text]`; (9) split `text` at valid split positions and return stripped non-empty substrings |
| CQ04-M4 | MUST | In step (9), the split is performed at the whitespace matched by `_SENTENCE_END`. For each valid match `m`, the text before `m.start()` forms one fragment and the text from `m.end()` forms the start of the next fragment. Precisely: accumulate fragments as `text[prev_end:m.start()].strip()` (stripping trailing whitespace); after all valid splits, append `text[last_m_end:].strip()`. Filter out empty strings from the result |
| CQ04-M5 | MUST | Replace the single call `sentences = _SENTENCE_END.split(text_norm)` in `_split_at_sentences()` (line 607) with `sentences = _split_sentences_safe(text_norm)`. No other changes to `_split_at_sentences()` |
| CQ04-M6 | MUST | `_split_sentences_safe` MUST NOT raise exceptions for any input including empty strings, strings with no sentence boundaries, or strings with only abbreviation periods |
| CQ04-M7 | MUST | The existing `if len(sentences) <= 1:` check at line 608 of `_split_at_sentences()` remains unchanged — it still catches the single-element list case correctly since `_split_sentences_safe` returns `[text]` when no valid splits exist |
| CQ04-S1 | SHOULD | Add inline comment to `_ABBREV_SET`: `# Abbreviation stems — words followed by "." that do NOT end a sentence` |
| CQ04-S2 | SHOULD | Add inline comment to `_MID_ABBREV_RE`: `# Matches abbreviations with internal dots: e.g., i.e., n.b., u.s., a.k.a.` |

**Known limitation (document in code comment on `_ABBREV_SET`)**: A sentence ending with a single uppercase letter (e.g., "She received grade A. The course ended.") will not be split due to condition M3(6b). Single-letter sentence-ending abbreviations (initials) are far more common than sentences ending with a single capital letter; the false-negative is accepted.

**Exact insertion in `chunker.py` (after line 70 `_SENTENCE_END = ...`):**

```python
# Abbreviation stems — words followed by "." that do NOT end a sentence
_ABBREV_SET: frozenset = frozenset({
    "dr", "mr", "mrs", "ms", "prof", "rev", "gen", "col", "sgt",
    "ave", "blvd", "st", "vs", "etc", "cf",
    "fig", "figs", "eq", "eqs", "no", "vol", "ch", "pp", "para",
    "ed", "eds", "trans", "approx", "dept",
    "gov", "sen", "rep", "corp", "ltd", "inc", "co",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
})

# Matches abbreviations with internal dots: e.g., i.e., n.b., u.s., a.k.a.
_MID_ABBREV_RE: re.Pattern = re.compile(r'^[a-z](\.[a-z])+\.?$')
```

**Exact change in `_split_at_sentences()`:**

```python
# BEFORE (line 607)
sentences = _SENTENCE_END.split(text_norm)

# AFTER
sentences = _split_sentences_safe(text_norm)
```

---

### Acceptance tests — CQ-04

| ID | Input text | Expected `_split_sentences_safe` result |
|----|-----------|----------------------------------------|
| T04a | `"Dr. Smith arrived. He spoke well."` | `["Dr. Smith arrived.", "He spoke well."]` — split only after "arrived." |
| T04b | `"Fig. 3 shows the results. The data confirms."` | `["Fig. 3 shows the results.", "The data confirms."]` |
| T04c | `"See e.g. the following items. They are listed."` | `["See e.g. the following items.", "They are listed."]` |
| T04d | `"U.S. forces withdrew. NATO confirmed."` | `["U.S. forces withdrew.", "NATO confirmed."]` — "U.S." matched by `_MID_ABBREV_RE` |
| T04e | `"J. R. Smith said hello. He was kind."` | `["J. R. Smith said hello.", "He was kind."]` — single-letter initials skipped |
| T04f | `"No. 1 rule applies. Rule 2 follows."` | `["No. 1 rule applies.", "Rule 2 follows."]` |
| T04g | `"First sentence. Second sentence."` | `["First sentence.", "Second sentence."]` — no abbreviation, split correctly |
| T04h | `"Only one sentence here."` | `["Only one sentence here."]` — single element returned |
| T04i | `""` (empty string) | `[""]` |
| T04j | Integration: call `_split_at_sentences()` on a 4000-char paragraph containing "Dr. Smith" and "Fig. 3" — verify no splits at those positions, splits only at genuine sentence ends | Chunks contain complete sentences including abbreviation context |

---
---

## Integration note

After all four CQ checkpoints are implemented and tested in isolation, run the CP-14 integration test to confirm no regressions in the full Phase 1 pipeline:

```
pytest tests/test_cp14_integrate.py -v
```

If CP-14 Ollama/Qdrant services are not available, confirm at minimum:

```
pytest tests/ -v -k "not integrate" --ignore=tests/test_cpfr2.py
```

The CQ checkpoints do not change any public interfaces, config schema, SQLite schema, or Qdrant schema. No migration is required.

---

## Summary table

| CP | Type | File(s) | Bug fixed | Est. test file |
|----|------|---------|-----------|----------------|
| CQ-01 | BUILD | `chunker.py` | Bug #7 (heading flush) + target_chars gap | `tests/test_cq01.py` |
| CQ-02 | BUILD | `chunker.py` | Bug #2 + Bug #8 + Bug #10 (undersized list/table row chunks) | `tests/test_cq02.py` |
| CQ-03 | BUILD | `chunker.py` (+ possibly `parse_html.py`) | Bug #12 (HTML table no column context) | `tests/test_cq03.py` |
| CQ-04 | BUILD | `chunker.py` | Bug #9 (abbreviation false-splits) | `tests/test_cq04.py` |
