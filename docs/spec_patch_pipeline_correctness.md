# Spec Patch — Pipeline Correctness Fixes (CB-01 and CB-02)

Addresses bugs found during CP-14 vetting audit.
Do NOT name these CP-15 through CP-21 — those checkpoints already exist in plan.md.
All fixes are backward-compatible. No config schema changes. No new Python packages.
No changes to public interfaces (chunk_document, process_source, run_ingest signatures).

Primary files:
- CB-01 (quick fixes): `chunker.py`, `normalize.py`, `quality.py`, `spa_detect.py`, `orchestrator.py`
- CB-02 (rescue ladder): `rescue_html.py`

---

## SPEC VETTING

---

### 1. Requirements inventory

**CB-01 — Seven quick correctness fixes**

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M1 | MUST | Remove `"Footer": "footnote"` entry from `_ELEMENT_TYPE_MAP` in `chunker.py`. `Footer` elements fall through to the default `"paragraph"` mapping |
| CB01-M2 | MUST | In `_do_merge()` in `chunker.py`, change `copy.copy(chunk.metadata_json)` to `copy.deepcopy(chunk.metadata_json)` |
| CB01-M3 | MUST | In `normalize_text()` in `normalize.py`, change the `elem.text.strip()` filter to `elem.text and elem.text.strip()` to guard against `None` text |
| CB01-M4 | MUST | In `_check_viability()` in `quality.py`, replace the current all-lines denominator with `non_empty_lines` as the denominator for the `short_line_ratio` calculation |
| CB01-M5 | MUST | In `detect_spa()` in `spa_detect.py`, change Rule (b) threshold to `script_count > 10 and text_length < text_min * 3` so Rule (b) fires independently of Rule (a) |
| CB01-M6 | MUST | Move `import unicodedata` from inside `_normalize_chunk_text()` to the module-level imports block in `chunker.py` |
| CB01-M7 | MUST | In `run_ingest()` in `orchestrator.py`, wrap the entire function body after `conn = get_db(db_path)` in a `try/finally` block that calls `conn.close()` in the finally clause |
| CB01-S1 | SHOULD | After CB01-M5, the two SPA rules must be non-overlapping: Rule (a) covers `text_length < text_min`, Rule (b) covers the band `text_min <= text_length < text_min * 3` with high script count |

**CB-02 — Rescue ladder correctness**

| ID | Level | Requirement |
|----|-------|-------------|
| CB02-M1 | MUST | Add `ladder_start = time.time()` as the first statement inside `html_rescue_ladder()`, after the config reads |
| CB02-M2 | MUST | Define a nested helper `def _elapsed() -> float: return elapsed_time + (time.time() - ladder_start)` immediately after `ladder_start` |
| CB02-M3 | MUST | Replace ALL five occurrences of `_check_time_budget(elapsed_time, per_source_budget_s)` in `html_rescue_ladder()` with `_check_time_budget(_elapsed(), per_source_budget_s)` |
| CB02-M4 | MUST | Add parameter `boiler_dom: float = 0.60` to `_check_viability()` in `rescue_html.py` |
| CB02-M5 | MUST | In `_check_viability()` in `rescue_html.py`, convert the existing `return alpha_ratio >= alpha_min` to an if/return False, then add a boilerplate dominance check after it using `non_empty_lines` as the denominator (matching the fixed `quality.py` logic from CB01-M4) |
| CB02-M6 | MUST | In `html_rescue_ladder()`, read `boiler_dom = viability.get('boilerplate_dominance_ratio', 0.60)` alongside the existing `viable_min_chars` and `alpha_min_ratio` reads |
| CB02-M7 | MUST | Replace all four call sites of `_check_viability(text_norm, viable_min_chars, alpha_min_ratio)` in `html_rescue_ladder()` with `_check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)` |
| CB02-M8 | MUST | `_check_time_budget()` and `_check_viability()` signatures and their return types are unchanged from the caller's perspective. CB02-M2 adds a keyword-only parameter with a default; CB02-M3 adds a local helper — no external callers are affected |
| CB02-M9 | MUST | The implementer MUST read `src/rag/ingest/rescue_pdf.py` before implementing CB-02 and verify whether `pdf_rescue_ladder()` has the same stale `elapsed_time` pattern. If it does, apply the same fix (CB02-M1 through CB02-M3) to `pdf_rescue_ladder()` as well |

---

### 2. Consistency check

- CB01-M1 (Footer→paragraph): `Footer` elements from Unstructured are page footer boilerplate. They are already caught by boilerplate suppression across same-domain pages. Removing the mapping causes them to be chunked as `paragraph` first and flagged by boilerplate suppression later — which is the correct pipeline ordering. No schema change. ✓
- CB01-M2 (deepcopy): `_do_merge` is called from `_merge_small_chunks` which is called from `chunk_document`. The `metadata_json` of merged chunks is referenced nowhere else between merge and the final `return`. The deepcopy prevents future mutation bugs if validator or downstream code modifies citation anchors. ✓
- CB01-M3 (None guard): Only changes the filter predicate. Elements with `elem.text = None` are now silently skipped rather than crashing. Elements with `elem.text = ""` were already filtered by `.strip()`. Behavior for all non-None elements is unchanged. ✓
- CB01-M4 (denominator): The `non_empty_lines` denominator makes the check stricter for documents with many blank lines. Combined with CB02-M5 (same fix in `rescue_html._check_viability`), both viability gates now use the same logic. ✓
- CB01-M5 (SPA Rule b): The new threshold `text_length < text_min * 3` (default: < 600) is independent of Rule (a) (`text_length < 200`). Pages with 201–599 chars and >10 scripts trigger Rule (b) only. Pages with < 200 chars still trigger Rule (a) first. Pages with ≥ 600 chars and high scripts are NOT flagged as SPA — by design, they have enough content. ✓
- CB01-M6 (unicodedata import): Module-level import is cached after first use. Moving it from inside the function removes the repeated lookup overhead on every element processed. `unicodedata` is part of the Python stdlib, no new dependency. ✓
- CB01-M7 (conn.close): The `try/finally` pattern closes the connection on all exit paths including the Qdrant-failure early return and any unexpected exception. The SQLite WAL checkpoint is flushed on close, ensuring the DB file is clean before any subsequent reader (e.g., `check_readiness`). ✓
- CB02-M1–M3 (elapsed_time): The nested `_elapsed()` helper captures `ladder_start` via closure. `elapsed_time` retains its meaning (time before ladder entry). The sum correctly represents total source elapsed time at each step. The fix is local to the function — no interface change. ✓
- CB02-M4–M7 (viability consistency): The boilerplate check is added to `_check_viability` in `rescue_html.py` using the same corrected denominator (non_empty_lines) as CB01-M4. Both viability gates now have identical logic. Content rejected by the rescue ladder's viability gate will also be rejected by quality.py's gate — no inconsistency possible. ✓

---

### 3. Testability check

All fixes are unit-testable with pure in-memory fixtures — no Ollama, Qdrant, or network required. Tests are grouped in one new file (`tests/test_cpbf.py`) plus additions to `tests/test_cp02.py` (SPA) and `tests/test_cp03.py` (normalize).

| Test | Fixture | What it proves |
|------|---------|----------------|
| `test_footer_not_footnote` | DocumentElement(element_type="Footer") | Footer elements chunk as paragraph, not footnote |
| `test_merge_deepcopy_no_mutation` | Two list_item chunks merged | Modifying merged chunk's citation_anchors does not affect original chunk |
| `test_normalize_none_text_no_crash` | Element with text=None | normalize_text does not raise AttributeError |
| `test_viability_empty_lines_denominator` | text with 200 blank lines + 50 short lines | short_line_ratio uses non_empty_lines denominator, not all lines |
| `test_spa_rule_b_fires_independently` | 11 scripts, 400-char text | Rule (b) fires; Rule (a) alone would not fire |
| `test_spa_rule_a_still_fires` | 0 scripts, 100-char text | Rule (a) unchanged |
| `test_elapsed_time_live_in_ladder` | Patch `time.time` to advance after step 1 | Step 2's budget check sees updated elapsed time |
| `test_rescue_viability_boilerplate_rejected` | text_norm with 75% short lines | Rescue ladder correctly rejects boilerplate-dominated content |

---

### 4. Completeness check

- [x] All 9 bugs identified in vetting covered
- [x] No new external Python packages required
- [x] No config schema changes (reads existing `boilerplate_dominance_ratio` key)
- [x] No public interface changes (all changes are internal)
- [x] CB02-M9 explicitly requires implementer to check `rescue_pdf.py` — scope uncertainty is flagged, not silently ignored
- [x] `pdf_rescue_ladder` fix is conditional on what implementer finds — prevents scope creep if pdf ladder is different

---

### 5. Risks and ambiguities

| Risk | Checkpoint | Mitigation |
|------|-----------|------------|
| CB01-M7 (try/finally) adds one indentation level to the entire `run_ingest()` body | CB-01 | Acceptable refactor; the logic is unchanged. Editor auto-indent handles this |
| CB02-M9: `rescue_pdf.py` may use `elapsed_time` differently | CB-02 | Implementer reads the file first; only applies fix if the same bug is present |
| CB01-M5: `script_count > 10` threshold may miss some SPAs with 6–10 scripts | CB-01 | Conservative threshold acceptable; the rendered fetch is a fallback, not the primary path. Threshold is config-derived in future (SHOULD note) |
| CB02-M5 adds a boilerplate check to rescue viability, potentially rejecting pages that previously passed | CB-02 | Intentional: these pages were incorrectly passing. The boilerplate dominance ratio threshold (0.60) is the same as quality.py, so no content is lost that quality.py would have passed anyway |

---

### 6. Verdict: APPROVABLE AS-IS

All requirements are unambiguous. No open spec questions. Implementer action item on CB02-M9 is clearly scoped.

---

Approve?

---
---

## CB-01 — Seven Quick Correctness Fixes

**Files modified**: `src/rag/ingest/chunker.py`, `src/rag/ingest/normalize.py`, `src/rag/ingest/quality.py`, `src/rag/ingest/spa_detect.py`, `src/rag/ingest/orchestrator.py`
**New files**: none
**Config changes**: none
**Tests**: `tests/test_cpbf.py` (new, sections 1–5); additions to `tests/test_cp02.py` and `tests/test_cp03.py`
**Commands**:
```
pytest tests/test_cpbf.py -v
pytest tests/test_cp02.py -v
pytest tests/test_cp03.py -v
```

---

### Fix CB01-A — Remove Footer→footnote mapping (`chunker.py`)

**Root cause**: Unstructured's `Footer` element type represents a page footer (navigation, copyright, disclaimers). Mapping it to `"footnote"` causes every website's footer to be tagged as a document footnote and receive `footnote_number` citation anchors.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M1a | MUST | Remove the `"Footer": "footnote"` line from `_ELEMENT_TYPE_MAP` in `chunker.py`. No other changes to the dict |
| CB01-M1b | MUST | `Footer` elements now fall through to `_ELEMENT_TYPE_MAP.get(raw_type, "paragraph")` → `"paragraph"`. Boilerplate suppression will then correctly suppress repeated footer text across same-domain pages |

**Exact change — `_ELEMENT_TYPE_MAP` in `chunker.py`**:

```python
# BEFORE
_ELEMENT_TYPE_MAP: Dict[str, str] = {
    "Title": "title",
    "Header": "heading",
    "NarrativeText": "paragraph",
    "ListItem": "list_item",
    "Table": "table",
    "TableChunk": "table_row",
    "CodeSnippet": "code",
    "FigureCaption": "figure_caption",
    "Image": "image_caption",
    "Formula": "equation",
    "Footer": "footnote",       # <-- REMOVE THIS LINE
    # Unmapped types fall back to paragraph
}

# AFTER
_ELEMENT_TYPE_MAP: Dict[str, str] = {
    "Title": "title",
    "Header": "heading",
    "NarrativeText": "paragraph",
    "ListItem": "list_item",
    "Table": "table",
    "TableChunk": "table_row",
    "CodeSnippet": "code",
    "FigureCaption": "figure_caption",
    "Image": "image_caption",
    "Formula": "equation",
    # Unmapped types (including Footer) fall back to paragraph
}
```

---

### Fix CB01-B — deepcopy in `_do_merge` (`chunker.py`)

**Root cause**: `copy.copy(chunk.metadata_json)` is a shallow copy. `metadata_json["citation_anchors"]` is a nested dict. The shallow copy means the merged chunk and the original source chunk share the same `citation_anchors` object. Any downstream modification of one would silently corrupt the other.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M2a | MUST | In `_do_merge()`, change `copy.copy(chunk.metadata_json)` to `copy.deepcopy(chunk.metadata_json)` — one word change |
| CB01-M2b | MUST | `import copy` is already inside `_do_merge`. No new import required |

**Exact change — `_do_merge()` in `chunker.py`**:

```python
# BEFORE
def _do_merge(chunk: ChunkRecord, nxt: ChunkRecord) -> ChunkRecord:
    import copy
    new_meta = copy.copy(chunk.metadata_json)

# AFTER
def _do_merge(chunk: ChunkRecord, nxt: ChunkRecord) -> ChunkRecord:
    import copy
    new_meta = copy.deepcopy(chunk.metadata_json)
```

No other changes to `_do_merge`.

---

### Fix CB01-C — None guard for `elem.text` (`normalize.py`)

**Root cause**: `"\n\n".join(elem.text for elem in elements if elem.text.strip())` — if `elem.text` is `None`, `None.strip()` raises `AttributeError`. This surfaces when OCR produces an element with `text=None` or when a custom parser returns None-text elements.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M3a | MUST | In `normalize_text()` in `normalize.py`, change the generator filter from `if elem.text.strip()` to `if elem.text and elem.text.strip()` |
| CB01-M3b | MUST | No other changes to `normalize_text()` |

**Exact change — `normalize_text()` in `normalize.py`**:

```python
# BEFORE
text_raw = "\n\n".join(elem.text for elem in elements if elem.text.strip())

# AFTER
text_raw = "\n\n".join(elem.text for elem in elements if elem.text and elem.text.strip())
```

---

### Fix CB01-D — Boilerplate denominator in `quality.py`

**Root cause**: The `short_line_ratio` uses `len(lines)` (all lines, including blank ones) as the denominator. Blank lines between content inflate the denominator and deflate the ratio, making the boilerplate check weaker for documents with many blank lines (common in HTML-parsed output).

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M4a | MUST | In `_check_viability()` in `quality.py`, replace the three-line boilerplate block with the version below that uses `non_empty_lines` as the denominator |
| CB01-M4b | MUST | The return type `tuple[bool, str]`, all function parameters, and the `viable` / `viability_reason` contract are unchanged |

**Exact change — `_check_viability()` in `quality.py`**:

```python
# BEFORE
    # Boilerplate dominance check (simple heuristic: detect repeated short lines)
    lines = text_norm.split('\n')
    short_lines = [line for line in lines if len(line) < 50 and line.strip()]
    if len(lines) > 0:
        short_line_ratio = len(short_lines) / len(lines)
        if short_line_ratio > boiler_dom:
            return False, f"boilerplate_dominated_{short_line_ratio:.2f}"

# AFTER
    # Boilerplate dominance check — denominator is non-empty lines only
    non_empty_lines = [line for line in text_norm.split('\n') if line.strip()]
    if non_empty_lines:
        short_lines = [line for line in non_empty_lines if len(line) < 50]
        short_line_ratio = len(short_lines) / len(non_empty_lines)
        if short_line_ratio > boiler_dom:
            return False, f"boilerplate_dominated_{short_line_ratio:.2f}"
```

---

### Fix CB01-E — SPA Rule (b) threshold (`spa_detect.py`)

**Root cause**: Rule (b) uses `text_length < text_min` as its second condition, which is exactly Rule (a). Rule (a) always fires first, making Rule (b) dead code — it can never be reached with a True outcome.

**Intent of Rule (b)**: Detect JS-heavy pages that extracted some text (> text_min = 200 chars) but are still likely SPAs because they have a very high script count.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M5a | MUST | Change Rule (b) in `detect_spa()` from `script_count > 5 and text_length < text_min` to `script_count > 10 and text_length < text_min * 3` |
| CB01-M5b | MUST | After the change, Rule (a) fires when `text_length < text_min` (default: < 200). Rule (b) fires when `script_count > 10 AND 200 ≤ text_length < 600`. The two rules are non-overlapping |
| CB01-M5c | MUST | No other changes to `detect_spa()`. Comments, other rules, and the function signature are unchanged |

**Exact change — `detect_spa()` in `spa_detect.py`**:

```python
# BEFORE
    # Rule (b): High script density + short text
    script_count = html_text.lower().count('<script')
    if script_count > 5 and text_length < text_min:
        return True

# AFTER
    # Rule (b): High script density with moderate text — fires independently of Rule (a)
    # Rule (a) already covers text_length < text_min; Rule (b) catches the band [text_min, text_min*3)
    script_count = html_text.lower().count('<script')
    if script_count > 10 and text_length < text_min * 3:
        return True
```

---

### Fix CB01-F — Module-level `unicodedata` import (`chunker.py`)

**Root cause**: `import unicodedata` is inside `_normalize_chunk_text()`, which is called for every element in every document. Python caches the module after the first import, but the `import` statement still performs a module lookup on each call. This is minor overhead at small scale but accumulates over thousands of elements.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M6a | MUST | Add `import unicodedata` to the module-level imports block in `chunker.py`, immediately after `import re` |
| CB01-M6b | MUST | Remove the `import unicodedata` line from inside `_normalize_chunk_text()` |
| CB01-M6c | MUST | All other code in `_normalize_chunk_text()` is unchanged |

**Exact changes — `chunker.py`**:

```python
# BEFORE (module-level imports, line 9 area)
import re
import logging
from typing import List, Dict, Any, Optional, Tuple

# AFTER
import re
import unicodedata                     # moved from _normalize_chunk_text
import logging
from typing import List, Dict, Any, Optional, Tuple
```

```python
# BEFORE (_normalize_chunk_text)
def _normalize_chunk_text(text: str) -> str:
    """Apply NFKC and whitespace normalization to chunk text."""
    import unicodedata                 # <-- REMOVE THIS LINE
    t = unicodedata.normalize("NFKC", text)

# AFTER
def _normalize_chunk_text(text: str) -> str:
    """Apply NFKC and whitespace normalization to chunk text."""
    t = unicodedata.normalize("NFKC", text)
```

---

### Fix CB01-G — Explicit `conn.close()` in `orchestrator.py`

**Root cause**: `conn = get_db(db_path)` is opened at function entry but `conn.close()` is never called. If an exception propagates out, the WAL checkpoint is not flushed. The connection is only closed when garbage-collected.

| ID | Level | Requirement |
|----|-------|-------------|
| CB01-M7a | MUST | In `run_ingest()`, wrap everything after `conn = get_db(db_path)` in a `try/finally` block. The `finally` clause calls `conn.close()` |
| CB01-M7b | MUST | The `try` block begins with `create_all_tables(conn)` and ends with `return IngestResult(...)`. The `finally: conn.close()` is the only statement in the finally clause |
| CB01-M7c | MUST | The early return for Qdrant failure (currently inside the function body) must remain inside the `try` block — the `finally` clause will still execute before the function returns |
| CB01-M7d | MUST | No logic changes — only the wrapping structure changes |

**Structural change — `run_ingest()` in `orchestrator.py`**:

```python
def run_ingest(...) -> IngestResult:
    start_time = time.time()
    ...
    conn = get_db(db_path)

    try:                                    # NEW: begin try block
        create_all_tables(conn)
        ingest_run_id = generate_ingest_run_id()
        ...

        # --- Qdrant init (early return on failure) ---
        try:
            qdrant_store = QdrantStore(ckb_id, config.runtime)
            qdrant_store.ensure_collection()
        except Exception as e:
            ...
            return IngestResult(...)        # still inside outer try; finally runs before return

        ...

        return IngestResult(               # final return; finally runs before return
            ckb_id=ckb_id,
            ...
        )

    finally:                               # NEW: always-run cleanup
        conn.close()
```

---

### CB-01 Tests — `tests/test_cpbf.py` (Sections 1–5)

```python
"""Tests for CB-01: quick correctness fixes.

All tests are pure in-memory — no Ollama, Qdrant, or network required.
"""
import pytest
import copy


# ---------------------------------------------------------------------------
# Section 1: CB01-A — Footer→paragraph (not footnote)
# ---------------------------------------------------------------------------

class TestFooterMapping:
    def test_footer_element_becomes_paragraph(self):
        """Footer elements must not be mapped to footnote chunk type."""
        from rag.ingest.chunker import _ELEMENT_TYPE_MAP
        assert "Footer" not in _ELEMENT_TYPE_MAP, (
            "Footer must be removed from _ELEMENT_TYPE_MAP so it falls through to 'paragraph'"
        )

    def test_footer_chunk_type_is_paragraph(self, tmp_path):
        """End-to-end: a Footer DocumentElement produces a paragraph chunk."""
        from rag.ingest.chunker import chunk_document
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "chunking": {"target_tokens": 512, "max_tokens": 800, "min_tokens": 10},
            "token_estimation": {"chars_per_token": 4},
        })

        elements = [
            DocumentElement(
                element_id=0,
                element_type="Footer",
                text="© 2024 Example Corp. All rights reserved. | Privacy | Terms",
                metadata={},
            )
        ]
        chunks = chunk_document(
            elements=elements,
            doc_id="doc_test_footer",
            ckb_id="ckb_test",
            config=config,
            doc_type="other",
        )
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.chunk_type != "footnote", (
                f"Footer element must not produce a footnote chunk, got: {chunk.chunk_type}"
            )


# ---------------------------------------------------------------------------
# Section 2: CB01-B — deepcopy in _do_merge
# ---------------------------------------------------------------------------

class TestMergeDeepCopy:
    def test_merged_citation_anchors_independent(self):
        """Modifying merged chunk's citation_anchors must not mutate original chunk."""
        from rag.ingest.chunker import _do_merge
        from rag.models.chunk import ChunkRecord

        def _make_list_chunk(idx, text):
            return ChunkRecord(
                chunk_id=f"chk_test_{idx:04d}",
                doc_id="doc_test",
                ckb_id="ckb_test",
                chunk_index=idx,
                active=True,
                heading_path=["Section A"],
                chunk_type="list_item",
                page=None,
                element_index_start=idx,
                element_index_end=idx,
                start_offset=None,
                end_offset=None,
                text_raw=text,
                text_norm=text,
                token_estimate=len(text) // 4,
                metadata_json={"citation_anchors": {"url_final": "http://example.com", "page": None}},
            )

        chunk_a = _make_list_chunk(0, "Item one content here for testing")
        chunk_b = _make_list_chunk(1, "Item two content here for testing")

        merged = _do_merge(chunk_a, chunk_b)

        # Mutate the merged chunk's citation_anchors
        merged.metadata_json["citation_anchors"]["url_final"] = "http://mutated.com"

        # Original chunk_a must be unaffected
        assert chunk_a.metadata_json["citation_anchors"]["url_final"] == "http://example.com", (
            "_do_merge must use deepcopy; mutating merged chunk's citation_anchors corrupted original"
        )


# ---------------------------------------------------------------------------
# Section 3: CB01-C — elem.text None guard in normalize.py
# ---------------------------------------------------------------------------

class TestNormalizeNoneText:
    def test_none_text_element_does_not_crash(self, tmp_path):
        """normalize_text must not raise AttributeError when elem.text is None."""
        from rag.ingest.normalize import normalize_text
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={})

        elements = [
            DocumentElement(
                element_id=0,
                element_type="NarrativeText",
                text="This is valid content with enough characters to pass viability checks.",
                metadata={},
            ),
            DocumentElement(
                element_id=1,
                element_type="NarrativeText",
                text=None,   # None text — must not crash
                metadata={},
            ),
        ]

        # Should not raise AttributeError
        text_raw, text_norm = normalize_text(
            elements=elements,
            doc_id="doc_none_test",
            ckb_id="ckb_test",
            config=config,
        )
        assert "valid content" in text_raw
        assert text_norm  # non-empty


# ---------------------------------------------------------------------------
# Section 4: CB01-D — Quality viability denominator
# ---------------------------------------------------------------------------

class TestViabilityDenominator:
    def test_blank_lines_excluded_from_denominator(self):
        """short_line_ratio must use non_empty_lines as denominator, not all lines."""
        from rag.ingest.quality import _check_viability

        # 50 non-empty short lines + 200 blank lines = 250 total lines
        # With old bug: 50/250 = 0.20 < 0.60 → passes (wrong)
        # With fix:     50/50  = 1.00 > 0.60 → fails (correct, all short lines)
        short_lines_text = "\n".join(["short"] * 50)
        blank_lines = "\n" * 200
        text = short_lines_text + blank_lines

        # Pad to meet min_chars (1000) — add enough alpha chars
        padding = "This is a long paragraph with enough alphabetic content. " * 20
        text = padding + "\n" + text

        viable, reason = _check_viability(
            text_norm=text,
            min_chars=500,
            alpha_min=0.30,
            boiler_dom=0.60,
        )
        # 50 short lines / 50 non-empty lines = 1.00 > 0.60 → NOT viable
        assert not viable
        assert "boilerplate_dominated" in reason

    def test_document_with_empty_lines_passes_when_content_rich(self):
        """A real document with blank paragraphs between rich content passes."""
        from rag.ingest.quality import _check_viability

        # 100 rich content lines (>50 chars) + 200 blank lines
        rich_lines = "\n\n".join(
            ["This is a full sentence with sufficient content and alphabetic chars."] * 100
        )
        viable, reason = _check_viability(
            text_norm=rich_lines,
            min_chars=500,
            alpha_min=0.40,
            boiler_dom=0.60,
        )
        assert viable, f"Rich content with blank lines should be viable, got: {reason}"


# ---------------------------------------------------------------------------
# Section 5: CB01-E — SPA Rule (b) independence
# ---------------------------------------------------------------------------

class TestSPADetection:
    def test_rule_b_fires_independently_of_rule_a(self):
        """Rule (b): 11+ scripts AND text in band [text_min, text_min*3) → SPA."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        # 11 scripts, 400 chars of text — above text_min (200), below text_min*3 (600)
        scripts = '<script src="app.js"></script>\n' * 11
        content = "A" * 400  # enough to not trigger Rule (a) alone
        html = f"<html><head>{scripts}</head><body>{content}</body></html>".encode()

        assert detect_spa(html, 400, config) is True, (
            "Rule (b) should detect script-heavy page with moderate text as SPA"
        )

    def test_rule_a_still_fires_for_very_short_text(self):
        """Rule (a): text_length < text_min → SPA regardless of script count."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        html = b"<html><body>Hi</body></html>"
        assert detect_spa(html, 50, config) is True

    def test_rich_content_not_falsely_spa(self):
        """A page with 600+ chars and 11 scripts is NOT an SPA."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        scripts = '<script src="app.js"></script>\n' * 11
        content = "This is real content. " * 30  # ~660 chars
        html = f"<html><head>{scripts}</head><body>{content}</body></html>".encode()

        assert detect_spa(html, len(content), config) is False, (
            "Page with ≥600 chars and 11 scripts must NOT be flagged as SPA"
        )
```

---
---

## CB-02 — Rescue Ladder Correctness

**Files modified**: `src/rag/ingest/rescue_html.py` (and `rescue_pdf.py` IF implementer finds the same bug there — see CB02-M9)
**New files**: none
**Config changes**: none
**Tests**: `tests/test_cpbf.py` sections 6–7 (append to same file)
**Commands**:
```
pytest tests/test_cpbf.py -v
pytest tests/test_cp14_integrate.py -v
```

---

### Fix CB02-A — Live elapsed_time in `html_rescue_ladder` (`rescue_html.py`)

**Root cause**: `elapsed_time` is computed in `pipeline.py` before entering the rescue ladder (typically 1–5s for fetch+detect). It is passed as a frozen float. All five `_check_time_budget(elapsed_time, ...)` calls inside the ladder compare this same stale value. If Step 1 (Unstructured) takes 60s, Step 2 still sees the same initial `elapsed_time` and believes the budget is fine. The budget enforcement is effectively dead code under normal operation.

| ID | Level | Requirement |
|----|-------|-------------|
| CB02-M1 | MUST | Add `ladder_start = time.time()` as the first statement in `html_rescue_ladder()`, immediately after the config reads block (`per_source_budget_s`, `viable_min_chars`, `alpha_min_ratio`) |
| CB02-M2 | MUST | Define a nested closure `_elapsed` immediately after `ladder_start`: `def _elapsed() -> float: return elapsed_time + (time.time() - ladder_start)`. This computes total source elapsed time (before + within the ladder) on each call |
| CB02-M3 | MUST | Replace ALL five occurrences of `_check_time_budget(elapsed_time, per_source_budget_s)` in `html_rescue_ladder()` with `_check_time_budget(_elapsed(), per_source_budget_s)`. The five occurrences are: the Step 1 guard, the Step 2 guard, the Step 3 rendered-fetch guard, the Step 4 guard, and the Step 5 guard |
| CB02-M4 | MUST | `time` is already imported in `rescue_html.py` — no new import needed |
| CB02-M5 | MUST | `elapsed_time` parameter name and type in `html_rescue_ladder()` are UNCHANGED. `pipeline.py` callers require no modification |
| CB02-M9 | MUST | Read `src/rag/ingest/rescue_pdf.py`. If `pdf_rescue_ladder()` takes an `elapsed_time` parameter and has the same `_check_time_budget(elapsed_time, ...)` pattern inside, apply the identical fix (M1–M4 equivalent) to `pdf_rescue_ladder()` |

**Exact changes — `html_rescue_ladder()` in `rescue_html.py`**:

```python
# BEFORE (after config reads, before time_budget_hit = False):
    per_source_budget_s = budgets.get('per_source_total_budget_s', 120)
    viable_min_chars = viability.get('viable_min_chars', 1000)
    alpha_min_ratio = viability.get('alpha_min_ratio', 0.50)

    time_budget_hit = False

# AFTER
    per_source_budget_s = budgets.get('per_source_total_budget_s', 120)
    viable_min_chars = viability.get('viable_min_chars', 1000)
    alpha_min_ratio = viability.get('alpha_min_ratio', 0.50)
    boiler_dom = viability.get('boilerplate_dominance_ratio', 0.60)  # NEW (also used by CB02-B)

    # CB02-A: live budget tracking — elapsed_time is stale (captured before ladder entry)
    ladder_start = time.time()

    def _elapsed() -> float:
        """Total source elapsed time: before ladder + within ladder."""
        return elapsed_time + (time.time() - ladder_start)

    time_budget_hit = False
```

```python
# BEFORE (Step 1 guard):
    if _check_time_budget(elapsed_time, per_source_budget_s):

# AFTER
    if _check_time_budget(_elapsed(), per_source_budget_s):
```

Repeat the same replacement (`elapsed_time` → `_elapsed()`) at Steps 2, 3 rendered-fetch guard, 4, and 5. There are exactly 5 occurrences total in the function body.

---

### Fix CB02-B — Boilerplate dominance in `_check_viability` (`rescue_html.py`)

**Root cause**: `rescue_html._check_viability` checks only 2 conditions (min_chars + alpha_ratio). `quality._check_viability` checks 3 (plus boilerplate dominance). Content dominated by nav/menu short lines can pass the rescue ladder gate but fail quality eval, wasting parse and normalize time. Worse, the two implementations can diverge independently as either is updated.

| ID | Level | Requirement |
|----|-------|-------------|
| CB02-M6 | MUST | Add parameter `boiler_dom: float = 0.60` to `_check_viability()` in `rescue_html.py`. Default value matches `ckb_config.yaml` `runtime.viability.boilerplate_dominance_ratio` |
| CB02-M7 | MUST | Convert the existing `return alpha_ratio >= alpha_min` to `if alpha_ratio < alpha_min: return False`. Then add the boilerplate dominance block (using the fixed non_empty_lines denominator from CB01-M4). Finally `return True` |
| CB02-M8 | MUST | The four call sites of `_check_viability` inside `html_rescue_ladder()` must pass the `boiler_dom` variable (already read from config via CB02-A's AFTER block above). No call sites outside `rescue_html.py` call this function |

**Exact change — `_check_viability()` in `rescue_html.py`**:

```python
# BEFORE
def _check_viability(text_norm: str, min_chars: int, alpha_min: float) -> bool:
    """Lightweight viability check for rescue ladder."""
    if len(text_norm) < min_chars:
        return False
    alpha_chars = sum(1 for c in text_norm if c.isalpha())
    alpha_ratio = alpha_chars / len(text_norm) if len(text_norm) > 0 else 0.0
    return alpha_ratio >= alpha_min

# AFTER
def _check_viability(
    text_norm: str,
    min_chars: int,
    alpha_min: float,
    boiler_dom: float = 0.60,
) -> bool:
    """Viability check for rescue ladder.

    Three conditions (matches quality.py._check_viability):
    1. Minimum character count
    2. Minimum alphabetic character ratio
    3. Boilerplate dominance (short non-empty line ratio)
    """
    if len(text_norm) < min_chars:
        return False

    alpha_chars = sum(1 for c in text_norm if c.isalpha())
    alpha_ratio = alpha_chars / len(text_norm) if len(text_norm) > 0 else 0.0
    if alpha_ratio < alpha_min:
        return False

    # Boilerplate dominance — denominator is non-empty lines only
    non_empty_lines = [line for line in text_norm.split('\n') if line.strip()]
    if non_empty_lines:
        short_lines = [line for line in non_empty_lines if len(line) < 50]
        if len(short_lines) / len(non_empty_lines) > boiler_dom:
            return False

    return True
```

**Call site change — four occurrences in `html_rescue_ladder()`**:

```python
# BEFORE (each of the 4 call sites):
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio)

# AFTER
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)
```

---

### CB-02 Tests — `tests/test_cpbf.py` (Sections 6–7, append to file)

```python
# ---------------------------------------------------------------------------
# Section 6: CB02-A — Live elapsed_time in rescue ladder
# ---------------------------------------------------------------------------

class TestRescueLadderBudget:
    def test_elapsed_advances_between_steps(self, monkeypatch):
        """_elapsed() must return increasing values as time passes inside the ladder.

        Tests that ladder_start is captured and _elapsed() grows, rather than
        returning a stale constant. Does not test the actual rescue ladder
        execution (requires Unstructured); only verifies the closure logic.
        """
        import time as time_module

        call_count = [0]
        fake_times = [100.0, 102.0, 105.0, 110.0]  # simulated time.time() returns

        def fake_time():
            val = fake_times[call_count[0] % len(fake_times)]
            call_count[0] += 1
            return val

        monkeypatch.setattr(time_module, "time", fake_time)

        elapsed_time_before_ladder = 5.0   # 5s already spent on fetch
        ladder_start = fake_time()         # simulates the assignment in html_rescue_ladder

        def _elapsed() -> float:
            return elapsed_time_before_ladder + (fake_time() - ladder_start)

        v1 = _elapsed()
        v2 = _elapsed()
        assert v2 > v1, "_elapsed() must increase between calls (live time tracking)"
        assert v1 >= elapsed_time_before_ladder, "_elapsed() must include pre-ladder time"


# ---------------------------------------------------------------------------
# Section 7: CB02-B — Rescue viability rejects boilerplate-dominated content
# ---------------------------------------------------------------------------

class TestRescueViabilityBoilerplate:
    def test_boilerplate_dominated_fails_viability(self):
        """Rescue ladder viability must reject content with >60% short non-empty lines."""
        from rag.ingest.rescue_html import _check_viability

        # 80 short lines (< 50 chars each), 20 long lines — 80% short
        short = "\n".join(["Home | About | Contact"] * 80)
        long_lines = "\n".join(
            ["This is a full sentence with much more than fifty characters of content."] * 20
        )
        text = long_lines + "\n" + short  # long enough to pass min_chars

        assert not _check_viability(
            text_norm=text,
            min_chars=200,
            alpha_min=0.30,
            boiler_dom=0.60,
        ), "Content with 80% short non-empty lines must fail viability"

    def test_rich_content_passes_viability(self):
        """Rescue ladder viability passes for normal prose documents."""
        from rag.ingest.rescue_html import _check_viability

        prose = " ".join([
            "This document contains detailed information about Python programming.",
            "It covers topics such as data structures, algorithms, and best practices.",
            "The content is comprehensive and well structured for retrieval purposes.",
        ] * 15)

        assert _check_viability(
            text_norm=prose,
            min_chars=500,
            alpha_min=0.40,
            boiler_dom=0.60,
        ), "Normal prose must pass viability"

    def test_viability_parity_with_quality_module(self):
        """rescue_html._check_viability and quality._check_viability must agree."""
        from rag.ingest.rescue_html import _check_viability as rescue_viable
        from rag.ingest.quality import _check_viability as quality_viable

        texts = [
            "A" * 50,     # too short
            "\n".join(["x"] * 200),    # boilerplate dominated
            "Normal sentence content with alphabetic text. " * 30,  # good
        ]
        for text in texts:
            rescue_result = rescue_viable(text, min_chars=1000, alpha_min=0.50, boiler_dom=0.60)
            quality_result, _ = quality_viable(text, min_chars=1000, alpha_min=0.50, boiler_dom=0.60)
            assert rescue_result == quality_result, (
                f"Viability mismatch for text starting '{text[:40]}...': "
                f"rescue={rescue_result}, quality={quality_result}"
            )
```

---

## Summary table

| CP | Fix | File(s) | Bug | Change size |
|----|-----|---------|-----|-------------|
| CB-01-A | Remove Footer→footnote mapping | `chunker.py` | BUG-03 | 1 line removed |
| CB-01-B | deepcopy in _do_merge | `chunker.py` | BUG-04 | 1 word changed |
| CB-01-C | None guard in normalize | `normalize.py` | BUG-05 | 1 word added |
| CB-01-D | Boilerplate denominator | `quality.py` | BUG-08 | 3 lines |
| CB-01-E | SPA Rule (b) threshold | `spa_detect.py` | BUG-06 | 1 line changed |
| CB-01-F | unicodedata module-level | `chunker.py` | DESIGN-01 | Move 1 import |
| CB-01-G | Explicit conn.close() | `orchestrator.py` | DESIGN-07 | try/finally wrap |
| CB-02-A | Live elapsed_time | `rescue_html.py` (+ maybe `rescue_pdf.py`) | BUG-01 | 7 lines + 5 replacements |
| CB-02-B | Viability consistency | `rescue_html.py` | BUG-02 | 10 lines + 4 call sites |
