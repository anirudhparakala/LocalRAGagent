# Spec Patch: Golden Eval Failure Analysis + Root Causes + Fixes

Current score: **11/20** (eval_20260504_104850)
Baseline before pymupdf4llm work: 11/20 (different questions passing — Q9 and Q13 newly fixed)

---

## Real-world relevance assessment

Before each problem: are these failures that real users would hit, or artifacts of the eval set?

| Problem | Real use case? | Notes |
|---------|---------------|-------|
| Q10, Q11 exact patch/neuron counts | Borderline | Researchers implementing a paper might ask; general users won't. Q11 probably not worth fixing. |
| Q12, Q14, Q15 benchmark results | Yes | Analysts reading papers ask "which model won", "how many images in dataset" constantly. |
| Q18, Q19 specific statistics | Yes | Report analysis is core use case. |
| Q1 statute definition | Yes | Legal RAG primary use case. |
| Backend crash recovery (Problem B) | Yes — production reliability | Nothing to do with eval. |
| Null doc titles (Problem C) | UX only | Doesn't affect answer quality, erodes trust in citations. |

**Primary use case clarification**: This system is for reasoning and research help, not numeric fact recall. Questions like Q14 ("which model won?") are legitimate; questions like Q11 ("exact neuron count?") are edge cases. Fix the reasoning failures, not the recall failures.

---

## Problem A — Conflicting not-found rules in system prompt

**Affects**: Q14, Q15, Q18, Q19 and any future question where the answer is present but phrased ambiguously in the chunk.

**Root cause** (confirmed, code-level):

In `src/rag/query/packager.py`, function `_build_grounding_instructions` (line ~277), the system prompt contains two directly contradicting not-found policies:

- **Rule 7** (line ~292): *"Only output 'Not found' when BOTH: no evidence block is relevant AND you cannot extract any subtopic. If even 1 relevant subtopic exists, do NOT use Not found."*
- **Citation Rule 4** (line ~308, under heading "CITATION RULES — NON-NEGOTIABLE"): *"If the evidence chunks do not contain the answer, output exactly: Not found in selected sources."*

For Q14: chunk `bef0b0685e84_001_0019` says *"best performance is given by our Hydra CNN 2s, which is able to drastically reduce the MAE"* — the model name IS there. But the chunk says "In this dataset" without naming UCF CC 50 explicitly. qwen2.5:7b follows Citation Rule 4 (marked NON-NEGOTIABLE) because the exact phrase "UCF CC 50" and the specific MAE value are not in the same chunk. Rule 7 would say "answer with what you have", but Citation Rule 4 overrides it.

The pre-generation not-found gate (`src/rag/query/not_found.py`) uses `fired_count == applicable_count` (all 4 signals must fire). For Q14 the gate almost certainly does NOT fire — the problem is the LLM generating "Not found" itself.

**Recommended fix** (small diff — packager.py only):

Remove Citation Rule 4 from the CITATION RULES section entirely. The pre-gate in `not_found.py` already guards against completely irrelevant evidence. Rule 7 is the correct and sufficient not-found policy. Having two conflicting rules is worse than having one clear rule.

```
# DELETE this from _build_grounding_instructions:
4. If the evidence chunks do not contain the answer, output exactly:
   "Not found in selected sources." and nothing else.
```

No renumbering needed — rule 4 is the last rule in the CITATION RULES list; rules 1–3 are unchanged.

**Tradeoff**: Removing this rule makes the LLM slightly more likely to produce a partial answer when evidence is weak. The pre-gate mitigates fabrication risk. Acceptable given that the use case is research reasoning, not fact verification.

---

## Problem B — Backend crash leaves source stuck at `indexing` forever

**Affects**: Production reliability. Any source that was mid-ingest when the process died stays at `indexing` and poisons retrieval (wrong chunks returned for queries that should hit the scientific paper).

**Root cause** (confirmed, code-level):

Ingest runs in a daemon thread in `src/rag/api/jobs/runner.py` (line 66). The thread has proper `try/except` but the source is stuck at `indexing` — which means `update_source_status(conn, source_id, "done")` or `"failed"` never ran. This only happens if the **main uvicorn process itself died**, killing the daemon thread without executing the `except` block.

Timing: backend log ends with `<All keys matched successfully>` (sentence-transformers model load confirmation) right after Tesseract OCR finishes on page 12/13. This is maximum memory pressure — OCR residual RAM + sentence-transformers loading into VRAM simultaneously. Process dies, daemon thread is killed, source stays at `indexing`.

There is no startup recovery. On next boot, the source remains at `indexing` indefinitely. `get_chunks_by_ids` and BM25 still see the old (now-absent) chunks; Qdrant has no vectors for the source.

**Recommended fix** (small diff — app.py startup only):

In `src/rag/api/app.py`, integrate into the existing BM25 cache loop (lines ~63-74), which already iterates `ckb_base_dir` subdirectories. Add a `get_db` open/update/close before the `BM25Store` call:

```python
if ckb_base_dir.exists():
    for subdir in ckb_base_dir.iterdir():
        if not subdir.is_dir():
            continue
        ckb_id = subdir.name
        db_path = subdir / "data.db"

        # Reset any source stuck at "indexing" from a prior crash.
        # No ingest can be legitimately in-flight when the server just started.
        if db_path.exists():
            try:
                conn = get_db(db_path)
                conn.execute(
                    # Reset sources stuck at "indexing": they have chunks in SQLite
                    # but not in Qdrant (Stage 12 never ran), which poisons retrieval.
                    # Other non-terminal statuses (fetching, parsing, etc.) don't have
                    # chunks in SQLite yet, so they don't poison retrieval — they are
                    # a UX-only issue and out of scope here.
                    "UPDATE source SET status=?, error_reason=? WHERE status=?",
                    ("failed", "interrupted", "indexing"),
                )
                conn.commit()
                conn.close()
            except Exception:
                pass

        store = BM25Store(ckb_id, app.state.ckb_config.runtime, base_dir=ckb_base_dir)
        ...
```

`get_db` is already imported. No new imports needed. The `except: pass` pattern matches the rest of the loop.

**Verification**: Pick any source in a CKB's `data.db`, run `UPDATE source SET status='indexing' WHERE source_id='<id>'` directly in SQLite, restart the backend, then confirm `SELECT status, error_reason FROM source WHERE source_id='<id>'` returns `status='failed', error_reason='interrupted'`.

**Tradeoff**: Zero. A source cannot be validly `indexing` at server startup. This is always correct behavior.

---

## Problem C — `doc.title = NULL` for uploaded government PDFs

**Affects**: Q1, Q20 citations show `?` for doc title. Does not affect answer quality but erodes citation trust.

**Root cause** (confirmed, code-level):

`src/rag/ingest/pipeline.py` function `_extract_title_pdf` (line ~75) tries:
1. PDF metadata `title` field → empty for government/scanned PDFs
2. Largest-font cluster on page 1 → fails if page 1 is a form header, image-heavy, or the font size threshold heuristic (`>= 80% of max`) is too tight

Both return `None` for `src_3deae53869b2` (Florida Sunshine Manual) and `src_46ff8eab6e49` (Florida AG Public Records manual).

The element scan fallback:
```python
_elem_title = next((e.text.strip() for e in elements if e.element_type == "Title"), None)
```
Also returns `None` because PyMuPDF/pdfplumber doesn't label any element as `"Title"` type for these documents.

Result: `title=None` written to the `doc` table. Citation builder does `doc.title or "?"`.

The Sunshine Manual first chunk (`chk_3deae53869b2_001_0000`) contains `"GOVERNMENT-IN-THE-SUNSHINE-MANUAL"` — this would be a perfectly good title. But the code never reaches it.

**Recommended fix** (small diff — pipeline.py only):

After the existing title extraction logic for PDFs (line ~555), add a last-resort fallback using the first element's text:

```python
elif content_type == "pdf":
    title = _extract_title_pdf(fetch_result.content_bytes) or _elem_title
    if title is None and elements:
        # Last resort: first non-empty short text block (e.g. "GOVERNMENT-IN-THE-SUNSHINE-MANUAL")
        title = next(
            (e.text.strip()[:80] for e in elements[:5] if 5 <= len(e.text.strip()) <= 80),
            None,
        )
```

**Tradeoff**: First-element text might occasionally be a page number, form field label, or boilerplate. The `5 <= len <= 80` guard filters most noise. Acceptable for a last resort.

---

## Problem D — Q1 retrieves wrong Florida source (Sunshine Manual instead of AG Public Records manual)

**Affects**: Q1 ("How does Florida law define 'public records' under s. 119.011(12)?"). Real legal RAG use case.

**Root cause** (confirmed, code-level):

Two Florida legal documents are both in `stress_legal`:
- `src_3deae53869b2` = Florida Government-in-the-Sunshine-Manual (~600 chunks) — covers Chapter 286 (open meetings)
- `src_46ff8eab6e49` = Florida AG Public Records manual (~1200 chunks) — covers Chapter 119 (public records)

Both use "public records" hundreds of times. BM25 IDF for "public records" collapses because it appears in both documents with high frequency. The Sunshine Manual has ~3× more chunks, so it dominates TF-IDF hits.

The discriminating term is `119.011(12)` — this should uniquely point to the AG manual. But the definition chunk (`46ff8eab6e49_001_0004`) reads: *"The Florida Supreme Court has interpreted this definition to encompass all materials made or received by an agency..."* — the statute number `119.011` does not appear in this chunk. It appears in a different chunk. So the chunk that ANSWERS Q1 does not CONTAIN the specific BM25 term that would route to it.

Q2-Q8 pass because they ask about the Sunshine Law (Chapter 286) — the Sunshine Manual is the correct source for those, and the retrieval is correct.

**Dependency**: Fix C (title fallback) is a prerequisite. Once titles are populated, context injection becomes useful.

**Root cause clarification** (from code inspection):

`src/rag/ingest/context_prefix.py` — `inject_context_prefixes` — sets `chunk.embed_text` only. Its own docstring calls `embed_text` *"ephemeral: never written to SQLite."* BM25 reads `text_norm` from SQLite, which is written at Stage 9 (`bulk_insert_chunks`, pipeline.py ~line 624). `inject_context_prefixes` runs at Stage 10.5 (~line 647) — after chunks are already in the database. Any change there cannot affect BM25.

**Recommended fix** (pipeline.py only — new Stage 8.7 block):

Add a block in `src/rag/ingest/pipeline.py` **after Stage 8.5 (dedup, ~line 615) and before Stage 9 (bulk_insert_chunks, ~line 624)**. This mutates `chunk.text_norm` in-place on the first 3 non-duplicate chunks before they are stored. Note: `boilerplate_flag` is not available at this stage — `suppress_boilerplate` runs at Stage 9.5, after bulk_insert, and is the only thing that sets the flag on in-memory ChunkRecords. Only duplicate filtering via `duplicate_of_chunk_id` (set by Stage 8.5) is operative here.

```python
# Stage 8.7 — title prefix injection into text_norm for BM25 discrimination.
# Prepending the doc title to the first few chunks gives BM25 a document identity
# signal, which prevents high-vocabulary-overlap docs from swamping each other.
if title:
    _injected = 0
    for _chunk in repaired_chunks:
        if _injected >= 3:
            break
        if _chunk.duplicate_of_chunk_id is not None:
            continue
        _chunk.text_norm = f"[{title}] {_chunk.text_norm}"
        _injected += 1
```

`inject_context_prefixes` (Stage 10.5) remains **unchanged**. It will produce `embed_text` that contains the title prefix twice for the first 3 chunks (once from `text_norm`, once from its own prefix). This minor redundancy in the embedding space is acceptable at qwen2.5:7b quality.

**Tradeoff**: The prefixed `text_norm` is what gets stored in SQLite and shown in any UI component that renders raw chunk text (citation snippets). The prefix `[Florida AG Public Records Manual]` will appear in displayed snippet text. This is visible but not harmful — it reads as a source label, which is accurate.

**Token estimate note**: `token_estimate` is computed at Stage 7 (chunking) from the original `text_norm`, before Stage 8.7 mutates it. The stored estimate for the 3 prefixed chunks will be off by ~8-10 tokens (the bracket-wrapped title). This causes negligible budget inaccuracy in the packager and does not need a fix.

---

## Problem E — Citation tags show `[D1.C1]` instead of a human-readable source name

**Affects**: Every query response. `[D1.C1]` is meaningless to users — they cannot map it back to a document without a lookup table.

**Root cause** (confirmed, code-level):

`packager.py` assigns document labels `D1`, `D2`, ... dynamically per query (line ~171) and chunk labels `C1`, `C2`, ... per document. The grounding prompt instructs the LLM to write `[D#.C#]` tags. The `CitationEntry` schema already stores `doc_title` and `doc_url` alongside `citation_id`. The data needed for a human-readable label exists — it is just not used in rendering.

**Recommended fix** (frontend only — no backend changes):

Do **not** change the grounding prompt or citation token format. `[D#.C#]` is short, parseable, and never hallucinated by the LLM. Instead, in the frontend answer renderer, replace each `[D#.C#]` span with the resolved `doc_title` from the citation index returned by the API.

**File**: `frontend/src/components/AssistantBubble.tsx`, inside the `renderWithCitations()` function (lines 14–43). The regex `const CITATION_RE = /\[D(\d+)\.C(\d+)\]/g` (line 12) already captures the tag. The `citations` prop (`CitationEntry[]`) is already in scope.

**Exact change**: `const label = match[0].slice(1, -1);` already exists at line 28 — do **not** add it again. After that existing line, insert the `entry`/`displayLabel` declarations, then replace only the `nodes.push(...)` block (lines 29–38) with the following:

```tsx
// existing line 28 — do not duplicate:
// const label = match[0].slice(1, -1); // "D1.C1"

// INSERT after line 28, REPLACE lines 29-38:
const entry = citations.find(c => c.citation_id === label);
const displayLabel = (entry?.doc_title && entry.doc_title !== "Untitled" && entry.doc_title !== "scientific")
  ? `[${entry.doc_title}]`
  : `[${label}]`;
nodes.push(
  <sup key={match.index}>
    <button
      className="text-zinc-400 hover:text-white text-xs transition-colors"
      onClick={() => onCitationClick(label)}
    >
      {displayLabel}
    </button>
  </sup>
);
```

Display format: `[<doc_title>]` as a clickable element. Fall back to `[D#.C#]` (with brackets) when `doc_title` is null, empty string, `"Untitled"`, or `"scientific"`. Note: `CitationPanel.tsx:15` uses the same `"Untitled"`/`"scientific"` guards but falls back to `Source D1` (not `[D1.C1]`) — the fallback strings differ by design; the guard conditions are intentionally shared. Note: `packager.py` defaults `doc_title` to `"Untitled"` (not null) when no title is found, so the null check alone is insufficient; both the `"Untitled"` and `"scientific"` checks are required for the fallback to fire correctly before Problem C is fixed.

The citation index is already returned in the `ContextBundle` (`citation_index` field). The frontend has all the data it needs.

**Dependency**: Problem C (title fallback) should be fixed first so that titles are populated for government PDFs before this rendering change goes live. If C is not fixed, the fallback to `[D#.C#]` handles null titles gracefully.

**Tradeoff**: Zero backend risk. The LLM output and all parsing logic are unchanged. The only change is how the UI renders an already-resolved citation entry.

---

## Implementation priority

| Priority | Fix | Files changed | Estimated diff |
|----------|-----|--------------|----------------|
| 1 | Problem B: startup crash recovery | `src/rag/api/app.py` | ~15 lines |
| 2 | Problem A: remove conflicting Citation Rule 4 | `src/rag/query/packager.py` | ~2 lines removed |
| 3 | Problem C: first-element title fallback | `src/rag/ingest/pipeline.py` | ~5 lines |
| 4 | Problem D: Stage 8.7 text_norm title prefix for BM25 | `src/rag/ingest/pipeline.py` | ~10 lines |
| 5 | Problem E: frontend renders doc_title instead of D#.C# | frontend answer renderer | frontend only |

Do in order — D depends on C. E depends on C for full coverage (null-title fallback works without C, but titles won't be populated yet).

Re-ingest requirements per fix:
- **Problem B**: No re-ingest needed. Verify with manual SQLite state injection (see verification step above).
- **Problem A**: No re-ingest needed. Re-run eval immediately after patching `packager.py`.
- **Problems C and D**: Re-ingest `src_3deae53869b2` (Florida Sunshine Manual) and `src_46ff8eab6e49` (Florida AG Public Records manual) from the `stress_legal` CKB before re-running eval.
- **Problem E**: No re-ingest needed. Visual verification in UI after frontend change.

After each fix: re-run `scripts/run_golden_eval.py` to measure impact.

---

## What was already fixed (this session)

- **`<br>`/`~~` artifacts in table cell text**: `src/rag/ingest/parse_pdf.py` — `_md_clean_cell()` added, strips HTML and markdown rendering artifacts from pymupdf4llm table output before storing in `text_norm`. Fixed Q9 and Q13.
- **Dependency pins**: `pyproject.toml` — `huggingface-hub>=0.34.0,<1.0` and `numba>=0.65.0` locked in. Required for sentence-transformers 2.7.0 + nomic-embed-text-v1.5 + numpy 2.4.4 compatibility.
- **pymupdf4llm table extractor**: `src/rag/ingest/parse_pdf.py` — `extract_tables_pymupdf4llm()` replaces pdfplumber table extraction across all 4 call sites in `src/rag/ingest/rescue_pdf.py`.
