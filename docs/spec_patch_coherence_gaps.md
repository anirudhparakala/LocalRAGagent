# spec_patch_coherence_gaps.md

Gaps and bugs identified during coherence review of CP-01 through CP-15.
Each item is scoped as a self-contained fix or test addition.

---

## GAP-01 — Entity overlap signal checks chunk_id, not chunk text

**File**: `src/rag/query/not_found.py`

**Bug**: `evaluate_not_found` receives a `RerankedEvidenceList` which carries no
chunk text — only `chunk_id`, `doc_id`, scores, etc. The current implementation
concatenates `chunk_id` strings and searches for entity text inside them:

```python
all_chunk_text = " ".join(c.chunk_id for c in chunks)  # chunk_id won't help; need text
```

The comment in the code already acknowledges this is wrong. In production, entity
texts like `"Python"` or `"transformer"` will never appear inside a chunk_id like
`chk_abc123_0042`, so the signal fires on every query that has entities — regardless
of whether the evidence actually contains the entity. The signal is inverted: it
says "not found" when it should say "found".

**Root cause**: `evaluate_not_found` has no access to chunk text. Its signature is:

```python
def evaluate_not_found(evidence, qur, config) -> NotFoundDecision:
```

No DB connection, no text dict.

**Required fix**:

1. Change the signature of `evaluate_not_found` to:
   ```python
   def evaluate_not_found(
       evidence: RerankedEvidenceList,
       qur: QueryUnderstandingResult,
       config: dict,
       chunk_texts: Optional[dict[str, str]] = None,
   ) -> NotFoundDecision:
   ```
   `chunk_texts` is **optional with a default of `None`**. When `None`, treat it
   as an empty dict (all chunk lookups miss → 0.0 overlap → signal fires if
   entities are present). This preserves all 14 existing call sites in the test
   suite without modification.

2. Add a helper function `prefetch_chunk_texts` to `not_found.py`:
   ```python
   def prefetch_chunk_texts(conn: sqlite3.Connection, chunk_ids: list[str]) -> dict[str, str]:
       """Fetch text_norm for the given chunk_ids from SQLite.
       Returns {chunk_id: text_norm} for rows found; missing IDs are omitted.
       """
   ```
   This helper is the designated fetch point for production callers (e.g., the
   future `query/pipeline.py`). Tests that want to exercise real text matching
   MUST call this helper or build an equivalent dict manually.

3. The entity overlap check MUST search entity text (case-insensitive) across the
   text values of `chunk_texts` (i.e., iterate `chunk_texts.values()`), not
   chunk_id strings.

4. If `chunk_texts` is `None`, empty, or a chunk_id is missing from it, that chunk
   contributes no entity match (conservative).

**Tests to add** (add to `tests/test_cp15.py` in Section 4):

- Entity text found in a `chunk_texts` value → signal does NOT fire
- Entity text NOT found in any `chunk_texts` value → signal fires
- Entity text partially matches one chunk text → fraction computed correctly
- `chunk_texts` dict is empty (all misses) → 0.0 overlap → signal fires
- Multiple entities, mixed match/miss → fraction = matched / total

**Current tests that must be updated**: tests E, F, G — all three are designed
around the broken chunk_id matching behavior and must be rewritten to pass
`chunk_texts` dicts with actual text values.

- **E** (entity not matched): pass `chunk_texts={chunk_id: "some text without the entity"}` — signal fires because entity text is absent from the text values.
- **F** (entity matched): pass `chunk_texts={chunk_id: "text containing doc0 keyword"}` — signal does NOT fire. Remove the hack of embedding entity text inside a chunk_id.
- **G** (all 4 signals fire): pass `chunk_texts` where entity text does not appear in any value — signal fires as before.

---

## GAP-02 — Multi-CKB retrieval silently queries only ckb_ids[0]

**File**: `src/rag/query/retriever.py`

**Bug**: The Qdrant filter hardcodes `ckb_ids[0]`:

```python
FieldCondition(key="ckb_id", match=MatchValue(value=plan.hard_filters.ckb_ids[0])),
```

If a session is created with two CKB IDs, the second is silently ignored. No error
is raised, no warning is logged. The session schema, planner, and config all support
multiple CKBs but the retriever does not implement it.

**Required fix**:

1. **Qdrant filter** — replace the hardcoded `MatchValue` with `MatchAny` for all
   cases (single or multiple CKBs). Add `MatchAny` to the existing import line:
   ```python
   from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny
   ```
   Build the filter as:
   ```python
   qdrant_filter = Filter(
       must=[
           FieldCondition(key="ckb_id", match=MatchAny(any=plan.hard_filters.ckb_ids)),
           FieldCondition(key="active", match=MatchValue(value=True)),
       ]
   )
   ```
   `MatchAny` with a single-element list is semantically identical to `MatchValue`
   and correctly handles the multi-CKB case without an `should` clause.

2. **Guard for empty `ckb_ids`** — at the top of `retrieve_candidates`, before
   any retrieval:
   ```python
   if not plan.hard_filters.ckb_ids:
       raise ValueError("retrieve_candidates: ckb_ids must not be empty")
   ```

3. **BM25 signature change** — change the `bm25_store` parameter from a single
   `BM25Store` to `bm25_stores: dict[str, BM25Store]` (keyed by ckb_id):
   ```python
   def retrieve_candidates(
       plan: RetrievalPlan,
       bm25_stores: dict[str, BM25Store],   # was: bm25_store: BM25Store
       qdrant_store: QdrantStore,
       conn: sqlite3.Connection,
       ckb_config: dict,
   ) -> CandidateSet:
   ```
   Inside the function, union BM25 results across all stores:
   ```python
   bm25_results = []
   for ckb_id in plan.hard_filters.ckb_ids:
       store = bm25_stores.get(ckb_id)
       if store is not None:
           bm25_results.extend(store.query(plan.query_forms.bm25_query, top_k=plan.budgets.n_bm25))
   ```
   After union, deduplicate by chunk_id keeping the highest score before passing to
   the existing enrichment logic.

4. **Affected callers outside `retriever.py`**: both `tests/test_cp07_robust.py`
   and `tests/test_cp07_vertical.py` currently pass a single `BM25Store` to
   `retrieve_candidates`. Both must be updated to wrap it in a single-entry dict:
   ```python
   bm25_stores = {"ckb_test": bm25_store}
   ```

**Tests to add** (add to `tests/test_cp07_robust.py` or a new section):

- Single CKB (`bm25_stores` with one entry): existing behavior unchanged
- Two CKBs (`bm25_stores` with two entries populated with different chunks): candidates from both CKBs appear in the fused output
- Empty `ckb_ids`: `ValueError` is raised before any Qdrant or BM25 call

---

## GAP-03 — Verifier anti-laundering check uses full answer text, not unit text

**File**: `src/rag/query/verifier.py`

**Bug**: Line 101:

```python
unit_text = answer.final_text  # Simplified: use full text (ideally extract unit text)
```

Every unit's overlap check uses the entire answer text. Since the full answer will
always share vocabulary with any cited chunk, the zero-overlap condition never fires.
The anti-hallucination gate is effectively disabled.

**Required fix**:

1. Each unit in `answer.outline_map.units` has a `text_snippet` field (first 200
   chars). Use `unit.text_snippet` as `unit_text` for that unit's overlap check.
2. If `text_snippet` is empty, skip the overlap check for that unit (don't flag it).
3. The zero-overlap threshold remains unchanged — only flag when overlap is exactly
   `0.0`, not below some ratio.

**Tests to add**:

- Unit whose `text_snippet` shares no words with its cited chunk → `low_overlap`
  issue raised
- Unit whose `text_snippet` shares words with its cited chunk → no issue
- Unit with empty `text_snippet` → overlap check skipped, no issue raised
- Full answer text shares words with a citation but the specific unit text does not
  → issue IS raised (this is the case the current code misses)

---

## GAP-04 — Pre-rerank diversity cap is hardcoded, inconsistent with post-rerank cap

**File**: `src/rag/query/retriever.py`

**Bug**: Line 125:

```python
max_per_doc = 3  # Hard-coded default 3 for CP-07 (plan doesn't carry this config value)
```

The post-rerank cap correctly reads from config:
```python
max_per_doc_post_rerank = plan.rerank.max_per_doc_post_rerank
```

The pre-rerank cap is frozen at 3 regardless of config. These two values can
silently disagree. If someone sets `max_per_doc_post_rerank = 1` in config to
enforce strict diversity, the pre-rerank stage still admits 3 chunks per doc,
wasting the reranker's budget on chunks that will be dropped anyway.

**Required fix**:

1. Add `max_per_doc_pre_rerank` to `RerankConfig` (in `schemas.py`) with a default
   of `3`.
2. Read it in `planner.py` from `dedup_and_diversity` config section.
3. Pass it through `plan.rerank.max_per_doc_pre_rerank` and use it in `retriever.py`
   instead of the hardcoded `3`.

**Tests to add**:

- Config sets `max_per_doc_pre_rerank = 1` → at most 1 chunk per doc survives
  into the RRF union
- Default value `3` reproduces current behavior

---

## GAP-05 — RRF rank lookup is O(n²)

**File**: `src/rag/query/retriever.py` lines 160–167

**Bug**:

```python
if chunk_id in bm25_ranked:
    rank = bm25_ranked.index(chunk_id) + 1  # list.index() is O(n)
```

`list.index()` is called inside a loop over all union chunk IDs. For
`n_bm25=50, n_dense=80, union_cap=200` this is ~26,000 comparisons per query.
Not catastrophic today but unnecessary and will hurt as the union grows.

**Required fix**:

1. Before the loop, build rank dicts:
   ```python
   bm25_rank = {cid: i + 1 for i, cid in enumerate(bm25_ranked)}
   dense_rank = {cid: i + 1 for i, cid in enumerate(dense_ranked)}
   ```
2. Replace `.index()` calls with dict lookups: `bm25_rank.get(chunk_id)`.

No schema or config changes needed. Pure internal implementation fix.

**Tests to add**:

- RRF scores are identical before and after the refactor (regression check)
- Test with `n=200` candidates completes under 10ms (latency guard)

---

## GAP-06 — New HTTP client created per query embedding call

**File**: `src/rag/index/embedder.py` line 157

**Bug**:

```python
with httpx.Client(timeout=30.0) as client:
```

A new `httpx.Client` is instantiated on every call to `embed_query`. Each
instantiation opens and closes a TCP connection to Ollama. On localhost this is
`~1–2ms` of overhead per query that is easily eliminated.

**Required fix**:

1. Add a module-level client in `embedder.py` named `_QUERY_CLIENT`:
   ```python
   _QUERY_CLIENT = httpx.Client(
       timeout=httpx.Timeout(30.0),
       limits=httpx.Limits(max_keepalive_connections=2),
   )
   ```
   Use `timeout=httpx.Timeout(30.0)` — same value as the current per-call
   `timeout=30.0` — to avoid any regression in timeout behaviour.

2. Inside `embed_query`, replace the `with httpx.Client(...) as client:` block
   with a direct call on `_QUERY_CLIENT`:
   ```python
   response = _QUERY_CLIENT.post(f"{ollama_host}/api/embed", json={...})
   ```
   The `with` context manager is removed; the module-level client is never
   explicitly closed (acceptable: it is a long-running process singleton).
   `httpx.Client` is documented as thread-safe for concurrent requests.

3. The `embed_chunks` ingest client (`with httpx.Client(timeout=300.0) as client:`)
   is unchanged.

**Test isolation for the new test**: tests that need to inject a mock transport
MUST monkeypatch the module-level variable, not reload the module:
```python
import rag.index.embedder as embedder_module
monkeypatch.setattr(embedder_module, "_QUERY_CLIENT", httpx.Client(transport=MockTransport(...)))
```

**Tests to add**:

- Verify `embed_query` called twice reuses the same client: monkeypatch
  `_QUERY_CLIENT` with a `httpx.MockTransport` that records connection-open
  events; assert the transport's connect count is 1 after two `embed_query` calls.

---

## GAP-07 — Missing integration test: rerank → not-found → generate chain

**Scope**: `tests/test_cp15.py`

All CP-15 tests are pure unit tests. There is no test that exercises
`CrossEncoderReranker → evaluate_not_found → generate_answer` as a chain.

A bug where `not_found_decision` is not passed through correctly in the session
pipeline would be invisible to the current test suite.

**Tests to add**:

- `is_not_found=True` path: reranked evidence feeds `evaluate_not_found`, decision
  flows into `generate_answer`, final text is the sentinel — Ollama never called
  (mock predict, mock Ollama)
- `is_not_found=False` path: decision flows in, generator is called (Ollama mock
  returns a fixed string), sentinel is NOT returned

These tests should mock both the CrossEncoder and Ollama so they run offline and
deterministically.

---

---

## GAP-08 — Cross-encoder load failure permanently disables CE for process lifetime

**File**: `src/rag/query/reranker.py`

**Bug**: The singleton uses three states: `_UNLOADED` (not tried), `None` (failed), `CrossEncoder`
(loaded). On first call, if the load raises any exception (network blip downloading weights,
missing `sentence_transformers`, disk issue), `_CE_MODEL` is set to `None`. Every subsequent
call sees `None` and falls back to heuristic — silently, permanently — for the entire process
lifetime. A transient failure at startup causes permanent quality degradation with no visible
signal other than a single WARNING log line at startup.

```python
# reranker.py ~line 168
except Exception as exc:
    logger.warning("CrossEncoder load failed, using heuristic fallback: %s", exc)
    _CE_MODEL = None   # permanent — never retried
```

**Required fix**:

1. Add a module-level `_CE_LOAD_ATTEMPTS: int = 0` counter alongside `_CE_MODEL` at the top
   of the module.

2. Inside `CrossEncoderReranker.rerank`, declare both globals at the top of the method:
   ```python
   global _CE_MODEL, _CE_LOAD_ATTEMPTS
   ```

3. In the lazy-load `except` block, replace the current single-line permanent assignment with
   a counter-gated decision:
   ```python
   _CE_LOAD_ATTEMPTS += 1
   if _CE_LOAD_ATTEMPTS >= 3:
       logger.error(
           "CrossEncoder failed to load after %d attempts; using heuristic permanently",
           _CE_LOAD_ATTEMPTS,
       )
       _CE_MODEL = None  # now permanent
   else:
       logger.warning(
           "CrossEncoder load attempt %d failed; will retry next call: %s",
           _CE_LOAD_ATTEMPTS, exc,
       )
       _CE_MODEL = _UNLOADED  # allow retry
   ```
   Note: `_CE_LOAD_ATTEMPTS` is never reset. Once a successful load sets `_CE_MODEL` to a
   `CrossEncoder` instance, the `_UNLOADED` branch is never entered again and the counter
   becomes irrelevant.

4. Add a WARNING log at the existing heuristic-fallback site (the `if _CE_MODEL is None:`
   branch, currently ~line 173) so each query that degrades to heuristic is visible in logs:
   ```python
   if _CE_MODEL is None:
       logger.warning("CrossEncoder unavailable (permanent); using heuristic fallback")
       return HeuristicReranker().rerank(plan, candidates, conn)
   ```

**Tests to add**:

- First load raises `ImportError` → `_CE_LOAD_ATTEMPTS == 1`, `_CE_MODEL is _UNLOADED`; second
  call re-enters the load block (retry confirmed)
- Three consecutive load failures → after third failure `_CE_MODEL is None` (permanent);
  fourth call uses heuristic and does NOT re-enter the load block
- Successful load on second attempt → `_CE_MODEL` is a `CrossEncoder` instance; heuristic
  never invoked for that and all subsequent calls

---

## GAP-09 — Generator has no retry on Ollama 5xx

**File**: `src/rag/query/generator.py`

**Bug**: `embed_query` retries once on HTTP 500 (added during VRAM sequencing work). `generate_answer`
raises `GenerationError` immediately on the first 5xx with no retry. Under VRAM pressure the same
transient OOM that would recover for embedding will permanently fail generation, killing the
query.

```python
# generator.py — raises on first bad status
response.raise_for_status()   # inside the streaming block
```

**Required fix**:

1. Extract a module-level constant `_RETRY_SLEEP_S: float = 1.0` so tests can monkeypatch
   it without importing `time` directly.

2. Keep the single `httpx.Client` context manager (`with httpx.Client(timeout=timeout) as
   client:`) **outside** the retry loop so the same TCP connection is reused across attempts.

3. Wrap only the `client.stream(...)` block — including all fragment accumulation — in a
   `for attempt in range(2):` loop:
   - On entry to the stream context, check `response.status_code` immediately (before reading
     any lines). `httpx` makes the status code available as soon as the response headers are
     received, before the body is streamed.
   - If `response.status_code == 500` and `attempt < 1`: log at WARNING with the attempt
     number, sleep `_RETRY_SLEEP_S`, then `continue` to the next iteration.
   - If `response.status_code == 500` and `attempt == 1` (retries exhausted): raise
     `GenerationError`.
   - For any 4xx status: call `response.raise_for_status()` immediately — no retry, let
     `httpx.HTTPStatusError` propagate and be caught by the existing `except httpx.HTTPError`
     handler, which re-raises as `GenerationError`.
   - For 2xx: proceed with the existing line-reading loop; `break` after accumulating
     `final_text`.

4. After exhausting retries (the `for` loop exits without a `break`), raise `GenerationError`
   with a message that includes the attempt count.

**Tests to add** (use `httpx.MockTransport` to avoid real network calls; monkeypatch
`generator._RETRY_SLEEP_S = 0` to eliminate the 1 s delay in test runs):

- First call returns 500, second returns 200 with valid streaming JSON → `GeneratedAnswer`
  returned; WARNING logged once; Ollama called twice
- Two consecutive 500s → `GenerationError` raised; Ollama called exactly twice
- 4xx (e.g. 400) on first call → `GenerationError` raised immediately; Ollama called exactly
  once; no sleep

---

## GAP-10 — Packager recomputes token estimate instead of using stored value

**File**: `src/rag/query/packager.py`

**Bug**: The `chunk` table already carries a `token_estimate INTEGER` column populated during
ingest. `package_context` loads chunk dicts from the DB via `get_chunks_by_ids` but then
ignores the stored `token_estimate` and recomputes `len(text) // chars_per_token` on every
call (line ~118):

```python
chunk_tokens = len(text) // chars_per_token
```

This double-computes a value that is already available, and — more importantly — the ingest
path writes `token_estimate` using `text_norm` while the packager reads `text_raw`. The two
strings can differ in length (normalisation strips whitespace, escapes, etc.), so the
per-chunk budget accounting is inconsistent with what was stored.

**Required fix**:

1. In `package_context`, when computing `chunk_tokens` for a given chunk, prefer the stored
   DB value:
   ```python
   stored = chunk.get("token_estimate")
   chunk_tokens = stored if stored else len(text) // chars_per_token
   ```
   `stored` is `None` (never written) or `0` (falsy) in both fallback cases; `len(text) //
   chars_per_token` remains the fallback formula, consistent with `implementation.md`.

2. No schema change, no new column, no new dependency. The `token_estimate` column already
   exists in `DDL_CHUNK`.

3. `generator.py`'s defensive prompt-token check operates on the fully assembled prompt string
   (not individual chunk fields), so there is no stored value to read there. That check is
   unchanged.

**Tests to add**:

- Chunk dict has `token_estimate=80`, text length 400 → packager uses `80`, not
  `400 // chars_per_token` (100)
- Chunk dict has `token_estimate=None` → packager falls back to `len(text) // chars_per_token`
- Chunk dict has `token_estimate=0` (falsy) → packager falls back to
  `len(text) // chars_per_token` (0 is an invalid estimate)
- Budget cap is enforced correctly using the stored value: two chunks each with
  `token_estimate=60`, budget set to 100 → second chunk is truncated or dropped

---

## GAP-11 — Metadata denormalization silently skips chunks whose doc is missing

**File**: `src/rag/index/metadata_denorm.py`

**Bug**: `denormalize_metadata` iterates over unique `doc_id`s, queries `doc JOIN source`
once per doc, and silently skips all chunks belonging to that doc when the query returns no
row (`if row is None: continue`). The chunks are returned from the function with
`metadata_json` unchanged — empty or partial. Downstream, the Qdrant payload will have
`source_id=None`, `url_final=None`, etc. — fields used for filtering and citation display.

No warning is logged and the caller has no way to detect the failure.

**Code location**: the silent skip is at the `if row is None: continue` guard inside the
`for doc_id, doc_chunks in chunks_by_doc.items():` loop (~line 74).

**Required fix**:

1. Replace the silent `continue` with a WARNING log that names the `doc_id` and the affected
   chunk IDs:
   ```python
   if row is None:
       affected = [c.chunk_id for c in doc_chunks]
       logger.warning(
           "denormalize_metadata: doc_id %s not found in doc/source join; "
           "%d chunk(s) will have partial metadata: %s",
           doc_id, len(affected), affected[:5],
       )
       skipped_count += len(affected)
       continue
   ```

2. Add `updated_count = 0` and `skipped_count = 0` counters before the loop. Increment
   `updated_count` by the number of chunks successfully updated inside the inner `for chunk
   in doc_chunks:` loop.

3. The return type stays `List[ChunkRecord]` — no signature change. The counters are
   surfaced only through the log; do not change the return value.

**Tests to add** (use an in-memory SQLite DB with the schema from `schema.py`):

- All chunk `doc_id`s have a matching `doc`/`source` row → no WARNING logged, all chunks
  returned with `metadata_json` populated
- One `doc_id` has no matching row → WARNING logged (assert `caplog` contains the missing
  `doc_id`); remaining chunks from other docs are still updated
- All `doc_id`s missing → WARNING logged for each, 0 chunks updated, no exception raised,
  original `ChunkRecord` list returned unmodified

---

## Summary table

| ID | File | Type | Severity |
|---|---|---|---|
| GAP-01 | `not_found.py` | Bug — wrong behavior | High |
| GAP-02 | `retriever.py` | Bug — silent data loss | High |
| GAP-03 | `verifier.py` | Bug — check disabled | Medium |
| GAP-04 | `retriever.py` + `schemas.py` | Config discipline | Medium |
| GAP-05 | `retriever.py` | Performance | Low |
| GAP-06 | `embedder.py` | Performance | Low |
| GAP-07 | `tests/test_cp15.py` | Missing test | Medium |
| GAP-08 | `reranker.py` | Reliability — permanent fallback | Medium |
| GAP-09 | `generator.py` | Reliability — no retry on 5xx | Medium |
| GAP-10 | `packager.py` | Correctness — token budget | Medium |
| GAP-11 | `src/rag/index/metadata_denorm.py` | Observability — silent skip | Low |

Recommended implementation order: GAP-01, GAP-03, GAP-04, GAP-02, GAP-07, GAP-05, GAP-06, GAP-09, GAP-08, GAP-10, GAP-11.
