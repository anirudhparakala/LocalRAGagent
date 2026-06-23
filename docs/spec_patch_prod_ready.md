# Spec Patch — Production Readiness (CP-PRD1 through CP-PRD4)

**Status**: Approved for implementation
**Date**: 2026-03-29
**Context**: Post-CP-21 full E2E + integration test suite (24 tests passing) revealed four production risks. All four pass current tests but will silently degrade answer quality, hide failures, or corrupt CKB state in real workloads. This patch defines four checkpoints to bring the system to production-grade quality before any public-facing deployment.

---

## CP-PRD1 — DEGRADED evidence penalty in RRF fusion

### Problem

The ingest pipeline assigns `quality_tier` (`"nominal"`, `"degraded"`) and `quality_score` (float 0–1) to every chunk based on parse quality — rescues, OCR fallbacks, and truncated extractions all produce `quality_tier="degraded"`. These values are stored in Qdrant payload (already implemented) but **ignored at retrieval time**: the RRF fusion in `retriever.py` treats a degraded OCR chunk identically to a high-quality parsed chunk. A query against a CKB that contains both nominal and degraded sources will rank degraded chunks into the context window, silently producing lower-quality answers without any signal to the caller.

Affected files:
- `src/rag/query/retriever.py` — inline RRF loop has no quality penalty; `Candidate` has no `quality_tier` field
- `src/rag/query/reranker.py` — `EvidenceChunk` construction does not copy `quality_tier` from `Candidate`
- `src/rag/query/planner.py` — `RetrievalPlan` is not populated with `degraded_rrf_penalty`
- `src/rag/query/pipeline.py` — `has_degraded_evidence` not set on `VerifiedAnswerResult`
- `src/rag/models/schemas.py` — `Candidate` has no `quality_tier` field; `RetrievalPlan` has no `degraded_rrf_penalty` field; `EvidenceChunk` has no `quality_tier` field; `VerifiedAnswerResult` has no `has_degraded_evidence` flag

### Fix

#### 1. Config key (`config/rag_config.yaml`)

Add under `retrieval_profiles_v1.retrieval_and_fusion:` (alongside `mode`, `hybrid_components`, etc.):

```yaml
retrieval_and_fusion:
  # ... existing keys ...
  degraded_rrf_penalty: 0.25   # multiply degraded-chunk RRF score by (1 - penalty)
```

The key lives in `rag_config.yaml` because it governs retrieval quality, is read by `planner.py` from `rag_config.retrieval_and_fusion`, and flows into `RetrievalPlan` so no signature changes are needed in `retrieve_candidates()`.

#### 2. Schema changes (`src/rag/models/schemas.py`)

**2a. `Candidate` gains `quality_tier` field:**

```python
@dataclass
class Candidate:
    # ... existing fields ...
    quality_tier: str = "nominal"   # "nominal" | "degraded"; populated in retriever.py
```

**2b. `RetrievalPlan` gains `degraded_rrf_penalty` field:**

Add as a **trailing field** (after `intent_label`, which is the last existing field). All existing `RetrievalPlan` fields have no defaults; `degraded_rrf_penalty` has a default so it must come last:

```python
@dataclass
class RetrievalPlan:
    # ... existing fields (all without defaults, ending with grounding_mode, intent_label) ...
    degraded_rrf_penalty: float = 0.0   # populated by planner.py from rag_config; MUST be last
```

**2c. `EvidenceChunk` gains `quality_tier` field:**

```python
@dataclass
class EvidenceChunk:
    # ... existing fields ...
    quality_tier: str = "nominal"   # "nominal" | "degraded"; copied from Candidate in reranker.py
```

**2d. `VerifiedAnswerResult` gains `has_degraded_evidence` flag:**

```python
@dataclass
class VerifiedAnswerResult:
    # ... existing fields ...
    has_degraded_evidence: bool = False
```

#### 3. Planner populates `degraded_rrf_penalty` (`src/rag/query/planner.py`)

In `build_retrieval_plan()`, when constructing `RetrievalPlan`, add:

```python
degraded_rrf_penalty = rag_config.retrieval_and_fusion.get("degraded_rrf_penalty", 0.0)
```

Pass it when constructing `RetrievalPlan`:

```python
return RetrievalPlan(
    # ... existing fields ...
    degraded_rrf_penalty=degraded_rrf_penalty,
)
```

#### 4. `Candidate.quality_tier` population in `retriever.py`

In `retrieve_candidates()`, the `quality_tier` for each candidate comes from different sources depending on which retriever found it:

**Storage note**: `quality.py` stores tier as uppercase `"OK"` / `"DEGRADED"` in the `doc` table and Qdrant payload. All three retrieval paths read these uppercase values. They must be normalised to lowercase `"nominal"` / `"degraded"` when building the `quality_tier_map` so that the penalty check and `has_degraded_evidence` flag (which both compare against lowercase `"degraded"`) work correctly. Use the helper below in every path:

```python
def _normalize_tier(raw: str | None) -> str:
    """Map stored uppercase tier to lowercase vocabulary used by quality_tier_map."""
    if raw == "DEGRADED":
        return "degraded"
    return "nominal"  # "OK", None, or any unexpected value → nominal
```

- **Dense candidates**: read from Qdrant payload. When building `dense_candidates`, add:
  ```python
  dense_candidates[chunk_id] = {
      "doc_id": hit["payload"]["doc_id"],
      "ckb_id": hit["payload"]["ckb_id"],
      "dense_score": hit["score"],
      "quality_tier": _normalize_tier(hit["payload"].get("quality_tier")),
  }
  ```

- **BM25 candidates**: read from SQLite `metadata_json` (populated by `metadata_denorm.py`). The existing enrichment lookup (`chunk_id_to_meta`) already fetches the chunk row. Add:
  ```python
  bm25_candidates[chunk_id] = {
      "doc_id": meta["doc_id"],
      "ckb_id": meta["ckb_id"],
      "bm25_score": score,
      "quality_tier": _normalize_tier((meta.get("metadata") or {}).get("doc_quality_tier")),
  }
  ```
  `meta.get("metadata")` is the parsed `metadata_json` dict populated by `metadata_denorm.py`.

- **Warm-only candidates** (not found in BM25 or dense): extend the lookup. After building `warm_candidates`, collect any warm chunk_ids not already in `chunk_id_to_meta` and call `get_chunks_by_ids(conn, missing_warm_ids)` to retrieve their metadata. Merge the results into `chunk_id_to_meta` in place (e.g., `chunk_id_to_meta.update({c["chunk_id"]: c for c in extra_chunks})`) before building `quality_tier_map`. Apply `_normalize_tier(...)` on `doc_quality_tier` exactly as in the BM25 path. Default to `"nominal"` if the row is absent.

**Quality-tier map**: build a single `quality_tier_map: Dict[str, str]` before the RRF loop, populated from all three sources with resolution order: dense → bm25 → warm fallback. All values in the map are lowercase `"nominal"` or `"degraded"` (normalised above). Build the map by populating warm-sourced tiers first, then overwriting with BM25-sourced tiers, then overwriting with dense-sourced tiers — so that when a chunk appears in multiple retrievers, the dense (Qdrant payload) value takes final precedence.

**RRF penalty application**: immediately after computing `rrf_scores[chunk_id]` in the existing inline RRF loop, apply:

```python
penalty = plan.degraded_rrf_penalty
if penalty > 0.0:
    qt = quality_tier_map.get(chunk_id, "nominal")
    if qt == "degraded":
        rrf_scores[chunk_id] *= (1.0 - penalty)
```

Sort order (`sorted(rrf_scores.items(), ...)`) runs after all penalties are applied, so no separate re-sort is needed.

**Building `Candidate` objects**: set `quality_tier` from `quality_tier_map`:

```python
candidates.append(Candidate(
    # ... existing fields ...
    quality_tier=quality_tier_map.get(chunk_id, "nominal"),
))
```

#### 5. `EvidenceChunk.quality_tier` population in `reranker.py`

Apply identically in **both** `HeuristicReranker.rerank()` and `CrossEncoderReranker.rerank()` (both are already implemented). In each reranker, two `EvidenceChunk` construction sites need updating:

**5a. Retrieval-sourced chunks** (the primary scored list, built before graph expansion in both rerankers):

```python
evidence.append(EvidenceChunk(
    # ... existing fields ...
    quality_tier=candidate.quality_tier,
))
```

**5b. Graph-expansion chunks** (the expansion loop present in both rerankers, where source is `ExpansionCandidate`): `ExpansionCandidate` has no `quality_tier` field; default to `"nominal"` for all graph-expansion chunks:

```python
evidence.append(EvidenceChunk(
    # ... existing fields ...
    quality_tier="nominal",
))
```

#### 6. `has_degraded_evidence` in `pipeline.py`

Add `import dataclasses` at the **top of `pipeline.py`** with the existing module-level imports.

Place the following two lines **after the entire `if not_found_decision.is_not_found: ... else: ...` block** and immediately before `turn_result = TurnResult(...)`:

```python
has_degraded = any(e.quality_tier == "degraded" for e in evidence.evidence)
verified = dataclasses.replace(verified, has_degraded_evidence=has_degraded)
```

This placement ensures `verified` is always defined (from either the not-found branch or the `verify_answer()` call) before the replace. It checks the full reranked evidence list (Step 5 output), which is the set that was packaged into the context window. The `dataclasses.replace` call produces a new `VerifiedAnswerResult` without mutating the original.

### Files touched
- `config/rag_config.yaml`
- `src/rag/models/schemas.py` — `Candidate`, `RetrievalPlan`, `EvidenceChunk`, `VerifiedAnswerResult`
- `src/rag/query/planner.py` — populate `degraded_rrf_penalty` in `RetrievalPlan`
- `src/rag/query/retriever.py` — populate `quality_tier` on candidates; apply RRF penalty
- `src/rag/query/reranker.py` — copy `quality_tier` from `Candidate` to `EvidenceChunk`
- `src/rag/query/pipeline.py` — set `has_degraded_evidence` on `VerifiedAnswerResult`

### Acceptance criteria
1. A CKB with one degraded-tier source and one nominal-tier source: degraded-source chunks score lower than equivalent nominal chunks in the fused ranking (penalty=0.25 means 25% score reduction).
2. `VerifiedAnswerResult.has_degraded_evidence` is `True` when at least one degraded chunk appears in `evidence.evidence`; `False` otherwise.
3. `EvidenceChunk.quality_tier` is propagated correctly from Qdrant payload (dense path) and SQLite `metadata_json` (BM25 path) for both tiers.
4. `Candidate.quality_tier` is set for dense hits (Qdrant payload), BM25 hits (SQLite metadata), and warm-only hits (SQLite metadata, default `"nominal"` if absent).
5. Setting `degraded_rrf_penalty: 0.0` in config restores original behaviour (no regression for existing tests).
6. All 24 existing tests continue to pass.

---

## CP-PRD2 — Citation compliance hardening for qwen2.5:7b

### Problem

The grounding instructions in `packager.py` (`_build_grounding_instructions()`) were written for a general LLM and are not tuned for `qwen2.5:7b-instruct`. In practice, the model produces citation-free prose when it rephrases rather than quotes, buries `[D#.C#]` markers at the end of paragraphs instead of inline, and occasionally switches to `[1]`-style numeric citations when multiple documents are present. The verifier in `verifier.py` checks that citations are syntactically present but does not measure **citation density** (fraction of factual sentences that carry a citation). An answer with one `[D1.C1]` at the end and five un-cited factual claims passes verification but is unreliable.

Current grounding instruction weaknesses:
- No explicit instruction to cite after **every factual claim** — only instructs to use the format
- The "not found" escape hatch is a single sentence that a 7b model may ignore when partial evidence exists
- No instruction to avoid numeric `[1]`-style fallback citations

### Fix

#### 1. Update grounding prompt in `packager.py`

In `_build_grounding_instructions()`, insert the following block into the `base` f-string **between the existing `OUTPUT DISCIPLINE` block (rule 8) and the `FORMAT:` line**. Do not remove any existing rules.

Concretely: in the `base` f-string, find the line:

```
8) Do not mention these rules. Do not reference "evidence blocks" in prose. Just answer with citations.
```

Insert a blank line after it, then append the `CITATION RULES` block below, followed by another blank line, so the end of `base` reads:

```
OUTPUT DISCIPLINE
8) Do not mention these rules. Do not reference "evidence blocks" in prose. Just answer with citations.

CITATION RULES (NON-NEGOTIABLE):
1. Every factual sentence MUST end with at least one [D#.C#] citation.
   Do NOT write a factual sentence without a citation at the end.
2. Use ONLY the [D#.C#] format. Never use [1], (1), footnotes, or any other format.
3. If you are not sure which chunk supports a claim, do NOT make the claim.
4. If the evidence chunks do not contain the answer, output exactly:
   "Not found in selected sources." and nothing else.

FORMAT:
{format_instruction}
```

#### 2. Citation density metric in `verifier.py`

Add a `citation_density` float to `VerifiedAnswerResult` in `src/rag/models/schemas.py`:

```python
@dataclass
class VerifiedAnswerResult:
    # ... existing fields ...
    citation_density: float = 1.0   # fraction of factual sentences with ≥1 citation
```

Add `_compute_citation_density` as a **module-level function** in `verifier.py` (alongside the existing `_extract_tokens` helper, not nested inside `verify_answer()`):

```python
def _compute_citation_density(text: str) -> float:
    """Fraction of factual sentences that carry at least one [D#.C#] citation.

    Heuristic sentence split on '.', '?', '!'. Accepts abbreviation false
    positives as an acceptable approximation for a diagnostic-only metric.
    A sentence is 'factual' if it has >8 words and does not start with
    'Note:', 'Warning:', or 'Not found'.
    """
    # Mask the dot inside [D#.C#] so the splitter does not fragment citations.
    # [D1.C1] → [D1_C1]; we search for the masked form below.
    masked = re.sub(r"\[D(\d+)\.C(\d+)\]", r"[D\1_C\2]", text)
    sentences = re.split(r"[.?!]", masked)
    factual = []
    for s in sentences:
        s = s.strip()
        if len(s.split()) > 8 and not s.startswith(("Note:", "Warning:", "Not found")):
            factual.append(s)
    if not factual:
        return 1.0
    cited = sum(1 for s in factual if re.search(r"D\d+_C\d+", s))
    return cited / len(factual)
```

Note: `re` is already imported at the top of `verifier.py`; do not add a second `import re` inside this function.

In `verify_answer()`, add the computation **after the `if error_issues / elif / else` block that sets `status` and `final_text`, immediately before the final `return VerifiedAnswerResult(...)` call** (not before the recursive regeneration `return verify_answer(...)` call on line 137):

```python
density = _compute_citation_density(final_text)
```

Pass the result to `VerifiedAnswerResult(... citation_density=density ...)`.

This is a **diagnostic metric only** — the pipeline does not fail or retry based on low density. It surfaces in the result so callers and tests can assert on it.

#### 3. Config key (`config/rag_config.yaml`)

Add a new `query:` section under the `retrieval_profiles_v1:` root key (alongside the existing `models:`, `retrieval_and_fusion:`, etc.):

```yaml
retrieval_profiles_v1:
  # ... existing sections ...
  query:
    min_citation_density_warn: 0.7   # log WARNING if density falls below this
```

#### 4. `RAGConfig` update (`src/rag/config.py`)

Add the `query` field to the `RAGConfig` dataclass **as the last field** (Python dataclasses require fields with defaults to follow all fields without defaults; all existing `RAGConfig` fields have no defaults):

```python
@dataclass
class RAGConfig:
    # ... existing fields (all without defaults) ...
    query: Dict[str, Any] = field(default_factory=dict)   # MUST be last
```

In `RAGConfig.from_dict()`, add:

```python
query=profiles.get("query", {}),
```

#### 5. Warning log in `verifier.py`

Two separate placements:

**Module level** — add at the top of `verifier.py` alongside the existing `import re` and other imports:

```python
import logging
_log = logging.getLogger(__name__)
```

**Inside `verify_answer()`** — add immediately after `density = _compute_citation_density(final_text)`:

```python
threshold = rag_config.query.get("min_citation_density_warn", 0.7)
if density < threshold:
    _log.warning("citation density %.2f below threshold %.2f", density, threshold)
```

`rag_config.query` is a `Dict` (loaded in step 4 above). `rag_config` is already in scope in `verify_answer()`.

### Files touched
- `src/rag/query/packager.py` — `_build_grounding_instructions()`: append four citation rules
- `src/rag/query/verifier.py` — `_compute_citation_density()` helper + density computation + warning log
- `src/rag/models/schemas.py` — `VerifiedAnswerResult.citation_density`
- `config/rag_config.yaml` — new `query:` section
- `src/rag/config.py` — `RAGConfig.query` field + `from_dict()` loader

### Acceptance criteria
1. `VerifiedAnswerResult.citation_density` is populated on every query result (not `None`, not missing).
2. A fabricated answer with no citations produces `citation_density == 0.0`.
3. A fully cited answer (every factual sentence has `[D#.C#]`) produces `citation_density == 1.0`.
4. The updated grounding prompt does not cause the "not found" path to stop working (existing not-found tests continue to pass).
5. All 24 existing tests continue to pass.

---

## CP-PRD3 — Per-source failure details in `IngestResult`

### Problem

`IngestResult` currently exposes only aggregate counts (`ok`, `degraded`, `failed`) and a top-level `status`. When a source fails, the caller knows *that* a failure happened but not *which* URL failed or *why*. In a production workflow with 20+ sources, the caller must query the SQLite `source` table manually to find the failing URL and error reason — there is no programmatic way to surface this without a second DB call.

The internal `SourceResult` list is already computed in `orchestrator.py` (variable `source_results` at line 144) but dropped before the final return.

Note: `IngestResult` is defined in `src/rag/ingest/orchestrator.py`, not in `schemas.py`. `SourceSummary` (new) goes in `schemas.py` and is imported by `orchestrator.py`.

### Fix

#### 1. Add `SourceSummary` dataclass to `src/rag/models/schemas.py`

```python
@dataclass
class SourceSummary:
    url: str
    status: str          # "completed" | "failed" | "degraded" | "skipped"
    chunks_added: int
    error_reason: str | None   # None when status != "failed"
    quality_tier: str          # "nominal" | "degraded" | "n/a"
```

`status` values map from `SourceResult.status` as follows:
- `"done"` → `"completed"`
- `"degraded"` → `"degraded"`
- `"failed"` → `"failed"`
- `"skipped"` → `"skipped"`

`quality_tier` values map from `SourceResult.quality_tier` (which uses uppercase) as follows:
- `"OK"` → `"nominal"`
- `"DEGRADED"` → `"degraded"`
- `None` or `"FAILED"` or any other value → `"n/a"`

#### 2. Add `source_results` field to `IngestResult` in `src/rag/ingest/orchestrator.py`

There is no circular import: `models/schemas.py` imports nothing from `ingest/`. Add the import at the top of `orchestrator.py` alongside the existing imports:

```python
from ..models.schemas import SourceSummary
```

Also add `List` to the existing `from typing import ...` line if not already present.

Also add `field` to the existing `from dataclasses import dataclass` line: `from dataclasses import dataclass, field`.

Then add the field to `IngestResult`:

```python
@dataclass
class IngestResult:
    # ... existing fields ...
    source_results: List[SourceSummary] = field(default_factory=list)
```

#### 3. Populate in `orchestrator.py`

After the per-source loop (after the `source_results` list is fully built), before Step 5 (BM25 build), add a mapping loop. The `url` must be paired from the outer `urls` list because `SourceResult` has no `url` field — pair by index:

```python
_status_map = {"done": "completed", "degraded": "degraded", "failed": "failed", "skipped": "skipped"}
_tier_map = {"OK": "nominal", "DEGRADED": "degraded"}

summaries = []
for url, sr in zip(urls, source_results):
    summaries.append(SourceSummary(
        url=url,
        status=_status_map.get(sr.status, sr.status),
        chunks_added=sr.chunk_count,
        error_reason=sr.error_reason,
        quality_tier=_tier_map.get(sr.quality_tier or "", "n/a"),
    ))
```

Then add `source_results=summaries` to the returned `IngestResult`.

**Important**: `zip(urls, source_results)` is safe because the orchestrator appends exactly one `SourceResult` per URL in the `urls` loop (including the `except` branch which also appends a failed `SourceResult`). The `len(source_results) == len(urls)` invariant holds by construction.

Also update the early-exit path (Qdrant init failure) to return an `IngestResult` with `source_results` populated with a failed `SourceSummary` for each URL:

```python
return IngestResult(
    # ... existing fields ...
    source_results=[
        SourceSummary(url=u, status="failed", chunks_added=0,
                      error_reason="qdrant_init_failed", quality_tier="n/a")
        for u in urls
    ],
)
```

#### 4. Expose via `main.py`

`ingest()` returns the `IngestResult` directly from `run_ingest()` unchanged. Confirm `source_results` is passed through by reading `main.py` — no code change needed there.

### Files touched
- `src/rag/models/schemas.py` — new `SourceSummary` dataclass
- `src/rag/ingest/orchestrator.py` — new `source_results` field on `IngestResult`; populate summaries; early-exit path update
- `src/rag/main.py` — read-only verification that `IngestResult` is returned unmodified (no change expected)

### Acceptance criteria
1. `IngestResult.source_results` has one entry per URL passed to `ingest()`.
2. For a failed source: `source_results[i].status == "failed"` and `source_results[i].error_reason` is non-empty.
3. For a degraded source: `source_results[i].status == "degraded"` and `source_results[i].quality_tier == "degraded"`.
4. For a successful source: `source_results[i].status == "completed"` and `source_results[i].error_reason is None`.
5. `len(source_results) == len(urls)` passed to `ingest()`.
6. All 24 existing tests continue to pass.

---

## CP-PRD4 — `create_ckb` / `upsert_ckb` build_status preservation

### Problem

`create_ckb()` calls `upsert_ckb(conn, ckb_id, ckb_name, build_status="building")` which executes:

```sql
INSERT INTO ckb (ckb_id, name, config_version, build_status, created_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(ckb_id) DO UPDATE SET
    build_status = excluded.build_status,
    updated_at = ?
```

The `ON CONFLICT` clause unconditionally overwrites `build_status` with `"building"` — even when the CKB is `"ready"`. If `create_ckb()` is called a second time (idempotent pattern: create-if-not-exists), a CKB that was `"ready"` with indexed chunks becomes `"building"` again. The `query()` pipeline does not gate on `build_status`, so queries still work — but callers who poll `build_status` to detect readiness will see a stale `"building"` value indefinitely after the second `create_ckb()` call, believing the CKB is still being built.

Root cause: `upsert_ckb` has no "preserve if already set" branch.

### Fix

#### 1. Change `upsert_ckb` in `src/rag/db/ops_ingest_run.py`

**Remove the `build_status` parameter** from the Python function signature — it is no longer needed because the SQL hardcodes `'building'` for new inserts and the CASE expression governs conflicts. The new signature:

```python
def upsert_ckb(
    conn: sqlite3.Connection,
    ckb_id: str,
    name: str,
    config_version: str = "phase1_v1"
) -> None:
```

Replace the current SQL with a conditional update that only sets `build_status = 'building'` when the existing row is `'pending'` or `'building'` (never resets `'ready'` or `'failed'`):

```sql
INSERT INTO ckb (ckb_id, name, config_version, build_status, created_at, updated_at)
VALUES (?, ?, ?, 'building', ?, ?)
ON CONFLICT(ckb_id) DO UPDATE SET
    name = excluded.name,
    config_version = excluded.config_version,
    updated_at = excluded.updated_at,
    build_status = CASE
        WHEN ckb.build_status IN ('pending', 'building') THEN 'building'
        ELSE ckb.build_status
    END
```

The Python call becomes:

```python
now = datetime.now(timezone.utc).isoformat()
conn.execute(sql, (ckb_id, name, config_version, now, now))
conn.commit()
```

Behaviour after fix:
- First call (new CKB, no row): inserts with `build_status = 'building'` ✓
- Call when CKB is `'building'` (ingest in progress): keeps `'building'` ✓
- Call when CKB is `'ready'`: preserves `'ready'` — no longer resets ✓
- Call when CKB is `'failed'`: preserves `'failed'` ✓
- Call when CKB is `'pending'`: transitions to `'building'` ✓

#### 2. `update_ckb_status()` is unaffected

`update_ckb_status(conn, ckb_id, build_status)` does a direct `UPDATE ckb SET build_status=? WHERE ckb_id=?` — this is the function used by `orchestrator.py` to set `'ready'` or `'failed'` at the end of an ingest run. It remains correct and unchanged.

#### 3. Update `create_ckb` call site in `main.py`

Remove the `build_status="building"` argument from the `upsert_ckb` call (the parameter no longer exists):

```python
# Before:
upsert_ckb(conn, ckb_id, ckb_name, build_status="building")

# After:
upsert_ckb(conn, ckb_id, ckb_name)
```

Update the `create_ckb` docstring in two places:

1. The one-liner description at the top of the docstring should read:
   > "Idempotent — safe to call multiple times on the same ckb_id; does not reset a ready CKB."

2. Step 5 in the numbered Steps list inside the same docstring should read:
   > `5. upsert_ckb(conn, ckb_id, ckb_name)`

#### 4. Update `orchestrator.py` call site

`orchestrator.py` line 119 also calls `upsert_ckb(conn, ckb_id, ckb_name, build_status="building")`. Remove the `build_status` argument there as well:

```python
# Before:
upsert_ckb(conn, ckb_id, ckb_name, build_status="building")

# After:
upsert_ckb(conn, ckb_id, ckb_name)
```

### Files touched
- `src/rag/db/ops_ingest_run.py` — `upsert_ckb()`: remove `build_status` parameter; new SQL
- `src/rag/main.py` — remove `build_status="building"` arg; update docstring
- `src/rag/ingest/orchestrator.py` — remove `build_status="building"` arg from its `upsert_ckb` call

### Acceptance criteria
1. `create_ckb()` called on an existing `'ready'` CKB leaves `build_status == 'ready'`.
2. `create_ckb()` called on a new CKB sets `build_status == 'building'`.
3. `ingest()` called after `create_ckb()` (new CKB path) still transitions to `'ready'` on success via `update_ckb_status()`.
4. `create_ckb()` called on a `'building'` CKB leaves `build_status == 'building'`.
5. All 24 existing tests continue to pass (test_i specifically checks CKB isolation; must remain green).

---

## Implementation order (recommended)

| Order | CP | Reason |
|-------|----|--------|
| 1 | CP-PRD4 | Minimal change, zero risk, fixes a correctness bug |
| 2 | CP-PRD3 | Additive only (new field + new dataclass), no logic change |
| 3 | CP-PRD1 | Requires config + schema + retriever + reranker + planner + pipeline changes, but no prompt change |
| 4 | CP-PRD2 | Prompt + metric; depends on schema changes from PRD1 (`VerifiedAnswerResult`) |

---

## Out of scope for this patch

- Streaming (`token_callback`) — already implemented; no spec change needed.
- VRAM sequencing (`keep_alive=0` + eviction wait) — hardware-bound on RTX 4070 8GB; no safe change possible without OOM risk.
- Cross-encoder lazy loading — already implemented correctly.
- BM25 + Qdrant index rebuild on schema changes — handled by existing `check_readiness()`.
