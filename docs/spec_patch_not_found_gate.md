# Spec Patch — Not-Found Gate Rebuild + Retrieval Quality Fixes

**Status**: Draft — awaiting approval  
**Date**: 2026-04-24  
**Context**: Golden-QA evaluation (eval_20260424_101354) showed all 12 stress_science questions returning "Not found" while stress_legal worked correctly. Deep code analysis revealed two independent problems: (1) the Qdrant index can silently diverge from SQLite after re-ingest, causing empty evidence; (2) the 4-signal AND gate is structurally broken — Signal 1 can never fire given the diversity cap, so the gate cannot produce `is_not_found=True` for non-empty evidence. A third issue — `max_per_doc_post_rerank=2` is a blunt constant that discards the most relevant chunks on focused queries. All three require spec-level changes.

---

## Overview

Three checkpoints, all in `retrieval_profiles_v1` space:

| Checkpoint | Label | Problem fixed |
|---|---|---|
| CP-GATE-1 | Index Consistency | Stale Qdrant silently produces empty evidence |
| CP-GATE-2 | Adaptive Diversity Cap | Hard cap of 2 per doc discards best chunks on focused queries |
| CP-GATE-3 | Not-Found Gate Rebuild | Signal 1 dead code; Signal 2 domain-locked; Signal 4 logit-unsafe |

Implement in order: CP-GATE-1 confirms whether the eval failures are retrieval-level (empty evidence) or gate-level (threshold failures). CP-GATE-2 and CP-GATE-3 are independent of each other once CP-GATE-1 is resolved.

---

## CP-GATE-1 — Qdrant Index Consistency

### Problem

Chunk IDs are content-hash-based and change when a document is re-ingested (content changed or chunking changed). During re-ingest:
- SQLite: new rows with new chunk IDs are written.
- BM25: index is rebuilt from SQLite — always in sync.
- Qdrant: `ensure_collection()` is called (creates if not exists). **Old vector points are never deleted.** Old chunk IDs remain in Qdrant even though they no longer exist in SQLite.

At query time, `CrossEncoderReranker` fetches chunk texts from SQLite by the chunk_ids returned by Qdrant. If none match, `valid_pairs = []` → `evidence = []` → empty-evidence guard fires → `is_not_found = True`. This is silent: no error, no log, just "Not found in selected sources."

The eval failures for stress_science are consistent with this failure mode.

### Fix — two parts

#### Part 1A: Wipe Qdrant collection on re-ingest

In `src/rag/index/qdrant_store.py`, add a `recreate_collection()` method that **drops and recreates** the collection. The ingest orchestrator calls this before upserting new embeddings instead of `ensure_collection()`.

```python
def recreate_collection(self) -> None:
    """Drop and recreate the collection. Call at the start of a full re-ingest."""
    self.delete_collection()   # reuses existing method; no-op if collection absent
    self.ensure_collection()
```

In `src/rag/ingest/orchestrator.py` (or wherever Qdrant upsert happens during ingest), replace the `ensure_collection()` call with `recreate_collection()` at the start of each CKB's ingest run. Incremental add-later (new sources only, not re-processed sources) should still use `ensure_collection()` — only full re-ingest of an existing source calls `recreate_collection()`.

Decision rule: call `recreate_collection()` if and only if the batch contains at least one URL that was previously ingested (`status='done'` in the `source` table). New-only batches use `ensure_collection()`.

The check must happen **before** the Qdrant init call in `run_ingest()`. `conn`, `ckb_id`, `urls`, and `canonicalize_url` are all already in scope at that point. Replace the Step 3 block with:

```python
# Step 3: Initialize Qdrant collection — recreate if re-ingesting, ensure otherwise
canonical_urls = [canonicalize_url(u) for u in urls]
if not canonical_urls:
    has_prior_ingest = False
else:
    placeholders = ",".join("?" * len(canonical_urls))
    has_prior_ingest = conn.execute(
        "SELECT COUNT(*) FROM source "
        "WHERE ckb_id = ? AND status IN ('done', 'degraded') "
        f"AND canonical_url IN ({placeholders})",
        [ckb_id, *canonical_urls],
    ).fetchone()[0] > 0

try:
    qdrant_store = QdrantStore(ckb_id, config.runtime, base_dir=config.ckb_base_dir)
    if has_prior_ingest:
        qdrant_store.recreate_collection()   # drop stale points from prior run
    else:
        qdrant_store.ensure_collection()     # first-time ingest: create if absent
except Exception as e:
    logger.error("Failed to initialize Qdrant collection: %s", e)
    update_ingest_run(conn, ingest_run_id, status="failed", stats_json={"error": str(e)})
    update_ckb_status(conn, ckb_id, "failed")
    return IngestResult(
        ckb_id=ckb_id,
        ingest_run_id=ingest_run_id,
        status="failed",
        sources_ok=0,
        sources_degraded=0,
        sources_failed=len(urls),
        total_chunks=0,
        total_time_ms=int((time.time() - start_time) * 1000),
        source_results=[
            SourceSummary(url=u, status="failed", chunks_added=0,
                          error_reason="qdrant_init_failed", quality_tier="n/a")
            for u in urls
        ],
    )
```

**Partial re-ingest limitation**: `recreate_collection()` wipes *all* Qdrant points for the collection — including vectors for sources not in the current batch. To add new sources without re-processing old ones, pass **only the new URLs** in `urls`; none will have `status='done'`, so `ensure_collection()` is called and existing vectors are preserved. Never mix previously-ingested and new URLs in a single `run_ingest()` call if you want to retain dense-retrieval coverage for the old sources.

#### Part 1B: Spot-check at session creation

Extend the **existing** Qdrant health-check loop in `create_session()` to run the spot-check in the same iteration, reusing the `store` object already open. Do **not** add a separate loop after the health check — creating a second `QdrantStore` on the same path would fail on Windows due to RocksDB's exclusive file lock.

Add the following to `session.py`'s top-level imports:

```python
import sqlite3
from ..db.connection import get_db
```

Replace the entire existing health-check loop (`for ckb_id in ckb_ids: ...`) with:

```python
for ckb_id in ckb_ids:
    try:
        store = QdrantStore(ckb_id, ckb_config, base_dir=ckb_base)
        collection_info = store.client.get_collection(store.collection_name)
        if collection_info is None:
            raise SessionCreationError(
                f"Qdrant collection {store.collection_name} not found for CKB {ckb_id}"
            )

        # Spot-check: sample up to 20 chunk_ids from Qdrant, verify they exist in SQLite.
        # Reuses the same store instance — no second Qdrant client opened.
        db_path = ckb_base / ckb_id / "data.db"
        db_conn = get_db(db_path)
        try:
            sample = _sample_qdrant_chunk_ids(store, n=20)
            if sample:
                found = _count_matching_chunk_ids(db_conn, sample)
                match_rate = found / len(sample)
                if match_rate < 0.80:
                    raise SessionCreationError(
                        f"CKB {ckb_id!r}: Qdrant index is stale "
                        f"({match_rate:.0%} of sampled chunk IDs exist in SQLite). "
                        f"Re-ingest this CKB to resync."
                    )
        finally:
            db_conn.close()

    except SessionCreationError:
        raise  # propagate spot-check and collection-not-found errors unchanged
    except QdrantUpsertError as e:
        raise SessionCreationError(f"Qdrant unavailable for {ckb_id}: {e}") from e
    except Exception as e:
        if "already accessed" in str(e).lower():
            continue
        raise SessionCreationError(f"Qdrant check failed for {ckb_id}: {e}") from e
```

Helper signatures (both private, defined in `session.py`):

```python
def _sample_qdrant_chunk_ids(store, n: int) -> List[str]:
    """Scroll up to n points from the Qdrant collection, return chunk_id from payload.

    Accepts the QdrantStore instance already open in the health-check loop.
    """
    try:
        points, _ = store.client.scroll(store.collection_name, limit=n, with_payload=True)
        return [p.payload.get("chunk_id", "") for p in points if p.payload.get("chunk_id")]
    except Exception:
        return []  # Qdrant unavailable — handled by prior health check


def _count_matching_chunk_ids(conn: sqlite3.Connection, chunk_ids: List[str]) -> int:
    """Return count of chunk_ids that exist in SQLite chunk table."""
    if not chunk_ids:
        return 0
    placeholders = ",".join("?" * len(chunk_ids))
    row = conn.execute(
        f"SELECT COUNT(*) FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchone()
    return row[0] if row else 0
```

#### Config changes

None required. This is entirely in code.

#### Schema changes

None required.

### Acceptance criteria (CP-GATE-1)

1. **Stale-index detection**: given a CKB whose Qdrant collection has chunk_ids that do not exist in SQLite, `create_session()` raises `SessionCreationError` with message containing "stale".
2. **Clean-index pass**: given a freshly ingested CKB, `create_session()` succeeds.
3. **Re-ingest sync**: after a full re-ingest, Qdrant chunk_ids match SQLite. Specifically: the spot-check in `create_session()` succeeds on the re-ingested CKB.
4. **Add-later safe**: ingesting new URLs into an existing CKB does not wipe existing Qdrant points.
5. **Golden eval Q9 regression**: after re-ingesting stress_science (to sync Qdrant with SQLite), re-running `python scripts/run_golden_eval.py --questions Q9` returns `not_found=False`.

### Files touched

- `src/rag/index/qdrant_store.py` — add `recreate_collection()`
- `src/rag/ingest/orchestrator.py` — call `recreate_collection()` for re-processed sources
- `src/rag/query/session.py` — add spot-check + two private helpers

---

## CP-GATE-2 — Intent-Aware Diversity Cap

### Problem

`max_per_doc_post_rerank = 2` is a hard constant in the config. The reranker applies it unconditionally. For a focused lookup query ("How many convolutional layers does CCNN have?"), the answer lives entirely in one document. The cap discards chunks 3+ from that document and fills the evidence window with irrelevant chunks from other docs. This reduces both recall and generation quality for any query that is naturally single-source.

For a comparison or synthesis query ("Compare approach X with approach Y"), the cap is beneficial — it forces breadth.

The planner already sets `plan.rerank.max_per_doc_post_rerank` from config; the fix is to make the planner set this dynamically per query intent rather than reading a fixed value.

### Fix

#### Config changes (`config/rag_config.yaml`)

Replace the single `max_per_doc_post_rerank` value under `dedup_and_diversity` with an intent-keyed map:

```yaml
dedup_and_diversity:
  max_per_doc_pre_rerank: 3          # unchanged
  max_per_doc_post_rerank: 2         # default fallback (used if intent not in map below)
  max_per_doc_post_rerank_by_intent: # intent-aware override; keys are the full taxonomy from understanding.py
    lookup: 5        # single-source focused query
    verification: 4  # fact-check; answer lives in one place
    evidence: 3      # find supporting material; moderate breadth
    timeline: 3      # chronological; often single-source but multi-chunk
    explanation: 3   # how/why; may span a document
    comparison: 2    # must draw from multiple sources
    other: 2         # unknown intent; preserve breadth
  within_doc_span_dedup:             # unchanged
    enabled: true
    mode: "span_overlap"
  exclusions:                        # unchanged
    exclude_boilerplate: true
    exclude_duplicates: true
```

Intent keys are the **complete set** of labels produced by `understanding.py`: `lookup`, `verification`, `evidence`, `timeline`, `explanation`, `comparison`, `other`. No other labels are ever produced; the fallback `max_per_doc_post_rerank: 2` applies only when the map key is absent (defensive, not expected in normal operation).

#### Schema changes (`src/rag/models/schemas.py`)

No schema changes required. `RetrievalPlan.rerank.max_per_doc_post_rerank` is already an `int` field. The planner sets it at plan-build time — the intent-aware value just means the planner computes it differently.

#### Code changes (`src/rag/query/planner.py`)

In `build_retrieval_plan()`, when populating the rerank block, read the intent-aware map:

```python
# Intent-aware post-rerank diversity cap
# Note: dedup_diversity = rag_config.dedup_and_diversity is already assigned above in build_retrieval_plan()
intent = qur.intent_label  # str, one of: lookup, verification, evidence, timeline, explanation, comparison, other
intent_map = dedup_diversity.get("max_per_doc_post_rerank_by_intent", {})
max_per_doc_post = intent_map.get(intent, dedup_diversity.get("max_per_doc_post_rerank", 2))
```

Replace the existing constant read of `max_per_doc_post_rerank` with `max_per_doc_post`.

No other files change — the reranker already reads `plan.rerank.max_per_doc_post_rerank` and applies it.

### Acceptance criteria (CP-GATE-2)

1. `lookup` queries produce `plan.rerank.max_per_doc_post_rerank == 5`. `verification` produces `4`. `comparison` produces `2`. `other` produces `2`.
2. All 7 intent labels (`lookup`, `verification`, `evidence`, `timeline`, `explanation`, `comparison`, `other`) map to an explicit value in `max_per_doc_post_rerank_by_intent`; none fall through to the default in normal operation.
3. An unrecognized intent string (e.g. a test-injected value not in the map) falls back to `max_per_doc_post_rerank: 2`.
4. For golden eval Q9 (CCNN — `understand_query` expected to classify as `lookup`), the reranker no longer caps at 2 chunks from scientific.pdf. Evidence includes ≥ 3 chunks from that document.
5. Existing test suite continues to pass (no regression on comparison/synthesis queries).

### Files touched

- `config/rag_config.yaml` — add `max_per_doc_post_rerank_by_intent` map
- `src/rag/query/planner.py` — read intent-aware cap

---

## CP-GATE-3 — Not-Found Gate Rebuild

### Problem

The 4-signal AND gate (`is_not_found = fired_count == applicable_count`) has three independent defects:

**Signal 1 — dead code**  
`distinct_doc_count / n < 0.15` can never be True. `max_per_doc_post_rerank = 2` (applied inside the reranker, before the gate sees the evidence) means any doc contributes at most 2 chunks. So `distinct_doc_count ≥ n/2`, which gives `distinct_doc_count/n ≥ 0.5`, always above the 0.15 threshold. Signal 1 counts in `applicable_count` but never fires — the AND gate can never reach `fired_count == applicable_count`. The entire gate is permanently disabled for non-empty evidence.

**Signal 2 — NER-locked, domain-specific**  
`qur.entities` is populated by SpaCy NER (persons, orgs, locations, dates, etc.). For any domain that isn't standard named entities — science ("CCNN", "TRANCOS"), legal statutes ("s. 119.011(12)"), medical drug names, financial ticker symbols — SpaCy finds nothing. Signal 2 is then skipped (`applicable_count` drops by 1). The gate only evaluates 2 signals (Signals 3 and 4), both of which would need to fire simultaneously. More importantly, Signal 2's intent — "do the query's important terms appear in the evidence?" — is perfectly domain-agnostic if reformulated around BM25 query terms instead of NER.

**Signal 4 — unsafe for raw logits**  
The cross-encoder returns raw logits (observed range roughly −10 to +10). The guard `if score_rank1 <= 0.0` fires Signal 4 even when the top chunk has logit −0.001 (barely below neutral) — a false positive. The ratio formula `(score_rank1 − score_rank_k) / score_rank1` is also undefined/misleading when `score_rank1` is a small positive value with a negative denominator effect. Signal 4 needs an absolute logit floor to distinguish "not confident" from "slightly below neutral."

### Fix — three sub-parts

#### Config changes (`config/rag_config.yaml`)

Replace the entire `not_found_policy` block under `early_exits_and_not_found_policy`:

```yaml
early_exits_and_not_found_policy:
  early_exit_stage: "post_rerank"
  not_found_policy:
    decision_rule: "multi_signal_gate_all_true"
    response_text: "Not found in selected sources"
    signal_definitions:

      thin_retrieval:
        description: "Retrieval produced very few candidates — query likely off-topic for this CKB"
        metric: "total_candidate_count_before_rerank"
        threshold: 4            # fire if total candidates < 4
        # Replaces dead Signal 1 (low_doc_diversity). Signal 1 was unreachable because
        # max_per_doc_post_rerank=2 guarantees distinct_doc_count/n >= 0.5 >> 0.15.

      low_lexical_coverage:
        description: "BM25 query terms are largely absent from top evidence text"
        metric: "bm25_terms_found_in_evidence / total_bm25_terms"
        threshold: 0.20         # fire if fewer than 20% of BM25 terms appear in any evidence chunk
        # Replaces Signal 2 (low_entity_overlap). NER-based extraction missed domain-specific
        # terms (model names, statute IDs, drug names). BM25 query terms are always available,
        # domain-agnostic, and directly measure lexical coverage in evidence.
        # Never skipped — always applicable (BM25 query always has non-stop terms).

      weak_bm25_anchoring:
        description: "BM25 contributed very few candidates to final evidence pool"
        metric: "bm25_sourced_in_evidence / evidence_count"
        threshold: 0.10         # unchanged from Signal 3

      flat_rerank_confidence:
        description: "Top reranked chunk not meaningfully above rest, or all chunks score below neutral"
        metric: "(score_rank1 - score_rank_k) / |score_rank1|  AND  score_rank1 >= logit_floor"
        threshold: 0.05         # ratio threshold unchanged
        logit_floor: -1.0       # NEW: if score_rank1 < logit_floor, signal fires regardless of ratio
        # Fixes raw-logit safety: score of -0.001 is not "confident not-found", score of -3.0 is.
```

#### Schema changes (`src/rag/models/schemas.py`)

No schema changes. `NotFoundDecision` already has `fired_signals`, `signal_values`, and `is_not_found`. Signal names change but the dataclass fields are string-typed.

#### Code changes — `src/rag/query/not_found.py`

Full rewrite of `evaluate_not_found()`. The function signature is unchanged. The `chunk_texts` parameter is repurposed for lexical coverage (Signal 2 replacement) — same data, different use.

Add a new parameter `candidate_count: int = 0` for Signal 1 replacement (thin retrieval). The caller (pipeline.py) passes `len(candidates.candidates)` before the reranker runs.

```python
def evaluate_not_found(
    evidence: RerankedEvidenceList,
    qur: QueryUnderstandingResult,
    config: dict,
    chunk_texts: Optional[Dict[str, str]] = None,
    candidate_count: int = 0,    # NEW — total candidates before reranking
) -> NotFoundDecision:
```

**Signal 1 replacement — thin_retrieval**:
```python
threshold_thin = signal_defs["thin_retrieval"]["threshold"]
applicable_count += 1
signal_values["thin_retrieval"] = float(candidate_count)
if candidate_count < threshold_thin:
    fired_signals.append("thin_retrieval")
```

**Signal 2 replacement — low_lexical_coverage**:

The BM25 query is available on `qur` as `qur.bm25_query` (or `qur.standalone_query` if bm25_query is not separately stored — see note below). Extract non-stop-word terms of length ≥ 3 characters. Check if each term appears (case-insensitive substring) in any evidence chunk text.

> **Note on placement**: `_STOPWORDS` and `_extract_bm25_terms` are defined at module level (outside `evaluate_not_found`). The inline listing below is for readability only; the complete skeleton further down is authoritative for placement.

```python
# Extract BM25 terms from the standalone query (stop-word removed, lowercased)
import re

_STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","up","about","into","through",
    "this","that","these","those","it","its","what","which","who","whom","how","when",
    "where","why","and","or","but","not","no","nor","so","yet","both","either",
    "than","then","just","also","as","if","any","each","all","some","such","more",
}

def _extract_bm25_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-\(\)\.]*", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]

threshold_lex = signal_defs["low_lexical_coverage"]["threshold"]
bm25_terms = _extract_bm25_terms(qur.standalone_query)
applicable_count += 1   # always applicable — no skip branch

if not bm25_terms:
    # Degenerate: pure stop-word query — conservative: do not fire
    value_lex = 1.0
else:
    resolved = chunk_texts or {}
    all_text = " ".join(resolved.values()).lower()
    matched = sum(1 for t in bm25_terms if t in all_text)
    value_lex = matched / len(bm25_terms)

signal_values["low_lexical_coverage"] = value_lex
if value_lex < threshold_lex:
    fired_signals.append("low_lexical_coverage")
```

**Signal 3 — weak_bm25_anchoring (unchanged detection logic, key and signal name renamed)**:

```python
threshold_3 = signal_defs["weak_bm25_anchoring"]["threshold"]
bm25_sourced = sum(1 for c in chunks if "bm25" in c.source_retrievers)
value_3 = bm25_sourced / n
signal_values["weak_bm25_anchoring"] = value_3
applicable_count += 1
if value_3 < threshold_3:
    fired_signals.append("weak_bm25_anchoring")
```

The YAML key is renamed from `weak_lexical_anchoring_bm25_low_contribution` → `weak_bm25_anchoring`. The fired signal name also changes to `"weak_bm25_anchoring"` (must match in both `fired_signals` and `signal_values`). The detection logic — `"bm25" in c.source_retrievers` — is unchanged. The `_SIGNAL_YAML_KEYS` indirection dict is eliminated by the full rewrite; all four signals now key into `signal_defs` directly.

**Signal 4 — logit floor fix**:
```python
threshold_4 = signal_defs["flat_rerank_confidence"]["threshold"]
logit_floor  = signal_defs["flat_rerank_confidence"].get("logit_floor", -1.0)
applicable_count += 1

score_rank1 = chunks[0].rerank_score
score_rank_k = chunks[-1].rerank_score

if score_rank1 < logit_floor:
    # All chunks score well below neutral — reranker found nothing relevant
    value_4 = 0.0
    fired_signals.append("flat_rerank_confidence")
elif abs(score_rank1) < 1e-9:
    # Near-zero denominator guard
    value_4 = 0.0
    fired_signals.append("flat_rerank_confidence")
else:
    value_4 = (score_rank1 - score_rank_k) / abs(score_rank1)
    if value_4 < threshold_4:
        fired_signals.append("flat_rerank_confidence")

signal_values["flat_rerank_confidence"] = value_4
```

Note: `abs(score_rank1)` in the denominator instead of `score_rank1` makes the ratio well-defined for both positive and negative top scores.

#### Code changes — `src/rag/query/pipeline.py`

Pass `candidate_count` to `evaluate_not_found()`:

```python
not_found_decision = evaluate_not_found(
    evidence,
    qur,
    rag_config.early_exits_and_not_found_policy,
    chunk_texts,
    candidate_count=len(candidates.candidates),   # NEW
)
```

#### Complete `evaluate_not_found()` function skeleton

The four signal blocks above slot into this exact skeleton. Carry the empty-evidence guard and zero-applicable guard over unchanged from the current code.

```python
import re
from typing import Dict, List, Optional

# Module-level helper (not nested inside the function)
_STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","up","about","into","through",
    "this","that","these","those","it","its","what","which","who","whom","how","when",
    "where","why","and","or","but","not","no","nor","so","yet","both","either",
    "than","then","just","also","as","if","any","each","all","some","such","more",
}

def _extract_bm25_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-\(\)\.]*", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]


def evaluate_not_found(
    evidence: RerankedEvidenceList,
    qur: QueryUnderstandingResult,
    config: dict,
    chunk_texts: Optional[Dict[str, str]] = None,
    candidate_count: int = 0,    # NEW — total candidates before reranking
) -> NotFoundDecision:

    chunks = evidence.evidence

    # Empty-evidence guard — unchanged from current code
    if not chunks:
        return NotFoundDecision(
            is_not_found=True,
            fired_signals=["empty_evidence"],
            signal_values={},
            partial_answer_possible=False,
        )

    signal_defs = config["not_found_policy"]["signal_definitions"]
    n = len(chunks)

    fired_signals: List[str] = []
    signal_values: Dict[str, float] = {}
    applicable_count = 0

    # --- Signal 1: thin_retrieval ---
    threshold_thin = signal_defs["thin_retrieval"]["threshold"]
    applicable_count += 1
    signal_values["thin_retrieval"] = float(candidate_count)
    if candidate_count < threshold_thin:
        fired_signals.append("thin_retrieval")

    # --- Signal 2: low_lexical_coverage ---
    threshold_lex = signal_defs["low_lexical_coverage"]["threshold"]
    bm25_terms = _extract_bm25_terms(qur.standalone_query)
    applicable_count += 1   # always applicable — no skip branch
    if not bm25_terms:
        value_lex = 1.0     # degenerate: pure stop-word query — conservative, do not fire
    else:
        resolved = chunk_texts or {}
        all_text = " ".join(resolved.values()).lower()
        matched = sum(1 for t in bm25_terms if t in all_text)
        value_lex = matched / len(bm25_terms)
    signal_values["low_lexical_coverage"] = value_lex
    if value_lex < threshold_lex:
        fired_signals.append("low_lexical_coverage")

    # --- Signal 3: weak_bm25_anchoring ---
    threshold_3 = signal_defs["weak_bm25_anchoring"]["threshold"]
    bm25_sourced = sum(1 for c in chunks if "bm25" in c.source_retrievers)
    value_3 = bm25_sourced / n
    signal_values["weak_bm25_anchoring"] = value_3
    applicable_count += 1
    if value_3 < threshold_3:
        fired_signals.append("weak_bm25_anchoring")

    # --- Signal 4: flat_rerank_confidence ---
    threshold_4 = signal_defs["flat_rerank_confidence"]["threshold"]
    logit_floor  = signal_defs["flat_rerank_confidence"].get("logit_floor", -1.0)
    applicable_count += 1
    score_rank1 = chunks[0].rerank_score
    score_rank_k = chunks[-1].rerank_score
    if score_rank1 < logit_floor:
        value_4 = 0.0
        fired_signals.append("flat_rerank_confidence")
    elif abs(score_rank1) < 1e-9:
        value_4 = 0.0
        fired_signals.append("flat_rerank_confidence")
    else:
        value_4 = (score_rank1 - score_rank_k) / abs(score_rank1)
        if value_4 < threshold_4:
            fired_signals.append("flat_rerank_confidence")
    signal_values["flat_rerank_confidence"] = value_4

    # Zero-applicable-signals guard — unchanged from current code (defensive)
    if applicable_count == 0:
        return NotFoundDecision(
            is_not_found=False,
            fired_signals=[],
            signal_values={},
            partial_answer_possible=False,
        )

    fired_count = len(fired_signals)
    is_not_found = fired_count == applicable_count
    partial_answer_possible = 0 < fired_count < applicable_count

    return NotFoundDecision(
        is_not_found=is_not_found,
        fired_signals=fired_signals,
        signal_values=signal_values,
        partial_answer_possible=partial_answer_possible,
    )
```

This skeleton supersedes the four isolated signal blocks shown above — implementors should use this complete version directly. `_STOPWORDS` and `_extract_bm25_terms` are module-level; `import re` goes at the top of `not_found.py` alongside the existing imports. Remove `_SIGNAL_YAML_KEYS` entirely.

#### Note on `qur.bm25_query`

`QueryUnderstandingResult` may not currently expose the BM25 form of the query separately from `standalone_query`. The `evaluate_not_found()` function uses `qur.standalone_query` as the source for term extraction and applies its own stop-word removal inline. This is acceptable because `standalone_query` is the cleaned version of the user query, and the inline stop-word list in `_extract_bm25_terms` is sufficient for term extraction. No schema change to `QueryUnderstandingResult` is required.

### Acceptance criteria (CP-GATE-3)

1. **Signal 1 (thin_retrieval)** fires when `candidate_count < 4`; does not fire when `candidate_count ≥ 4`.
2. **Signal 2 (low_lexical_coverage)** is always applicable (never skipped). For a query containing "CCNN convolutional layers", if the evidence chunks contain those terms, `value_lex ≥ 0.20` and signal does not fire. For a query with no matching terms in evidence, `value_lex < 0.20` and signal fires.
3. **Signal 3 (weak_bm25_anchoring)** behavior unchanged from existing tests.
4. **Signal 4 (flat_rerank_confidence)** fires when `score_rank1 < -1.0` regardless of ratio. Does not fire spuriously when `score_rank1 = -0.001` (slightly below neutral). Ratio check `(score_rank1 - score_rank_k) / abs(score_rank1)` is stable for both positive and negative `score_rank1`.
5. **AND gate fires correctly**: with 4 applicable signals and all 4 firing, `is_not_found = True`. With 3/4 firing, `is_not_found = False` and `partial_answer_possible = True`.
6. **Golden eval regression**: after CP-GATE-1 (index sync) and CP-GATE-2 (intent cap), and with CP-GATE-3 gate logic, golden eval Q9–Q19 should return `not_found = False` for questions where the relevant chunks ARE in the evidence.
7. Existing CP-21 E2E test `test_b` (`not_found_decision.is_not_found is False`) continues to pass.

### Files touched

- `config/rag_config.yaml` — replace `signal_definitions` block under `not_found_policy`
- `src/rag/query/not_found.py` — rewrite `evaluate_not_found()`, add `_extract_bm25_terms()`, add `candidate_count` parameter
- `src/rag/query/pipeline.py` — pass `candidate_count=len(candidates.candidates)` to `evaluate_not_found()`

---

## Implementation order

```
CP-GATE-1  →  verify golden eval Q9 now returns not_found=False
                 │
                 ├─ if still not_found=False: CP-GATE-2 then CP-GATE-3
                 └─ if now answered correctly: CP-GATE-2 then CP-GATE-3 anyway
                    (CP-GATE-2 and CP-GATE-3 fix correctness for all future queries,
                     not just the eval failures)
```

CP-GATE-2 and CP-GATE-3 are independent of each other and can be implemented in either order after CP-GATE-1.

---

## Summary of config changes (all in `config/rag_config.yaml`)

| Key | Before | After |
|-----|--------|-------|
| `dedup_and_diversity.max_per_doc_post_rerank` | `2` (sole key) | `2` (default fallback) + new `max_per_doc_post_rerank_by_intent` map |
| `not_found_policy.signal_definitions.low_doc_diversity_in_top_evidence` | exists | **removed** |
| `not_found_policy.signal_definitions.low_entity_overlap_query_vs_evidence` | exists | **removed** |
| `not_found_policy.signal_definitions.thin_retrieval` | missing | **added** (threshold: 4) |
| `not_found_policy.signal_definitions.low_lexical_coverage` | missing | **added** (threshold: 0.20) |
| `not_found_policy.signal_definitions.weak_lexical_anchoring_bm25_low_contribution` | exists | **renamed** to `weak_bm25_anchoring`, threshold unchanged |
| `not_found_policy.signal_definitions.flat_rerank_confidence_top_not_separable` | exists | **renamed** to `flat_rerank_confidence`, + new `logit_floor: -1.0` key |
| `not_found_policy.signals_required` | exists (list of 4 YAML signal keys) | **removed** (no code reads this key; signal set is determined by `signal_definitions` keys) |

---

Approve?
