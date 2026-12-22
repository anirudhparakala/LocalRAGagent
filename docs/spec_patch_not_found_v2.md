# Spec Patch — Not-Found Gate: Catching "Right CKB, Missing Fact"

**Status**: Approved  
**Date**: 2026-05-20  
**Context**: Golden-QA eval (eval_20260519_214130) — 6 questions marked `type: not-found` all
returned `not_found=False`. The existing 4-signal AND gate was designed for a different failure
mode and cannot catch these cases.

---

## Root Cause

### The two distinct not-found failure modes

| Mode | Example | What happens in retrieval |
|------|---------|--------------------------|
| **Off-topic** | Ask about cooking in a legal CKB | Retrieval finds nothing: thin candidates, 0% lexical coverage, no BM25 anchoring |
| **In-topic, fact missing** | Ask about cryptocurrency impairment in IAS 36 | Retrieval finds topically related content (general impairment rules) with good lexical coverage and strong BM25 anchoring — the specific fact just doesn't exist |

The current gate was designed and tuned for Mode 1. It cannot catch Mode 2 because all four signals measure "did retrieval find anything related?" — and for in-topic queries the answer is always yes.

### Measured signal values for all 6 failing questions

```
Q34  (sunshine law — online meetings)
  thin_retrieval:         ~30 candidates → NO fire  (needs < 4)
  low_lexical_coverage:   25% matched   → NO fire  (needs < 20%)
  weak_bm25_anchoring:    BM25 finds FL sunshine law chunks → NO fire
  flat_rerank_confidence: top chunk is about FL open meetings, scores modestly above others → NO fire
  Result: 0/4 → not_found = False

Q48  (AI Now 2018 — GPT-2, predates report)
  thin_retrieval:         many candidates → NO fire
  low_lexical_coverage:   9% matched   → FIRES  (needs < 20%)
  weak_bm25_anchoring:    BM25 finds "report" and "accountability" → NO fire
  flat_rerank_confidence: some spread between chunks → NO fire
  Result: 1/4 → not_found = False  (needs all 4)

Q67  (GDPR — specific DPO fine) [REMOVED FROM NOT-FOUND GATE TEST SET]
  thin_retrieval:         ~50 candidates → NO fire
  low_lexical_coverage:   58% matched   → NO fire
  weak_bm25_anchoring:    BM25 finds fine/DPO/Article 83 chunks → NO fire
  flat_rerank_confidence: GDPR Article 83 chunk scores clearly above others → NO fire
  Result: 0/4 → not_found = False
  NOTE: Q67 has been re-typed as `factual` in spec_eval_expansion.md. GDPR Article 83(4)
  explicitly covers DPO designation failures; the system returning a correct factual answer
  is correct behaviour, not a gate failure. Q67 is no longer in the not-found test set.

Q68  (GDPR — LLM training)
  thin_retrieval:         ~50 candidates → NO fire
  low_lexical_coverage:   30% matched   → NO fire
  weak_bm25_anchoring:    BM25 finds "personal data" chunks → NO fire
  flat_rerank_confidence: some spread → NO fire
  Result: 0/4 → not_found = False

Q88  (IAS 36 — cryptocurrency)
  thin_retrieval:         ~30 candidates → NO fire
  low_lexical_coverage:   44% matched   → NO fire
  weak_bm25_anchoring:    BM25 finds impairment/assets chunks → NO fire
  flat_rerank_confidence: IAS 36 impairment chunk scores above others → NO fire
  Result: 0/4 → not_found = False

Q96  (federal report — state budget deficits)
  thin_retrieval:         ~200 candidates → NO fire
  low_lexical_coverage:   46% matched   → NO fire
  weak_bm25_anchoring:    BM25 finds "government", "budget", "fiscal" chunks → NO fire
  flat_rerank_confidence: federal finance chunk scores modestly above others → NO fire
  Result: 0/4 → not_found = False
```

### Why `flat_rerank_confidence` doesn't catch it

`flat_rerank_confidence` fires on two conditions:
1. **Spread ratio**: `(rank1_score - rankN_score) / |rank1_score| < 0.05` — fails because even a
   moderately relevant chunk scores measurably above the least relevant ones.
2. **Logit floor**: `rank1_score < -1.0` — fails because a topically-related chunk (e.g., IAS 36
   impairment rules when asked about cryptocurrency) typically scores between **-1.0 and +2.0**:
   below the "clearly answering" range but above the -1.0 floor.

The gap is in that **-1.0 to +2.0** zone. A top chunk in this range is "sort of related" — the
cross-encoder recognises the topic but the specific fact is absent. The current floor of -1.0 lets
these through. No other signal compensates.

### The signal that is missing

The cross-encoder (ms-marco-MiniLM-L-6-v2) was trained on MS MARCO passage relevance:
- **Clearly answering** chunk: score typically **+2 to +8**
- **In-topic but not answering**: score typically **-1 to +2**
- **Off-topic**: score typically **< -1**

There is no signal that checks: "is the absolute score of the best chunk high enough to constitute
an actual answer?" The existing `logit_floor: -1.0` sets the bar far too low for this purpose.

---

## Proposed Fix: One New Signal + Compound Gate

### What changes

Add a 5th signal: **`low_top_chunk_relevance`**.  
Change the gate decision rule from `all-4-must-fire (AND)` to `all-4-fire OR new-5th-fires`.

The new signal fires when the **absolute rerank score of the top-1 evidence chunk** is below a
configurable threshold. This directly measures "does the best retrieved chunk actually answer the
question?" — the missing check.

The gate becomes a **compound OR**:
```
is_not_found = (all 4 existing signals fire) OR (low_top_chunk_relevance fires)
```

This preserves all existing "off-topic" detection behavior. The new signal adds an independent exit
for "in-topic but fact missing."

---

## Checkpoint: CP-NFv2 — In-Topic Not-Found Detection

### Config changes (`config/rag_config.yaml`)

Add the new signal to `not_found_policy.signal_definitions` and add a `gate_rule` key:

```yaml
early_exits_and_not_found_policy:
  early_exit_stage: "post_rerank"
  not_found_policy:
    decision_rule: "compound_or"          # CHANGED from "multi_signal_gate_all_true"
                                          # NOTE: this key is for documentation only.
                                          # It is NOT read at runtime. Reverting this key
                                          # alone does NOT restore AND-gate behaviour —
                                          # the code change in not_found.py must also be
                                          # reverted. Behaviour is driven by sufficient_alone.
    response_text: "Not found in selected sources"
    signal_definitions:

      # --- Existing 4 signals (unchanged) ---

      thin_retrieval:
        description: "Retrieval produced very few candidates — query likely off-topic for this CKB"
        metric: "total_candidate_count_before_rerank"
        threshold: 4

      low_lexical_coverage:
        description: "BM25 query terms are largely absent from top evidence text"
        metric: "bm25_terms_found_in_evidence / total_bm25_terms"
        threshold: 0.20

      weak_bm25_anchoring:
        description: "BM25 contributed very few candidates to final evidence pool"
        metric: "bm25_sourced_in_evidence / evidence_count"
        threshold: 0.10

      flat_rerank_confidence:
        description: "Top reranked chunk not meaningfully above rest, or all chunks score below neutral"
        metric: "(score_rank1 - score_rank_k) / |score_rank1|  AND  score_rank1 >= logit_floor"
        threshold: 0.05
        logit_floor: -1.0

      # --- New 5th signal ---

      low_top_chunk_relevance:
        description: >
          The top-1 reranked chunk scores below the relevance floor, meaning even the best
          retrieved content does not actually answer the query. Catches 'right CKB, missing fact'
          where the existing 4 signals all pass because topically-related content is retrieved.
        metric: "evidence[0].rerank_score"
        threshold: 2.0                    # PROVISIONAL STARTING POINT — must be validated
                                          # empirically per calibration procedure below.
                                          # Append "# validated YYYY-MM-DD" once confirmed.
        applies_to_model: "cross-encoder" # only applies when cross-encoder is in use, not heuristic fallback
        sufficient_alone: true            # fires alone → is_not_found = True (no AND with others)
```

**`decision_rule` key**: `decision_rule: "compound_or"` is stored in the config for documentation only. The implementation in `not_found.py` uses the `sufficient_alone` flag directly and does **not** branch on this config key at runtime. Reverting this key alone to `"multi_signal_gate_all_true"` in the YAML will **not** restore the old AND-gate behavior — the code change in `not_found.py` must also be reverted.

**Threshold rationale**: The ms-marco-MiniLM-L-6-v2 model outputs raw logits. A chunk that
genuinely answers the question typically scores > 2.0. A topically-related but non-answering chunk
scores < 2.0. This threshold must be validated empirically during testing (see Acceptance
Criteria) and adjusted if false positives appear on valid eval questions.

**`sufficient_alone: true`**: This flag drives the new compound OR rule in code. Signals with this
flag trigger `is_not_found = True` on their own, without requiring the other 4 to also fire. The
existing 4 signals remain as a group (all-4 AND block).

### Code changes (`src/rag/query/not_found.py`)

#### 0. Add logging import at module level

`not_found.py` currently has no logger. Add these two lines at the top of the file alongside the existing imports:

```python
import logging
logger = logging.getLogger(__name__)
```

This is required for the debug log line in step 3 below. Add to the "Files touched" list as a one-line change.

#### 1. Signal 5 evaluation block

Add after Signal 4, before the final gate calculation:

```python
# --- Signal 5: low_top_chunk_relevance ---
sig5_def = signal_defs.get("low_top_chunk_relevance")
sufficient_alone = False
if sig5_def is not None:
    model_used = evidence.trace.model_used  # "cross-encoder/ms-marco-MiniLM-L-6-v2" or "heuristic_fallback"
    applies_to = sig5_def.get("applies_to_model", "cross-encoder")
    is_cross_encoder = "cross-encoder" in model_used

    if applies_to == "cross-encoder" and is_cross_encoder:
        threshold_5 = sig5_def["threshold"]
        top_score = chunks[0].rerank_score
        signal_values["low_top_chunk_relevance"] = top_score
        if top_score < threshold_5:
            fired_signals.append("low_top_chunk_relevance")
            if sig5_def.get("sufficient_alone", False):
                sufficient_alone = True
    # If heuristic fallback is in use, skip this signal entirely (scores are not on
    # the same logit scale as the cross-encoder). When fallback is active,
    # "low_top_chunk_relevance" will be absent from both signal_values and from
    # the debug log output — this is expected behaviour, not a bug.
```

#### 2. Gate decision rule change

Replace the final gate calculation:

```python
# Before (strict AND):
# is_not_found = fired_count == applicable_count

# After (compound OR):
fired_count = len(fired_signals)
baseline_signals = {"thin_retrieval", "low_lexical_coverage", "weak_bm25_anchoring", "flat_rerank_confidence"}
baseline_fired = sum(1 for s in fired_signals if s in baseline_signals)
baseline_applicable = sum(1 for s in signal_defs if s in baseline_signals)

all_baseline_fire = (baseline_applicable > 0) and (baseline_fired == baseline_applicable)
is_not_found = all_baseline_fire or sufficient_alone

partial_answer_possible = (not is_not_found) and (fired_count > 0)

# Note: applicable_count (incremented to 4 in the signal blocks above) is no longer
# used in the gate decision after this patch. It is retained to avoid scope creep;
# removing it is out of scope for CP-NFv2.
```

> **`partial_answer_possible` semantics change**: The old formula was
> `0 < fired_count < applicable_count`. The new formula is `(not is_not_found) and (fired_count > 0)`.
> The difference matters when Signal 5 fires alone: under the old formula,
> `fired_count=1, applicable_count=5` → `partial=True` (wrong — the answer IS not_found).
> Under the new formula, `is_not_found=True` → `partial=False` (correct). Behaviour is
> identical for the existing 4-signal paths.

#### 3. Log signal values for calibration

Add a log line after the gate decision so we can calibrate the threshold:

```python
logger.debug(
    "not_found gate: is_not_found=%s fired=%s values=%s",
    is_not_found, fired_signals, signal_values,
)
```

#### Full function signature (unchanged)

```python
def evaluate_not_found(
    evidence: RerankedEvidenceList,
    qur: QueryUnderstandingResult,
    config: dict,
    chunk_texts: Optional[Dict[str, str]] = None,
    candidate_count: int = 0,
) -> NotFoundDecision:
```

No signature change. `evidence.trace.model_used` gives the model name; no new parameters needed.

### Schema changes (`src/rag/models/schemas.py`)

None. `NotFoundDecision` already holds `fired_signals` and `signal_values` as generic
string-keyed fields. The new signal name `"low_top_chunk_relevance"` slots in without schema
changes.

---

## Acceptance Criteria

### Functional

1. **Compound gate** — when `low_top_chunk_relevance` fires alone (top score below threshold) and
   the other 4 signals do NOT all fire, `is_not_found = True` and `fired_signals` contains
   `"low_top_chunk_relevance"`.

2. **AND block preserved** — when all 4 existing signals fire but `low_top_chunk_relevance` does
   NOT fire, `is_not_found = True`. Existing off-topic behavior unchanged.

3. **No regression on valid questions** — re-run the full 100-question eval. Questions Q1–Q33,
   Q35–Q47, Q49–Q67, Q69–Q87, Q89–Q95, Q97–Q100 must all return `not_found = False`.

   > **Q67 calibration note**: Q67 ("What does GDPR say about the maximum fine for a controller
   > who fails to appoint a DPO when one is required?") is typed `factual` — the answer IS in
   > GDPR Article 83(4). During the calibration run, explicitly confirm Q67 returns
   > `not_found = False` (see calibration procedure below). If Signal 5 fires on Q67, the
   > threshold is too high — lower it (try 1.5, then 1.0, then 0.5) until Q67 passes. Only
   > then recheck the 5 not-found questions at the lower threshold.

4. **Not-found questions** — all 5 not-found questions (Q34, Q48, Q68, Q88, Q96) must return
   `not_found = True` after the change. (Q67 has been re-typed as `factual` in
   spec_eval_expansion.md and is no longer in this test set.)

5. **Heuristic fallback safety** — when the cross-encoder is not loaded and heuristic reranker
   is used, `low_top_chunk_relevance` signal is skipped entirely. Gate falls back to all-4 AND
   behavior. Verified by checking `evidence.trace.model_used` in the signal block.

### Threshold calibration procedure

Before accepting the threshold of `2.0`, run the eval and check `signal_values` for Signal 5:

**Windows (PowerShell) — Terminal 1** (start backend, run from repo root):
```powershell
uvicorn src.rag.main:app --log-level debug *>&1 | Tee-Object -FilePath debug_nf.log
```

**Terminal 2** (while backend is running):
```powershell
python scripts/run_golden_eval.py --questions Q34 Q48 Q68 Q88 Q96
```

**Also run Q67 to confirm no false positive (Q67 is a factual question — answer exists in GDPR):**
```powershell
python scripts/run_golden_eval.py --questions Q67
```
Q67 must return `NOT_FOUND: False`. If it returns `NOT_FOUND: True`, Signal 5 is firing as a
false positive on a factual question — lower the threshold (try 1.5, then 1.0, then 0.5) until
Q67 passes, then recheck Q34, Q48, Q68, Q88, Q96 at the lower threshold.

**Inspect Signal 5 values — PowerShell:**
```powershell
Select-String -Path debug_nf.log -Pattern "not_found gate" | Select-String "low_top_chunk_relevance"
```

**Linux/Mac equivalent:**
```bash
uvicorn src.rag.main:app --log-level debug 2>&1 | tee debug_nf.log
python scripts/run_golden_eval.py --questions Q34 Q48 Q68 Q88 Q96
grep "not_found gate" debug_nf.log | grep "low_top_chunk_relevance"
```

> **Note**: `debug_nf.log` is created in the repo root (wherever uvicorn is started from). Debug lines are only emitted when `logger.debug(...)` is active, which requires the `import logging` addition from step 0.

For each not-found question, the `low_top_chunk_relevance` value (= top chunk score) should be
**below 2.0**. For valid questions (Q1–Q33 etc.), it should be **above 2.0**. If valid questions
cluster below 2.0, lower the threshold. If not-found questions cluster above 2.0, raise it.

**Adjustment guide**:
- If false positives appear (valid questions now not_found): lower threshold (try 1.0, then 0.5)
- If not-found questions still slip through: raise threshold (try 3.0, then 4.0)
- The threshold is CKB-agnostic because ms-marco scores are on a fixed scale

**Calibration gate — must pass before accepting this checkpoint:**
1. All 5 not-found questions (Q34, Q48, Q68, Q88, Q96) return `not_found=True`.
2. Q67 (factual) returns `not_found=False` — Signal 5 must NOT fire on a valid question whose answer exists in the document.
3. Signal 5 does NOT fire on at least 10 sampled valid questions — run Q1–Q10 and confirm each returns `not_found=False`.
4. If condition 1 fails: raise threshold (try 3.0, then 4.0) and re-test.
5. If condition 2 or 3 fails: lower threshold (try 1.5, then 1.0, then 0.5) and re-test.
6. Once all three conditions pass: update the `threshold: 2.0` line in the config to the confirmed value and replace `# PROVISIONAL STARTING POINT` with `# validated YYYY-MM-DD` before closing this checkpoint.

---

## What this does NOT fix

- **Q67 (GDPR — DPO fine)**: RESOLVED in spec_eval_expansion.md — Q67 has been re-typed from
  `not-found` to `factual`. The system returning a correct Article 83(4) answer is correct
  behaviour. Q67 is no longer in the not-found gate test set and is not a target for this patch.

- **`low_lexical_coverage` threshold (20%)**: Still only catches completely off-topic queries.
  This is fine — Signal 5 now handles the in-topic case. The 20% threshold for Signal 2 stays.

- **Q91**: Returns "Not found in selected sources" in answer text but `not_found = False`. This is
  a different bug — the LLM is generating a not-found phrase but the gate didn't fire. With this
  fix, if Signal 5 fires for Q91, it will correctly set `not_found = True`. Otherwise it remains
  a separate issue (LLM phrasing vs. gate signal mismatch).

---

## Files touched

| File | Change |
|------|--------|
| `config/rag_config.yaml` | Add `low_top_chunk_relevance` signal; change `decision_rule` to `compound_or` |
| `src/rag/query/not_found.py` | Add `import logging` + logger; add Signal 5 evaluation; change gate from strict AND to compound OR; add debug log line |
| `src/rag/models/schemas.py` | Update `NotFoundDecision.is_not_found` docstring (one-line comment change — see below) |

No pipeline.py changes. No other files.

### schemas.py — docstring fix (Patch A)

`NotFoundDecision.is_not_found` comment is stale after the compound-OR change. Update the inline comment so the schema stays self-consistent:

```python
# BEFORE (line in NotFoundDecision dataclass):
is_not_found: bool  # True only when ALL applicable signals fire

# AFTER:
is_not_found: bool  # True when all 4 baseline signals fire, OR Signal 5 (low_top_chunk_relevance) fires alone
```

---

## Implementation order

Single checkpoint. All three file changes (config + not_found.py + schemas.py) are made together, then the full 100-question eval is re-run to validate threshold and check for regressions.
