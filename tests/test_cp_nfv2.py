"""Tests for CP-NFv2: compound OR not-found gate with Signal 5 (low_top_chunk_relevance).

Per spec: docs/spec_patch_not_found_v2.md

What changed in the code (all tested here):
  1. New Signal 5 (low_top_chunk_relevance) evaluates evidence[0].rerank_score vs threshold
  2. Signal 5 only runs when applies_to_model="cross-encoder" AND model_used contains "cross-encoder"
  3. Gate changed from strict AND to compound OR:
       is_not_found = all_baseline_fire OR sufficient_alone
  4. partial_answer_possible = (not is_not_found) AND (fired_count > 0)
  5. signal_values completeness: Signal 5 key appears iff CE model + applies_to matches

Failure modes this suite guards against:
  - Signal 5 accidentally firing on heuristic fallback scores (different scale)
  - Signal 5 firing when top score exactly == threshold (boundary off-by-one)
  - Signal 5 mis-categorised as a baseline signal → baseline_applicable wrong
  - partial_answer_possible=True when Signal 5 fires alone (old formula bug)
  - sufficient_alone=False causing unexpected not_found=True
  - applies_to_model mismatch bypassing Signal 5 silently
  - AND block breaking when Signal 5 is absent from config
  - Signal 5 recording wrong score value in signal_values
  - near-zero top score edge case (Signal 4 special branch + Signal 5 interaction)
  - candidate_count at exact threshold boundary (< vs <=)
  - baseline_applicable counting Signal 5 in AND block (must not count it)
  - Q67-class false positive: valid question whose answer is in document not flagged not_found

Coverage:
  (1)  Signal 5 fires alone → is_not_found=True, partial=False
  (2)  Signal 5 silent (score ≥ threshold) → is_not_found=False
  (3)  Heuristic fallback → Signal 5 skipped; absent from signal_values
  (4)  All 4 baseline fire, Signal 5 silent → is_not_found=True (AND block preserved)
  (5)  sufficient_alone=False → Signal 5 fires but does not decide alone → partial=True
  (6)  Signal 5 + all 4 baseline fire → is_not_found=True (compound OR, both active)
  (7)  partial=False when Signal 5 fires alone (semantics fix for old formula)
  (8)  partial=True when only some baseline fire, Signal 5 silent
  (9)  Score exactly at threshold boundary → does NOT fire (< not <=)
  (10) candidate_count at threshold boundary → Signal 1 does NOT fire (< not <=)
  (11) Signal 5 absent from config → pure 4-signal AND gate, no key in signal_values
  (12) applies_to_model mismatch → Signal 5 skipped even with CE model
  (13) signal_values completeness: all 5 keys present when CE model + config has Signal 5
  (14) signal_values completeness: only 4 keys when heuristic fallback
  (15) baseline_applicable excludes Signal 5 from AND count (always 4)
  (16) Near-zero top score: Signal 4 zero-score branch fires; Signal 5 also fires → not_found
  (17) Signal 5 score value recorded correctly (not just bool but actual float)
  (18) Valid question class (Q67-style): top score well above threshold → not_found=False
"""

import pytest

from rag.models.schemas import (
    EvidenceChunk,
    NotFoundDecision,
    QueryUnderstandingResult,
    RerankTrace,
    RerankedEvidenceList,
    TimeHints,
)
from rag.query.not_found import evaluate_not_found


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
HEURISTIC_MODEL = "heuristic_fallback"
SIGNAL5_THRESHOLD = 2.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _qur(standalone_query="the"):
    """QueryUnderstandingResult.

    'the' is a stopword → _extract_bm25_terms returns [] → Signal 2 value=1.0 → does NOT fire.
    Pass a content-bearing query to make Signal 2 fire (terms absent from chunk_texts).
    """
    return QueryUnderstandingResult(
        standalone_query=standalone_query,
        intent_label="lookup",
        entities=[],
        time_hints=TimeHints(before=None, after=None, around=None, explicit_dates=[]),
        grounding_mode="normal",
        resolution_method="direct",
        needs_resolution=False,
        needs_decomposition=False,
        subquestion_estimate=0,
        expanded_terms=[],
        boost_doc_ids=[],
        ambiguity_candidates=None,
    )


def _evidence(rerank_scores, model_used=CE_MODEL, include_bm25_chunk=True):
    """RerankedEvidenceList.

    include_bm25_chunk=True: chunk 0 gets source_retrievers=["bm25","dense"] so
    bm25_sourced/n >= 1/n > 0.10 when n <= 10 → Signal 3 does NOT fire.
    include_bm25_chunk=False: all chunks dense-only → Signal 3 fires when threshold=0.10.
    """
    n = len(rerank_scores)
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_doc{i}_0000",
            doc_id=f"doc_{i}",
            ckb_id="ckb_test",
            rerank_score=rerank_scores[i],
            rerank_rank=i + 1,
            provenance="retrieval",
            rrf_score=0.5,
            source_retrievers=["bm25", "dense"] if (include_bm25_chunk and i == 0) else ["dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(n)
    ]
    return RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used=model_used,
            batch_size=32 if "cross-encoder" in model_used else 0,
            rerank_time_ms=0,
            cache_hits=0,
            input_count=n,
            output_count=n,
            graph_expansions_added=0,
            graph_expansion_time_ms=0,
        ),
    )


def _cfg(threshold=SIGNAL5_THRESHOLD, sufficient_alone=True,
         include_signal5=True, applies_to_model="cross-encoder"):
    """Config dict matching production rag_config.yaml signal_definitions structure."""
    signal_defs = {
        "thin_retrieval":         {"threshold": 4},
        "low_lexical_coverage":   {"threshold": 0.20},
        "weak_bm25_anchoring":    {"threshold": 0.10},
        "flat_rerank_confidence": {"threshold": 0.05, "logit_floor": -1.0},
    }
    if include_signal5:
        signal_defs["low_top_chunk_relevance"] = {
            "threshold": threshold,
            "applies_to_model": applies_to_model,
            "sufficient_alone": sufficient_alone,
        }
    return {"not_found_policy": {"signal_definitions": signal_defs}}


# Score sets that control which signals fire:
#   BELOW_THRESHOLD: top=1.5, good spread → Signal 4 silent, Signal 5 fires (1.5 < 2.0)
#   ABOVE_THRESHOLD: top=3.5, good spread → Signal 4 silent, Signal 5 silent (3.5 >= 2.0)
#   FLAT:            top=3.0, no spread  → Signal 4 fires,  Signal 5 silent (3.0 >= 2.0)
#   BELOW_FLOOR:     top=-2.0            → Signal 4 fires (floor),  Signal 5 fires (-2.0 < 2.0)
#   NEAR_ZERO:       top≈0.0             → Signal 4 fires (zero case), Signal 5 fires (0 < 2.0)
SCORES_BELOW_THRESHOLD = [1.5, 1.0, 0.5, 0.0, -0.5]   # top=1.5, spread=1.33 > 0.05
SCORES_ABOVE_THRESHOLD = [3.5, 2.5, 1.5, 0.5, 0.1]    # top=3.5, spread=0.97 > 0.05
SCORES_FLAT_HIGH       = [3.0, 3.0, 3.0, 3.0, 3.0]    # top=3.0, spread=0.0 < 0.05 → S4 fires
SCORES_BELOW_FLOOR     = [-2.0, -2.0, -2.0, -2.0, -2.0]  # below logit_floor → S4 fires
SCORES_NEAR_ZERO       = [1e-10, 0.0, 0.0, 0.0, 0.0]  # top ≈ 0 → S4 zero-branch fires
SCORES_AT_BOUNDARY     = [2.0, 1.5, 1.0, 0.5, 0.0]    # top exactly == threshold
SCORES_HIGH_VALID      = [5.5, 4.0, 3.5, 3.0, 2.5]    # valid Q67-style: top >> threshold


# ---------------------------------------------------------------------------
# (1) Signal 5 fires alone → is_not_found=True, partial=False
# ---------------------------------------------------------------------------

def test_1_signal5_fires_alone_is_not_found_true():
    """CE model, top score < threshold, all 4 baseline silent → Signal 5 fires alone.

    is_not_found=True. partial_answer_possible=False.
    Only 'low_top_chunk_relevance' is in fired_signals.
    """
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")  # Signal 2 silent
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert d.is_not_found is True
    assert d.partial_answer_possible is False
    assert d.fired_signals == ["low_top_chunk_relevance"]
    assert "low_top_chunk_relevance" in d.signal_values
    assert abs(d.signal_values["low_top_chunk_relevance"] - 1.5) < 1e-9


# ---------------------------------------------------------------------------
# (2) Signal 5 silent when score ≥ threshold → is_not_found=False
# ---------------------------------------------------------------------------

def test_2_signal5_silent_score_above_threshold():
    """CE model, top score ≥ threshold → Signal 5 does not fire.

    All baseline also silent → is_not_found=False, partial=False, fired=[].
    """
    ev  = _evidence(SCORES_ABOVE_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert d.is_not_found is False
    assert d.partial_answer_possible is False
    assert d.fired_signals == []
    # Signal 5 value IS recorded (it ran, just didn't fire)
    assert "low_top_chunk_relevance" in d.signal_values
    assert abs(d.signal_values["low_top_chunk_relevance"] - 3.5) < 1e-9


# ---------------------------------------------------------------------------
# (3) Heuristic fallback → Signal 5 skipped entirely
# ---------------------------------------------------------------------------

def test_3_heuristic_fallback_signal5_completely_absent():
    """Heuristic fallback model: Signal 5 must NOT run even if top score < threshold.

    'low_top_chunk_relevance' must be absent from both signal_values and fired_signals.
    """
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=HEURISTIC_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert "low_top_chunk_relevance" not in d.signal_values
    assert "low_top_chunk_relevance" not in d.fired_signals
    # With all baseline silent, gate is False
    assert d.is_not_found is False


# ---------------------------------------------------------------------------
# (4) All 4 baseline fire, Signal 5 silent → AND block preserved
# ---------------------------------------------------------------------------

def test_4_all_baseline_fire_signal5_silent_and_block_preserved():
    """All 4 baseline signals fire; Signal 5 score above threshold → not_found via AND block.

    This validates the original off-topic detection is NOT broken by the compound-OR change.
    Signal 5 must NOT appear in fired_signals but is_not_found must still be True.
    """
    # SCORES_FLAT_HIGH: top=3.0 ≥ 2.0 → Signal 5 silent; spread=0.0 → Signal 4 fires
    ev  = _evidence(SCORES_FLAT_HIGH, model_used=CE_MODEL, include_bm25_chunk=False)
    # "cryptocurrency impairment" → BM25 terms not found in empty chunk_texts → Signal 2 fires
    qur = _qur("cryptocurrency impairment")
    cfg = _cfg()
    # candidate_count=0 → Signal 1 fires; include_bm25_chunk=False → Signal 3 fires

    d = evaluate_not_found(ev, qur, cfg, candidate_count=0, chunk_texts={})

    assert d.is_not_found is True
    assert d.partial_answer_possible is False
    assert "thin_retrieval"       in d.fired_signals
    assert "low_lexical_coverage" in d.fired_signals
    assert "weak_bm25_anchoring"  in d.fired_signals
    assert "flat_rerank_confidence" in d.fired_signals
    assert "low_top_chunk_relevance" not in d.fired_signals
    # Signal 5 still ran and recorded its value (score above threshold, just didn't fire)
    assert "low_top_chunk_relevance" in d.signal_values
    assert abs(d.signal_values["low_top_chunk_relevance"] - 3.0) < 1e-9


# ---------------------------------------------------------------------------
# (5) sufficient_alone=False → Signal 5 fires but cannot decide alone
# ---------------------------------------------------------------------------

def test_5_sufficient_alone_false_signal5_advisory_only():
    """When sufficient_alone=False, Signal 5 fires but is_not_found stays False.

    partial_answer_possible=True because a signal fired but not_found is not triggered.
    """
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg(sufficient_alone=False)  # advisory mode

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert d.is_not_found is False
    assert "low_top_chunk_relevance" in d.fired_signals
    assert d.partial_answer_possible is True


# ---------------------------------------------------------------------------
# (6) Signal 5 + all 4 baseline fire → is_not_found=True via both compound paths
# ---------------------------------------------------------------------------

def test_6_signal5_and_all_baseline_fire_compound_both_paths():
    """Both Signal 5 and all 4 baseline signals fire simultaneously.

    Verifies compound OR: both all_baseline_fire=True AND sufficient_alone=True.
    is_not_found=True, partial=False.
    """
    # SCORES_BELOW_FLOOR: top=-2.0 → Signal 4 fires (below floor); Signal 5 fires (-2.0 < 2.0)
    ev  = _evidence(SCORES_BELOW_FLOOR, model_used=CE_MODEL, include_bm25_chunk=False)
    qur = _qur("cryptocurrency impairment")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=0, chunk_texts={})

    assert d.is_not_found is True
    assert d.partial_answer_possible is False
    assert "low_top_chunk_relevance" in d.fired_signals
    assert "thin_retrieval"         in d.fired_signals
    assert "low_lexical_coverage"   in d.fired_signals
    assert "weak_bm25_anchoring"    in d.fired_signals
    assert "flat_rerank_confidence" in d.fired_signals
    assert len(d.fired_signals) == 5


# ---------------------------------------------------------------------------
# (7) partial=False when Signal 5 fires alone (critical semantics fix)
# ---------------------------------------------------------------------------

def test_7_partial_false_when_signal5_fires_alone():
    """Old formula: 0 < fired_count < applicable_count → partial=True even when not_found=True.

    New formula: partial = (not is_not_found) and (fired_count > 0).
    When Signal 5 fires alone: is_not_found=True → partial must be False.
    fired_signals must contain exactly one element: 'low_top_chunk_relevance'.
    """
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    # Exact: only Signal 5 fired, nothing else
    assert d.fired_signals == ["low_top_chunk_relevance"]
    assert d.is_not_found is True
    # THE KEY ASSERTION — old code would have returned True here
    assert d.partial_answer_possible is False


# ---------------------------------------------------------------------------
# (8) partial=True when some baseline fire and Signal 5 is silent
# ---------------------------------------------------------------------------

def test_8_partial_true_when_some_baseline_fire_signal5_silent():
    """Only Signal 4 fires (flat scores, top > threshold); Signal 5 silent.

    is_not_found=False, partial_answer_possible=True.
    This is the existing partial-answer path — must not be broken.
    """
    ev  = _evidence(SCORES_FLAT_HIGH, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()
    # candidate_count=10 → S1 silent; bm25 present → S3 silent; stopword query → S2 silent
    # SCORES_FLAT_HIGH spread=0.0 → S4 fires; top=3.0 >= 2.0 → S5 silent

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert d.is_not_found is False
    assert d.partial_answer_possible is True
    assert "flat_rerank_confidence"  in d.fired_signals
    assert "low_top_chunk_relevance" not in d.fired_signals
    # Only 1 baseline fired (S4), not all 4 → AND block False, S5 also False
    assert len(d.fired_signals) == 1


# ---------------------------------------------------------------------------
# (9) Score exactly at threshold → does NOT fire (strict < not <=)
# ---------------------------------------------------------------------------

def test_9_score_exactly_at_threshold_does_not_fire():
    """top_score == threshold → condition is `top_score < threshold` → False → no fire.

    Signal 5 must be in signal_values (it ran) but NOT in fired_signals.
    """
    ev  = _evidence(SCORES_AT_BOUNDARY, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg(threshold=SIGNAL5_THRESHOLD)

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert "low_top_chunk_relevance" not in d.fired_signals
    assert "low_top_chunk_relevance" in d.signal_values
    # Value must be exactly 2.0, not some approximation
    assert abs(d.signal_values["low_top_chunk_relevance"] - 2.0) < 1e-9
    assert d.is_not_found is False


# ---------------------------------------------------------------------------
# (10) candidate_count at Signal 1 threshold boundary
# ---------------------------------------------------------------------------

def test_10_candidate_count_at_threshold_boundary_signal1_silent():
    """candidate_count == thin_retrieval threshold (4) → condition is `< 4` → does NOT fire.

    Signal 1 fires only at candidate_count=3, not at 4.
    Ensures no off-by-one in Signal 1 that would cause spurious not_found.
    """
    ev  = _evidence(SCORES_ABOVE_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d_at_boundary = evaluate_not_found(ev, qur, cfg, candidate_count=4)
    d_just_below  = evaluate_not_found(ev, qur, cfg, candidate_count=3)

    assert "thin_retrieval" not in d_at_boundary.fired_signals
    assert "thin_retrieval" in d_just_below.fired_signals
    assert d_at_boundary.signal_values["thin_retrieval"] == 4.0
    assert d_just_below.signal_values["thin_retrieval"]  == 3.0


# ---------------------------------------------------------------------------
# (11) Signal 5 absent from config → pure 4-signal AND gate
# ---------------------------------------------------------------------------

def test_11_signal5_absent_from_config_falls_back_to_and_gate():
    """When 'low_top_chunk_relevance' is not in signal_definitions, the gate is AND-only.

    All 4 baseline fire → is_not_found=True. Signal 5 key absent from signal_values.
    No KeyError, no AttributeError — the gate must degrade gracefully.
    """
    ev  = _evidence(SCORES_FLAT_HIGH, model_used=CE_MODEL, include_bm25_chunk=False)
    qur = _qur("cryptocurrency impairment")
    cfg = _cfg(include_signal5=False)

    d = evaluate_not_found(ev, qur, cfg, candidate_count=0, chunk_texts={})

    assert d.is_not_found is True
    assert "low_top_chunk_relevance" not in d.signal_values
    assert "low_top_chunk_relevance" not in d.fired_signals
    assert len(d.fired_signals) == 4
    assert set(d.fired_signals) == {
        "thin_retrieval", "low_lexical_coverage",
        "weak_bm25_anchoring", "flat_rerank_confidence",
    }


# ---------------------------------------------------------------------------
# (12) applies_to_model mismatch → Signal 5 skipped even with CE model
# ---------------------------------------------------------------------------

def test_12_applies_to_model_mismatch_signal5_skipped():
    """Config sets applies_to_model='some-other-model' while model_used is CE.

    The check is `applies_to == "cross-encoder"` (exact equality), not substring.
    Signal 5 must be completely skipped: absent from signal_values AND fired_signals.
    """
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg(applies_to_model="some-other-model")  # mismatch

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert "low_top_chunk_relevance" not in d.signal_values
    assert "low_top_chunk_relevance" not in d.fired_signals
    assert d.is_not_found is False  # baseline all silent too


# ---------------------------------------------------------------------------
# (13) signal_values completeness: all 5 keys present when CE model + Signal 5 in config
# ---------------------------------------------------------------------------

def test_13_signal_values_has_all_5_keys_with_ce_model():
    """When CE model and Signal 5 is in config, signal_values must contain all 5 keys.

    This matters for downstream logging, debugging, and calibration tooling.
    """
    ev  = _evidence(SCORES_ABOVE_THRESHOLD, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    expected_keys = {
        "thin_retrieval", "low_lexical_coverage",
        "weak_bm25_anchoring", "flat_rerank_confidence",
        "low_top_chunk_relevance",
    }
    assert set(d.signal_values.keys()) == expected_keys
    # All values must be floats
    for k, v in d.signal_values.items():
        assert isinstance(v, float), f"signal_values[{k!r}] is not a float: {type(v)}"


# ---------------------------------------------------------------------------
# (14) signal_values completeness: only 4 keys when heuristic fallback
# ---------------------------------------------------------------------------

def test_14_signal_values_has_only_4_keys_with_heuristic():
    """Heuristic fallback model: Signal 5 is skipped, so only 4 keys in signal_values."""
    ev  = _evidence(SCORES_BELOW_THRESHOLD, model_used=HEURISTIC_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    expected_keys = {
        "thin_retrieval", "low_lexical_coverage",
        "weak_bm25_anchoring", "flat_rerank_confidence",
    }
    assert set(d.signal_values.keys()) == expected_keys
    assert "low_top_chunk_relevance" not in d.signal_values


# ---------------------------------------------------------------------------
# (15) baseline_applicable excludes Signal 5 from the AND count
# ---------------------------------------------------------------------------

def test_15_baseline_applicable_excludes_signal5_from_and_count():
    """baseline_applicable must equal 4 regardless of whether Signal 5 is in config.

    If Signal 5 were counted as a baseline signal, baseline_applicable would be 5,
    making it impossible for the AND block to fire when Signal 5 doesn't fire —
    breaking all existing off-topic detection.
    Verified by confirming AND block fires with exactly 4 baseline signals.
    """
    # All 4 baseline fire, Signal 5 silent (score ≥ threshold)
    ev  = _evidence(SCORES_FLAT_HIGH, model_used=CE_MODEL, include_bm25_chunk=False)
    qur = _qur("cryptocurrency impairment")
    cfg = _cfg()  # Signal 5 IS in config but score=3.0 → doesn't fire

    d = evaluate_not_found(ev, qur, cfg, candidate_count=0, chunk_texts={})

    # AND block must fire with just 4 baseline signals
    assert d.is_not_found is True
    baseline_in_fired = [s for s in d.fired_signals if s != "low_top_chunk_relevance"]
    assert len(baseline_in_fired) == 4


# ---------------------------------------------------------------------------
# (16) Near-zero top score: Signal 4 zero-score branch + Signal 5 interaction
# ---------------------------------------------------------------------------

def test_16_near_zero_top_score_signal4_zero_branch_and_signal5():
    """top_score ≈ 0.0 triggers Signal 4's special `abs(score_rank1) < 1e-9` branch.

    Signal 4 fires (zero-score). Signal 5 also fires (0.0 < 2.0).
    Both must appear in fired_signals. With sufficient_alone=True, is_not_found=True.
    """
    ev  = _evidence(SCORES_NEAR_ZERO, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert "flat_rerank_confidence"  in d.fired_signals   # Signal 4 zero-score path
    assert "low_top_chunk_relevance" in d.fired_signals   # Signal 5
    assert d.is_not_found is True
    assert d.partial_answer_possible is False
    # Signal 4 value should be 0.0 (set explicitly in zero-score branch)
    assert d.signal_values["flat_rerank_confidence"] == 0.0
    # Signal 5 value should be the actual near-zero top score
    assert d.signal_values["low_top_chunk_relevance"] < 1e-6


# ---------------------------------------------------------------------------
# (17) Signal 5 score value recorded accurately (float precision)
# ---------------------------------------------------------------------------

def test_17_signal5_value_recorded_accurately():
    """signal_values['low_top_chunk_relevance'] must be exactly chunks[0].rerank_score.

    Not a bool, not rounded — the raw float from the evidence chunk.
    """
    exact_score = 1.234567890123456
    ev  = _evidence([exact_score, 0.5, 0.1], model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg(threshold=2.0)  # exact_score < 2.0 → fires

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert "low_top_chunk_relevance" in d.signal_values
    assert d.signal_values["low_top_chunk_relevance"] == exact_score  # exact float equality


# ---------------------------------------------------------------------------
# (18) Valid question class (Q67-style): high top score → is_not_found=False
# ---------------------------------------------------------------------------

def test_18_valid_question_high_top_score_not_flagged_not_found():
    """Regression: a question whose answer IS in the document must not be flagged not_found.

    Models this after Q67 (GDPR DPO fine): top CE score well above 2.0.
    Signal 5 must NOT fire. is_not_found must be False.
    All baseline signals also silent (good retrieval).

    This is the most critical production-correctness test: the gate must not
    suppress correct answers by mis-firing Signal 5.
    """
    # SCORES_HIGH_VALID: top=5.5, all above 2.0 → Signal 5 silent
    ev  = _evidence(SCORES_HIGH_VALID, model_used=CE_MODEL, include_bm25_chunk=True)
    qur = _qur("the")
    cfg = _cfg()

    d = evaluate_not_found(ev, qur, cfg, candidate_count=10)

    assert d.is_not_found is False
    assert d.partial_answer_possible is False
    assert "low_top_chunk_relevance" not in d.fired_signals
    # Signal 5 ran and value was recorded as 5.5 — well above threshold
    assert d.signal_values.get("low_top_chunk_relevance", 0.0) == 5.5
    assert d.fired_signals == []
