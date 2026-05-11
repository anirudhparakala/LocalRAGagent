"""CP-15 tests: Cross-encoder reranker + not-found policy.

Coverage matrix:
  CrossEncoderReranker:
    (a) Scores propagated and output ranked descending — field population verified
    (b) Load failure → heuristic fallback, transparent result
    (c) Already-loaded singleton — CrossEncoder.__init__ NOT called again
    (d) Already-failed singleton (_CE_MODEL=None) — no retry on subsequent calls
    (e) DB miss (some): input_count unaffected; output_count reduced to hits only
    (f) DB miss (all): empty evidence returned; model_used still CE model ID
    (g) Negative logit scores: float cast correct, sort order correct
    (h) Diversity cap (max_per_doc_post_rerank=1): excess same-doc chunks removed
    (i) k_rerank_in truncation: only top-k sent to model
    (j) k_evidence cap: output <= k_evidence independent of k_rerank_in

  HeuristicReranker:
    (k) Formula exact computation — single candidate, known inputs
    (l) Proximity bonus fires — adjacent chunk_index (diff=1) in same doc
    (m) Proximity bonus absent — same doc, chunk_index diff > 1
    (n) Quality score read from metadata_json when present
    (o) Diversity cap (max_per_doc_post_rerank=1) trims excess same-doc chunks
    (p) DB miss (some): input_count unaffected, only DB hits scored

  Shared invariants:
    (q) Empty CandidateSet: early return before any model instantiation
    (r) input_count = min(len(candidates), k_rerank_in) — not reduced by DB misses
    (s) EvidenceChunk fields: provenance, graph_seed_chunk_id, rrf_score, source_retrievers

  Not-found gate (evaluate_not_found):
    (A) All 3 applicable signals fire → is_not_found=True, partial=False
    (B) 2 of 3 applicable signals fire → is_not_found=False, partial=True
    (C) 1 of 3 applicable signals fires → is_not_found=False, partial=True
    (D) 0 signals fire → is_not_found=False, partial=False
    (E) Entity overlap signal fires when entities present but not matched
    (F) Entity overlap signal does NOT fire when entity text found in evidence
    (G) All 4 signals fire (entities present) → is_not_found=True, 4-signal AND gate
    (H) score_rank1 == 0.0 → flat_rerank_confidence treated as fired (div-by-zero guard)
    (I) score_rank1 < 0 → negative CE logit max triggers same guard
    (J) Metric exactly == threshold → does NOT fire (condition is strict <)
    (K) Single-chunk edge case — no division errors, correct signals
    (L) signal_values contains every applicable (non-skipped) signal
    (M) Entity overlap skipped (entities=[]) → excluded from signal_values
    (N) BM25 mixed sources — accurate bm25_sourced fraction
    (O) Empty evidence guard → is_not_found=True, "empty_evidence" signal

  Generator short-circuit:
    (P) is_not_found=True → exact not-found response, Ollama never called
    (Q) is_not_found=False → generator proceeds past short-circuit gate
    (R) not_found_decision=None → generator proceeds past short-circuit gate

Run: pytest tests/test_cp15.py -v
"""

import json
import sqlite3
from types import SimpleNamespace

import pytest

import rag.query.reranker as reranker_module
from rag.models.schemas import (
    AnswerOutlineMap,
    BundleTrace,
    Candidate,
    CandidateSet,
    ContextBundle,
    CoverageConfig,
    EntityMatch,
    EvidenceChunk,
    Exclusions,
    FusionConfig,
    GraphPolicyConfig,
    HardFilters,
    Budgets,
    LastTurnAnchors,
    NotFoundDecision,
    QueryForms,
    QueryUnderstandingResult,
    RerankConfig,
    RerankTrace,
    RerankedEvidenceList,
    RetrievalPlan,
    RetrievalTrace,
    SessionState,
    SoftBoosts,
    TimeHints,
)
from rag.query.not_found import evaluate_not_found
from rag.query.reranker import rerank, HeuristicReranker, CrossEncoderReranker


# ===========================================================================
# Shared helpers
# ===========================================================================

def _make_chunk_db(chunk_specs):
    """Create an in-memory SQLite DB with chunk table and insert rows.

    chunk_specs: list of dicts with keys:
        chunk_id, doc_id, ckb_id, chunk_index  (required)
        text_norm, active, metadata_json        (optional)
    """
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id         TEXT PRIMARY KEY,
            doc_id           TEXT NOT NULL,
            ckb_id           TEXT NOT NULL,
            chunk_index      INTEGER NOT NULL,
            text_norm        TEXT,
            text_norm_path   TEXT,
            text_raw         TEXT,
            text_raw_path    TEXT,
            active           INTEGER DEFAULT 1,
            metadata_json    TEXT,
            heading_path_json TEXT
        )
    """)
    for spec in chunk_specs:
        conn.execute(
            "INSERT INTO chunk "
            "(chunk_id, doc_id, ckb_id, chunk_index, text_norm, active, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                spec["chunk_id"],
                spec["doc_id"],
                spec["ckb_id"],
                spec["chunk_index"],
                spec.get("text_norm", f"text for {spec['chunk_id']}"),
                spec.get("active", 1),
                spec.get("metadata_json"),
            ),
        )
    conn.commit()
    return conn


def _make_plan(k_rerank_in=10, k_evidence=5, max_per_doc_post_rerank=5):
    return RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="test query",
            dense_query="test query",
            expanded_terms=[],
            must_have_terms=[],
        ),
        hard_filters=HardFilters(
            ckb_ids=[],
            doc_types=[],
            languages=[],
            time_range=None,
            quality_tiers=[],
        ),
        exclusions=Exclusions(
            exclude_boilerplate=True,
            exclude_duplicates=True,
            exclude_chunk_ids=[],
        ),
        soft_boosts=SoftBoosts(
            boost_doc_ids=[],
            boost_terms=[],
            recency_weight=0.0,
        ),
        budgets=Budgets(
            retrieval_time_ms=400,
            n_bm25=50,
            n_dense=80,
            n_warm=10,
            union_cap=200,
        ),
        fusion=FusionConfig(method="rrf", rrf_k=60),
        rerank=RerankConfig(
            enabled=True,
            k_rerank_in=k_rerank_in,
            k_evidence=k_evidence,
            max_per_doc_post_rerank=max_per_doc_post_rerank,
        ),
        coverage=CoverageConfig(min_doc_diversity=1, min_sources=1),
        graph_policy=GraphPolicyConfig(
            enabled=False,
            seed_k=6,
            depth_adjacent_parent=1,
            depth_explicit=1,
            per_seed_cap=2,
            expansion_cap_total=12,
        ),
        grounding_mode="normal",
        intent_label="lookup",
    )


def _make_candidates(n=5, same_doc=False, source_retrievers_override=None):
    """Make n candidates. same_doc=True collapses all to doc_0."""
    return [
        Candidate(
            chunk_id=f"chk_doc{0 if same_doc else i}_0{i:03d}",
            doc_id="doc_0" if same_doc else f"doc_{i}",
            ckb_id="ckb_test",
            rrf_score=float(n - i) / n,
            bm25_score=0.5,
            dense_score=0.5,
            source_retrievers=(
                source_retrievers_override
                if source_retrievers_override is not None
                else (["bm25", "dense"] if i % 2 == 0 else ["dense"])
            ),
            warm_start=False,
        )
        for i in range(n)
    ]


def _make_candidate_set(candidates):
    return CandidateSet(
        candidates=candidates,
        trace=RetrievalTrace(
            bm25_count=len(candidates),
            dense_count=len(candidates),
            warm_count=0,
            union_count_pre_cap=len(candidates),
            union_count_post_cap=len(candidates),
            fusion_method="rrf",
            time_ms=0,
        ),
    )


def _make_not_found_config():
    """Minimal not-found policy config matching rag_config.yaml structure."""
    return {
        "not_found_policy": {
            "signal_definitions": {
                "low_doc_diversity_in_top_evidence":           {"threshold": 0.15},
                "low_entity_overlap_query_vs_evidence":        {"threshold": 0.20},
                "weak_lexical_anchoring_bm25_low_contribution": {"threshold": 0.10},
                "flat_rerank_confidence_top_not_separable":    {"threshold": 0.05},
            }
        }
    }


def _make_qur(entities=None):
    return QueryUnderstandingResult(
        standalone_query="test query",
        intent_label="lookup",
        entities=entities or [],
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


def _make_evidence_list(n=8, same_doc=False, all_dense=True, rerank_scores=None):
    """Build a RerankedEvidenceList for not-found tests."""
    if rerank_scores is None:
        rerank_scores = [1.0] * n
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_doc{0 if same_doc else i}_0000",
            doc_id="doc_single" if same_doc else f"doc_{i}",
            ckb_id="ckb_test",
            rerank_score=rerank_scores[i],
            rerank_rank=i + 1,
            provenance="retrieval",
            rrf_score=0.5,
            source_retrievers=["dense"] if all_dense else (["bm25", "dense"] if i == 0 else ["dense"]),
            graph_seed_chunk_id=None,
        )
        for i in range(n)
    ]
    return RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback",
            batch_size=0,
            rerank_time_ms=0,
            cache_hits=0,
            input_count=n,
            output_count=n,
            graph_expansions_added=0,
            graph_expansion_time_ms=0,
        ),
    )


def _make_bundle():
    return ContextBundle(
        grounding_instructions="",
        query_block="",
        evidence_blocks=[],
        citation_index=[],
        trace=BundleTrace(
            evidence_token_count=0,
            overhead_token_count=0,
            total_prompt_tokens=0,
            ctx_evidence_ratio_actual=0.0,
            time_ms=0,
        ),
    )


def _make_session(answer_mode="short"):
    return SessionState(
        session_id="sess_test",
        ckb_ids=[],
        answer_mode=answer_mode,
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=1,
        created_at="2026-01-01T00:00:00",
        last_updated_at="2026-01-01T00:00:00",
    )


def _make_rag_config():
    """Minimal rag_config object sufficient for generate_answer Ollama path."""
    return SimpleNamespace(
        models={"generation": {"model_id": "qwen2.5:14b-instruct", "decoding": {}, "timeouts": {}}},
        token_estimation={"chars_per_token": 4},
        context_packaging_budgets={"ratios": {
            "ctx_output_reserve_ratio": 0.25,
            "ctx_safety_buffer_ratio": 0.10,
        }},
    )


# ===========================================================================
# SECTION 1 — CrossEncoderReranker
# ===========================================================================

def test_a_ce_scores_propagated_and_ranked(monkeypatch):
    """(a) CE scores propagated correctly; output sorted descending; fields populated."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    candidates = _make_candidates(5)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=5, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # Scores: [3.0, 1.5, 2.8, 0.5, 2.1]
    # Expected sorted order: 3.0(i=0), 2.8(i=2), 2.1(i=4), 1.5(i=1), 0.5(i=3)
    fixed_scores = [3.0, 1.5, 2.8, 0.5, 2.1]
    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: fixed_scores,
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    # Score ordering
    assert result.evidence[0].chunk_id == candidates[0].chunk_id
    assert result.evidence[1].chunk_id == candidates[2].chunk_id
    assert result.evidence[2].chunk_id == candidates[4].chunk_id
    assert result.evidence[3].chunk_id == candidates[1].chunk_id
    assert result.evidence[4].chunk_id == candidates[3].chunk_id

    # Score values propagated
    assert result.evidence[0].rerank_score == 3.0
    assert result.evidence[4].rerank_score == 0.5

    # 1-based rank in final output
    for i, e in enumerate(result.evidence):
        assert e.rerank_rank == i + 1

    # Trace
    assert result.trace.model_used == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert result.trace.batch_size == 32
    assert result.trace.input_count == 5
    assert result.trace.output_count == 5
    assert result.trace.cache_hits == 0
    assert result.trace.graph_expansions_added == 0
    assert result.trace.graph_expansion_time_ms == 0
    assert result.trace.rerank_time_ms >= 0

    # EvidenceChunk fields
    assert result.evidence[0].rrf_score == candidates[0].rrf_score
    assert result.evidence[0].source_retrievers == candidates[0].source_retrievers
    assert all(e.provenance == "retrieval" for e in result.evidence)
    assert all(e.graph_seed_chunk_id is None for e in result.evidence)


def test_b_ce_load_failure_graceful_fallback(monkeypatch):
    """(b) CrossEncoder load failure → heuristic fallback, transparent output."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    def _fail_init(self, *args, **kwargs):
        raise OSError("mocked model not found")

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _fail_init)

    candidates = _make_candidates(5)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=5, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert result.trace.model_used == "heuristic_fallback"
    assert result.trace.batch_size == 0
    assert len(result.evidence) > 0
    assert all(e.provenance == "retrieval" for e in result.evidence)
    assert all(e.graph_seed_chunk_id is None for e in result.evidence)


def test_c_ce_already_loaded_singleton_no_reload(monkeypatch):
    """(c) Once CE is loaded, subsequent calls reuse the singleton — no reload."""
    init_count = {"n": 0}

    class _FakeCE:
        def predict(self, pairs, **kwargs):
            return [float(i) for i in range(len(pairs), 0, -1)]

    # Simulate already-loaded state
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", _FakeCE())

    def _counting_init(self, *args, **kwargs):
        init_count["n"] += 1

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _counting_init)

    candidates = _make_candidates(3)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=3, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    rerank(plan, candidate_set, {"ckb_test": conn})
    rerank(plan, candidate_set, {"ckb_test": conn})

    assert init_count["n"] == 0, "CrossEncoder.__init__ must not be called when model already loaded"


def test_d_ce_already_failed_singleton_no_retry(monkeypatch):
    """(d) Once _CE_MODEL=None (load failed), no retry on subsequent calls."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", None)

    init_count = {"n": 0}

    def _counting_init(self, *args, **kwargs):
        init_count["n"] += 1

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _counting_init)

    candidates = _make_candidates(3)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=3, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result1 = rerank(plan, candidate_set, {"ckb_test": conn})
    result2 = rerank(plan, candidate_set, {"ckb_test": conn})

    assert init_count["n"] == 0, "CrossEncoder.__init__ must not be retried after prior failure"
    assert result1.trace.model_used == "heuristic_fallback"
    assert result2.trace.model_used == "heuristic_fallback"


def test_e_ce_db_miss_some_input_count_unaffected(monkeypatch):
    """(e) Some candidates not in DB: input_count = k_rerank_in; output_count = DB hits."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    n_total = 8
    k_rerank_in = 8
    n_in_db = 5  # 3 candidates will miss DB

    candidates = _make_candidates(n_total)
    # Only insert first 5 rows
    chunk_specs = [
        {"chunk_id": candidates[i].chunk_id, "doc_id": candidates[i].doc_id,
         "ckb_id": candidates[i].ckb_id, "chunk_index": i}
        for i in range(n_in_db)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=k_rerank_in, k_evidence=n_in_db, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # predict called with n_in_db pairs, returns descending scores
    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: list(range(len(pairs), 0, -1)),
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    # input_count = min(8, 8) = 8, NOT reduced by DB misses
    assert result.trace.input_count == k_rerank_in
    # output_count = only the 5 DB hits that were scored
    assert result.trace.output_count == n_in_db
    assert result.trace.model_used == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_f_ce_all_db_miss_returns_empty_evidence(monkeypatch):
    """(f) All candidates miss DB → empty evidence; model_used is still CE model ID."""
    class _FakeCE:
        def predict(self, pairs, **kwargs):
            pytest.fail("predict must not be called when no pairs are valid")

    monkeypatch.setattr("rag.query.reranker._CE_MODEL", _FakeCE())

    candidates = _make_candidates(4)
    conn = _make_chunk_db([])  # empty DB — all candidates miss
    plan = _make_plan(k_rerank_in=10, k_evidence=4, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert result.evidence == []
    assert result.trace.output_count == 0
    assert result.trace.input_count == 4
    # model_used = CE model ID even for empty-pairs branch (not heuristic_fallback)
    assert result.trace.model_used == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_g_ce_negative_logit_scores_sorted_correctly(monkeypatch):
    """(g) CE returns negative logits: float cast correct, sort order descending."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    candidates = _make_candidates(4)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=4, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # Negative logits — typical CE score range is [-10, 10]
    # best = -0.5 (i=2), worst = -8.0 (i=3)
    neg_scores = [-1.5, -3.0, -0.5, -8.0]
    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: neg_scores,
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 4
    # Sorted descending: -0.5 > -1.5 > -3.0 > -8.0
    assert result.evidence[0].chunk_id == candidates[2].chunk_id
    assert result.evidence[0].rerank_score == -0.5
    assert result.evidence[1].rerank_score == -1.5
    assert result.evidence[2].rerank_score == -3.0
    assert result.evidence[3].rerank_score == -8.0
    # All scores must be native Python float (not numpy scalar)
    for e in result.evidence:
        assert type(e.rerank_score) is float


def test_h_ce_diversity_cap_enforced(monkeypatch):
    """(h) max_per_doc_post_rerank=1: at most 1 chunk per doc_id in output."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    # 3 candidates from doc_A, 3 from doc_B → cap=1 keeps at most 1 each
    candidates = [
        Candidate(
            chunk_id=f"chk_a_{i:04d}", doc_id="doc_A", ckb_id="ckb_test",
            rrf_score=float(6 - i) / 6, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["dense"], warm_start=False,
        )
        for i in range(3)
    ] + [
        Candidate(
            chunk_id=f"chk_b_{i:04d}", doc_id="doc_B", ckb_id="ckb_test",
            rrf_score=float(3 - i) / 6, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["dense"], warm_start=False,
        )
        for i in range(3)
    ]
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i % 3}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=6, max_per_doc_post_rerank=1)
    candidate_set = _make_candidate_set(candidates)

    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: list(range(len(pairs), 0, -1)),
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) <= 2
    doc_ids = [e.doc_id for e in result.evidence]
    assert doc_ids.count("doc_A") <= 1
    assert doc_ids.count("doc_B") <= 1


def test_i_ce_k_rerank_in_truncation(monkeypatch):
    """(i) Only the first k_rerank_in candidates (by RRF order) are scored."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    n_total = 100
    k_rerank_in = 10

    candidates = [
        Candidate(
            chunk_id=f"chk_doc{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rrf_score=float(n_total - i) / n_total, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        )
        for i in range(n_total)
    ]
    chunk_specs = [
        {"chunk_id": candidates[i].chunk_id, "doc_id": candidates[i].doc_id,
         "ckb_id": candidates[i].ckb_id, "chunk_index": i}
        for i in range(k_rerank_in)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=k_rerank_in, k_evidence=5, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    pairs_seen = {"count": 0}

    def _mock_predict(self, pairs, **kwargs):
        pairs_seen["count"] = len(pairs)
        return list(range(len(pairs), 0, -1))

    monkeypatch.setattr("sentence_transformers.CrossEncoder.predict", _mock_predict)

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert result.trace.input_count == k_rerank_in
    assert pairs_seen["count"] == k_rerank_in
    assert result.trace.model_used == "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_j_ce_k_evidence_cap_independent_of_k_rerank_in(monkeypatch):
    """(j) Output is capped at k_evidence regardless of how many were scored."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    n = 20
    k_evidence = 3

    candidates = _make_candidates(n)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=n, k_evidence=k_evidence, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: list(range(len(pairs), 0, -1)),
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == k_evidence
    assert result.trace.output_count == k_evidence


# ===========================================================================
# SECTION 2 — HeuristicReranker
# ===========================================================================

def test_k_heuristic_formula_exact_score():
    """(k) Formula produces the exact expected score for a single known-input candidate."""
    # rank=1, bm25_hit=1, dense_hit=1, proximity_bonus=0, quality_score=0.5 (no metadata)
    # score = 0.40*(1/2) + 0.20*0.5 + 0.15*1 + 0.15*1 + 0.10*0 = 0.60
    expected = 0.40 * (1.0 / 2) + 0.20 * 0.5 + 0.15 + 0.15 + 0.0

    candidate = Candidate(
        chunk_id="chk_formula_0000", doc_id="doc_f", ckb_id="ckb_test",
        rrf_score=0.9, bm25_score=0.5, dense_score=0.5,
        source_retrievers=["bm25", "dense"], warm_start=False,
    )
    conn = _make_chunk_db([
        {"chunk_id": "chk_formula_0000", "doc_id": "doc_f", "ckb_id": "ckb_test", "chunk_index": 0},
    ])
    plan = _make_plan(k_rerank_in=5, k_evidence=1, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set([candidate])

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 1
    assert abs(result.evidence[0].rerank_score - expected) < 1e-9
    assert result.trace.model_used == "heuristic_fallback"
    assert result.trace.batch_size == 0


def test_l_heuristic_proximity_bonus_fires_for_adjacent_chunks():
    """(l) Proximity bonus = 1.0 when two candidates in same doc have chunk_index diff = 1."""
    # rank=1, bm25=1, dense=1, proximity=1, quality=0.5
    # score = 0.40*(1/2) + 0.20*0.5 + 0.15 + 0.15 + 0.10 = 0.70
    expected_rank1 = 0.40 * (1.0 / 2) + 0.20 * 0.5 + 0.15 + 0.15 + 0.10

    candidates = [
        Candidate(
            chunk_id="chk_prox_0000", doc_id="doc_prox", ckb_id="ckb_test",
            rrf_score=0.9, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
        Candidate(
            chunk_id="chk_prox_0001", doc_id="doc_prox", ckb_id="ckb_test",
            rrf_score=0.8, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
    ]
    conn = _make_chunk_db([
        {"chunk_id": "chk_prox_0000", "doc_id": "doc_prox", "ckb_id": "ckb_test", "chunk_index": 0},
        {"chunk_id": "chk_prox_0001", "doc_id": "doc_prox", "ckb_id": "ckb_test", "chunk_index": 1},
    ])
    plan = _make_plan(k_rerank_in=10, k_evidence=2, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 2
    # Rank 1 should have the full proximity-bonus score
    assert abs(result.evidence[0].rerank_score - expected_rank1) < 1e-9


def test_m_heuristic_proximity_bonus_absent_when_far_apart():
    """(m) Proximity bonus = 0.0 when same-doc candidates differ by > 1 in chunk_index."""
    # rank=1, bm25=1, dense=1, proximity=0, quality=0.5
    # score = 0.40*(1/2) + 0.20*0.5 + 0.15 + 0.15 + 0.0 = 0.60
    expected_rank1 = 0.40 * (1.0 / 2) + 0.20 * 0.5 + 0.15 + 0.15 + 0.0

    candidates = [
        Candidate(
            chunk_id="chk_far_0000", doc_id="doc_far", ckb_id="ckb_test",
            rrf_score=0.9, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
        Candidate(
            chunk_id="chk_far_0005", doc_id="doc_far", ckb_id="ckb_test",
            rrf_score=0.8, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
    ]
    conn = _make_chunk_db([
        {"chunk_id": "chk_far_0000", "doc_id": "doc_far", "ckb_id": "ckb_test", "chunk_index": 0},
        {"chunk_id": "chk_far_0005", "doc_id": "doc_far", "ckb_id": "ckb_test", "chunk_index": 5},
    ])
    plan = _make_plan(k_rerank_in=10, k_evidence=2, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 2
    assert abs(result.evidence[0].rerank_score - expected_rank1) < 1e-9


def test_n_heuristic_quality_score_from_metadata_json():
    """(n) Quality score is read from metadata_json when present; default is 0.5."""
    high_quality = 0.95
    # chk_hq_0000 is index 0 in candidates → rank=1 in heuristic formula (input RRF order)
    # rank=1, bm25=1, dense=1, proximity=0, quality=0.95
    expected = 0.40 * (1.0 / 2) + 0.20 * high_quality + 0.15 + 0.15 + 0.0
    # chk_noq_0000 is index 1 in candidates → rank=2 in heuristic formula (input RRF order)
    # rank=2, bm25=1, dense=1, proximity=0, quality=0.5
    default_expected = 0.40 * (1.0 / 3) + 0.20 * 0.5 + 0.15 + 0.15 + 0.0

    candidates = [
        Candidate(
            chunk_id="chk_hq_0000", doc_id="doc_hq", ckb_id="ckb_test",
            rrf_score=0.9, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
        Candidate(
            chunk_id="chk_noq_0000", doc_id="doc_noq", ckb_id="ckb_test",
            rrf_score=0.8, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        ),
    ]
    conn = _make_chunk_db([
        {"chunk_id": "chk_hq_0000", "doc_id": "doc_hq", "ckb_id": "ckb_test", "chunk_index": 0,
         "metadata_json": json.dumps({"doc_quality_score": high_quality})},
        {"chunk_id": "chk_noq_0000", "doc_id": "doc_noq", "ckb_id": "ckb_test", "chunk_index": 0},
    ])
    plan = _make_plan(k_rerank_in=5, k_evidence=2, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    # High-quality chunk should score higher and sort first
    hq_chunk = next(e for e in result.evidence if e.chunk_id == "chk_hq_0000")
    noq_chunk = next(e for e in result.evidence if e.chunk_id == "chk_noq_0000")
    assert abs(hq_chunk.rerank_score - expected) < 1e-9
    assert abs(noq_chunk.rerank_score - default_expected) < 1e-9
    assert hq_chunk.rerank_score > noq_chunk.rerank_score


def test_o_heuristic_diversity_cap_enforced():
    """(o) max_per_doc_post_rerank=1 removes excess same-doc candidates."""
    candidates = [
        Candidate(
            chunk_id=f"chk_same_{i:04d}", doc_id="doc_same", ckb_id="ckb_test",
            rrf_score=float(4 - i) / 4, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        )
        for i in range(4)
    ]
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=4, max_per_doc_post_rerank=1)
    candidate_set = _make_candidate_set(candidates)

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 1
    assert result.evidence[0].doc_id == "doc_same"


def test_p_heuristic_db_miss_some_input_count_unaffected():
    """(p) Heuristic: DB-miss candidates silently skipped; input_count reflects truncated list."""
    n_total = 6
    n_in_db = 3
    candidates = _make_candidates(n_total)
    chunk_specs = [
        {"chunk_id": candidates[i].chunk_id, "doc_id": candidates[i].doc_id,
         "ckb_id": candidates[i].ckb_id, "chunk_index": i}
        for i in range(n_in_db)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=n_total, k_evidence=n_total, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    result = HeuristicReranker().rerank(plan, candidate_set, {"ckb_test": conn})

    # input_count = min(6, 6) = 6, output_count = 3 (DB hits only)
    assert result.trace.input_count == n_total
    assert result.trace.output_count == n_in_db
    assert result.trace.model_used == "heuristic_fallback"


# ===========================================================================
# SECTION 3 — Shared reranker invariants
# ===========================================================================

def test_q_empty_candidates_guard_no_model_instantiation(monkeypatch):
    """(q) Empty CandidateSet returns early; CrossEncoderReranker never instantiated."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    init_count = {"n": 0}

    def _counting_init(self, *args, **kwargs):
        init_count["n"] += 1

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _counting_init)

    empty_set = CandidateSet(
        candidates=[],
        trace=RetrievalTrace(
            bm25_count=0, dense_count=0, warm_count=0,
            union_count_pre_cap=0, union_count_post_cap=0,
            fusion_method="rrf", time_ms=0,
        ),
    )

    result = rerank(plan=None, candidates=empty_set, conns=None)

    assert result.evidence == []
    assert result.trace.input_count == 0
    assert result.trace.output_count == 0
    assert result.trace.model_used == "heuristic_fallback"
    assert init_count["n"] == 0


def test_r_input_count_is_min_not_db_hits(monkeypatch):
    """(r) input_count = min(len(candidates), k_rerank_in); DB misses do not reduce it."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    n_candidates = 20
    k_rerank_in = 15
    n_in_db = 5  # Only 5 of the 15 truncated have DB rows

    candidates = _make_candidates(n_candidates)
    chunk_specs = [
        {"chunk_id": candidates[i].chunk_id, "doc_id": candidates[i].doc_id,
         "ckb_id": candidates[i].ckb_id, "chunk_index": i}
        for i in range(n_in_db)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=k_rerank_in, k_evidence=10, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: list(range(len(pairs), 0, -1)),
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert result.trace.input_count == min(n_candidates, k_rerank_in)  # 15
    assert result.trace.output_count == n_in_db  # 5


def test_s_evidence_chunk_all_fields_populated(monkeypatch):
    """(s) All EvidenceChunk optional fields are populated correctly from Candidate."""
    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    rrf_score = 0.7654
    source_retrievers = ["bm25", "dense", "warm"]
    candidate = Candidate(
        chunk_id="chk_fields_0000", doc_id="doc_f", ckb_id="ckb_xyz",
        rrf_score=rrf_score, bm25_score=0.5, dense_score=0.6,
        source_retrievers=source_retrievers, warm_start=True,
    )
    conn = _make_chunk_db([
        {"chunk_id": "chk_fields_0000", "doc_id": "doc_f", "ckb_id": "ckb_xyz", "chunk_index": 0},
    ])
    plan = _make_plan(k_rerank_in=5, k_evidence=1, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set([candidate])

    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: [2.5],
    )

    result = rerank(plan, candidate_set, {"ckb_test": conn})

    assert len(result.evidence) == 1
    e = result.evidence[0]
    assert e.chunk_id == "chk_fields_0000"
    assert e.doc_id == "doc_f"
    assert e.ckb_id == "ckb_xyz"
    assert e.rerank_rank == 1
    assert e.provenance == "retrieval"
    assert e.rrf_score == rrf_score
    assert e.source_retrievers == source_retrievers
    assert e.graph_seed_chunk_id is None


# ===========================================================================
# SECTION 4 — Not-found gate (evaluate_not_found)
# ===========================================================================

def test_A_not_found_all_3_applicable_signals_fire():
    """(A) All 3 applicable signals fire (entity skipped) → is_not_found=True."""
    # same doc, dense-only, flat score → low_doc_diversity + weak_bm25 + flat_rerank all fire
    evidence = _make_evidence_list(n=8, same_doc=True, all_dense=True)
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert decision.is_not_found is True
    assert decision.partial_answer_possible is False
    assert set(decision.fired_signals) == {"low_doc_diversity", "weak_bm25_anchoring", "flat_rerank_confidence"}
    assert "low_entity_overlap" not in decision.fired_signals


def test_B_not_found_2_of_3_fire_partial_true():
    """(B) 2 of 3 applicable signals fire → is_not_found=False, partial=True."""
    # distinct docs (low_doc_diversity won't fire), dense-only, flat score
    evidence = _make_evidence_list(n=8, same_doc=False, all_dense=True)
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert decision.is_not_found is False
    assert decision.partial_answer_possible is True
    assert "low_doc_diversity" not in decision.fired_signals
    assert "weak_bm25_anchoring" in decision.fired_signals
    assert "flat_rerank_confidence" in decision.fired_signals


def test_C_not_found_1_of_3_fires_partial_true():
    """(C) 1 of 3 applicable signals fires → is_not_found=False, partial=True."""
    # distinct docs, BM25 present on all → only flat_rerank fires (all scores equal)
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_doc{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=1.0,  # flat → flat_rerank fires
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["bm25", "dense"],  # BM25 present → weak_bm25 won't fire
            graph_seed_chunk_id=None,
        )
        for i in range(8)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32, rerank_time_ms=100, cache_hits=0,
            input_count=8, output_count=8,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert decision.is_not_found is False
    assert decision.partial_answer_possible is True
    assert "flat_rerank_confidence" in decision.fired_signals
    assert "low_doc_diversity" not in decision.fired_signals
    assert "weak_bm25_anchoring" not in decision.fired_signals


def test_D_not_found_0_signals_fire():
    """(D) 0 signals fire → is_not_found=False, partial=False."""
    # distinct docs, BM25 everywhere, wide score spread (10→3 → spread=(10-3)/10=0.70 > 0.05)
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_doc{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=10.0 - i,  # rank1=10, rank_k=3 → spread=0.70
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["bm25", "dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(8)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32, rerank_time_ms=0, cache_hits=0,
            input_count=8, output_count=8,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert decision.is_not_found is False
    assert decision.partial_answer_possible is False
    assert decision.fired_signals == []


def test_E_entity_overlap_fires_when_no_match():
    """(E) Entity overlap signal fires when entity text absent from chunk text values."""
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_docX_{i:04d}", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=10.0 - i, rerank_rank=i + 1, provenance="retrieval",
            rrf_score=0.5, source_retrievers=["bm25", "dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(5)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=5, output_count=5,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    entities = [EntityMatch(canonical="zzznomatch", aliases=[], span="zzznomatch", label="ORG")]
    qur = _make_qur(entities=entities)
    config = _make_not_found_config()
    # chunk_texts contains text that does NOT include "zzznomatch" → signal fires
    chunk_texts = {c.chunk_id: "some generic text about topics" for c in chunks}

    decision = evaluate_not_found(evidence, qur, config, chunk_texts=chunk_texts)

    assert "low_entity_overlap" in decision.fired_signals
    assert "low_entity_overlap" in decision.signal_values
    assert decision.signal_values["low_entity_overlap"] == 0.0


def test_F_entity_overlap_does_not_fire_when_matched():
    """(F) Entity overlap does NOT fire when entity text found in chunk text values."""
    chunks = [
        EvidenceChunk(
            chunk_id="chk_doc0_0000", doc_id="doc_0", ckb_id="ckb_test",
            rerank_score=5.0, rerank_rank=1, provenance="retrieval",
            rrf_score=0.5, source_retrievers=["bm25", "dense"],
            graph_seed_chunk_id=None,
        ),
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=1, output_count=1,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    entities = [EntityMatch(canonical="python", aliases=[], span="python", label="ORG")]
    qur = _make_qur(entities=entities)
    config = _make_not_found_config()
    # chunk_texts contains "python" → entity IS found → signal does NOT fire
    chunk_texts = {"chk_doc0_0000": "text containing python keyword and related concepts"}

    decision = evaluate_not_found(evidence, qur, config, chunk_texts=chunk_texts)

    assert "low_entity_overlap" not in decision.fired_signals
    # value should reflect a match (1/1 = 1.0)
    assert decision.signal_values.get("low_entity_overlap", 1.0) >= 0.20


def test_G_not_found_all_4_signals_fire_with_entities():
    """(G) 4-signal AND gate: same doc + no BM25 + flat score + unmatched entity → is_not_found=True."""
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_docA_{i:04d}", doc_id="doc_A", ckb_id="ckb_test",
            rerank_score=1.0,  # flat
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["dense"],  # no BM25
            graph_seed_chunk_id=None,
        )
        for i in range(8)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=8, output_count=8,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    entities = [EntityMatch(canonical="zzznomatch", aliases=[], span="zzznomatch", label="PERSON")]
    qur = _make_qur(entities=entities)
    config = _make_not_found_config()
    # chunk_texts where entity text does not appear in any value → signal fires
    chunk_texts = {c.chunk_id: "general discussion about unrelated topics" for c in chunks}

    decision = evaluate_not_found(evidence, qur, config, chunk_texts=chunk_texts)

    assert decision.is_not_found is True
    assert decision.partial_answer_possible is False
    assert set(decision.fired_signals) == {
        "low_doc_diversity", "low_entity_overlap",
        "weak_bm25_anchoring", "flat_rerank_confidence",
    }


def test_H_score_rank1_zero_flat_signal_fires():
    """(H) score_rank1 == 0.0: division-by-zero guard triggers flat_rerank_confidence."""
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_doc{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=0.0,  # score_rank1 = 0.0 → guard fires
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["bm25", "dense"],  # BM25 present → weak_bm25 won't fire
            graph_seed_chunk_id=None,
        )
        for i in range(4)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=4, output_count=4,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert "flat_rerank_confidence" in decision.fired_signals
    assert decision.signal_values["flat_rerank_confidence"] == 0.0


def test_I_score_rank1_negative_flat_signal_fires():
    """(I) score_rank1 < 0 (negative CE logit): same guard fires as score_rank1 == 0."""
    # All negative scores; score_rank1 = -2.0 ≤ 0.0 → guard fires
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_neg{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=-2.0 - i,
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["bm25", "dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(4)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="cross-encoder/ms-marco-MiniLM-L-6-v2",
            batch_size=32, rerank_time_ms=0, cache_hits=0,
            input_count=4, output_count=4,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert "flat_rerank_confidence" in decision.fired_signals
    assert decision.signal_values["flat_rerank_confidence"] == 0.0


def test_J_threshold_boundary_does_not_fire():
    """(J) Metric == threshold does NOT fire: condition is strict less-than."""
    # low_doc_diversity threshold = 0.15
    # n=20 chunks, 3 distinct docs → ratio = 3/20 = 0.15 exactly → must NOT fire
    n = 20
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_bnd_{i:04d}", doc_id=f"doc_{i % 3}", ckb_id="ckb_test",
            rerank_score=10.0 - i * 0.5,
            rerank_rank=i + 1, provenance="retrieval", rrf_score=0.5,
            source_retrievers=["bm25", "dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(n)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=n, output_count=n,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    # 3/20 = 0.15 == threshold → condition is < 0.15 → does NOT fire
    assert "low_doc_diversity" not in decision.fired_signals
    assert abs(decision.signal_values["low_doc_diversity"] - 0.15) < 1e-9


def test_K_single_chunk_edge_case():
    """(K) Single chunk: no division errors; correct signal values."""
    # 1 chunk: low_doc_diversity = 1/1 = 1.0 (won't fire)
    # flat_rerank: score_rank1 = score_rank_k = 5.0 → spread = 0.0 < 0.05 → fires
    chunk = EvidenceChunk(
        chunk_id="chk_single_0000", doc_id="doc_only", ckb_id="ckb_test",
        rerank_score=5.0, rerank_rank=1, provenance="retrieval",
        rrf_score=0.5, source_retrievers=["dense"],
        graph_seed_chunk_id=None,
    )
    evidence = RerankedEvidenceList(
        evidence=[chunk],
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=1, output_count=1,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)  # must not raise

    assert isinstance(decision.is_not_found, bool)
    assert isinstance(decision.partial_answer_possible, bool)
    assert "low_doc_diversity" not in decision.fired_signals   # 1.0 not < 0.15
    assert "flat_rerank_confidence" in decision.fired_signals  # spread = 0.0 < 0.05
    assert decision.signal_values["flat_rerank_confidence"] == 0.0


def test_L_signal_values_contains_all_applicable_signals():
    """(L) signal_values keys = exactly the set of applicable (non-skipped) signals."""
    evidence = _make_evidence_list(n=5, same_doc=True, all_dense=True)
    qur = _make_qur(entities=[])  # entity overlap skipped
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert set(decision.signal_values.keys()) == {
        "low_doc_diversity",
        "weak_bm25_anchoring",
        "flat_rerank_confidence",
    }


def test_M_entity_skipped_excluded_from_signal_values():
    """(M) When entities=[], entity overlap excluded from both signal_values and fired_signals."""
    evidence = _make_evidence_list(n=5)
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert "low_entity_overlap" not in decision.signal_values
    assert "low_entity_overlap" not in decision.fired_signals


def test_N_bm25_mixed_sources_accurate_fraction():
    """(N) BM25 fraction computed correctly with mixed source_retrievers."""
    # 8 chunks: 2 have BM25, 6 dense-only → bm25_fraction = 2/8 = 0.25 > 0.10 → does NOT fire
    chunks = [
        EvidenceChunk(
            chunk_id=f"chk_mix{i}_0000", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rerank_score=10.0 - i, rerank_rank=i + 1, provenance="retrieval",
            rrf_score=0.5,
            source_retrievers=["bm25", "dense"] if i < 2 else ["dense"],
            graph_seed_chunk_id=None,
        )
        for i in range(8)
    ]
    evidence = RerankedEvidenceList(
        evidence=chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=8, output_count=8,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur(entities=[])
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert abs(decision.signal_values["weak_bm25_anchoring"] - 0.25) < 1e-9
    assert "weak_bm25_anchoring" not in decision.fired_signals


def test_O_empty_evidence_guard():
    """(O) Empty evidence list → is_not_found=True with 'empty_evidence' signal only."""
    evidence = RerankedEvidenceList(
        evidence=[],
        trace=RerankTrace(
            model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
            cache_hits=0, input_count=0, output_count=0,
            graph_expansions_added=0, graph_expansion_time_ms=0,
        ),
    )
    qur = _make_qur()
    config = _make_not_found_config()

    decision = evaluate_not_found(evidence, qur, config)

    assert decision.is_not_found is True
    assert decision.fired_signals == ["empty_evidence"]
    assert decision.signal_values == {}
    assert decision.partial_answer_possible is False


# ===========================================================================
# SECTION 5 — Generator short-circuit
# ===========================================================================

def test_P_not_found_true_short_circuits_with_exact_response():
    """(P) is_not_found=True → short-circuit; exact response shape per spec."""
    from rag.query.generator import generate_answer

    decision = NotFoundDecision(
        is_not_found=True,
        fired_signals=["low_doc_diversity", "weak_bm25_anchoring", "flat_rerank_confidence"],
        signal_values={"low_doc_diversity": 0.125, "weak_bm25_anchoring": 0.0, "flat_rerank_confidence": 0.0},
        partial_answer_possible=False,
    )

    # rag_config is never accessed in the not-found branch
    answer, outline = generate_answer(_make_bundle(), _make_session(), {}, not_found_decision=decision)

    assert answer.final_text == "Not found in selected sources"
    assert outline.units == []
    assert answer.outline_map.units == []
    assert answer.generation_trace.model_id == "none"
    assert answer.generation_trace.prompt_tokens == 0
    assert answer.generation_trace.completion_tokens == 0
    assert answer.generation_trace.time_ms == 0
    assert answer.generation_trace.temperature == 0.0


def test_Q_not_found_false_proceeds_past_gate():
    """(Q) is_not_found=False → short-circuit gate not taken; proceeds to Ollama path.

    We don't rely on Ollama being down. Either:
    - Ollama unreachable: GenerationError is raised (not the not-found sentinel).
    - Ollama reachable: response is NOT the not-found sentinel text.
    Either way proves the short-circuit was not taken.
    """
    from rag.query.generator import generate_answer, GenerationError

    decision = NotFoundDecision(
        is_not_found=False,
        fired_signals=["flat_rerank_confidence"],
        signal_values={"low_doc_diversity": 0.5, "weak_bm25_anchoring": 0.5, "flat_rerank_confidence": 0.0},
        partial_answer_possible=True,
    )

    try:
        answer, _ = generate_answer(_make_bundle(), _make_session(), _make_rag_config(), not_found_decision=decision)
        assert answer.final_text != "Not found in selected sources"
    except GenerationError:
        pass  # Ollama unreachable — short-circuit was definitely not taken


def test_R_not_found_none_proceeds_past_gate():
    """(R) not_found_decision=None → short-circuit gate not taken; proceeds to Ollama path.

    We don't rely on Ollama being down. Instead we verify:
    - If Ollama is unreachable: a GenerationError is raised (not the not-found sentinel).
    - If Ollama is reachable: the response is NOT the not-found sentinel text.
    Either way proves the short-circuit was not taken.
    """
    from rag.query.generator import generate_answer, GenerationError

    try:
        answer, _ = generate_answer(_make_bundle(), _make_session(), _make_rag_config(), not_found_decision=None)
        # Ollama responded — verify the not-found sentinel was NOT returned
        assert answer.final_text != "Not found in selected sources"
    except GenerationError:
        pass  # Ollama unreachable — short-circuit was definitely not taken


# ===========================================================================
# SECTION 6 — GAP-07: Integration chain (rerank → not-found → generate)
# ===========================================================================

def test_chain_not_found_true_ollama_never_called(monkeypatch):
    """(GAP-07a) is_not_found=True: rerank feeds evaluate_not_found which feeds generate_answer.

    Final text must be the sentinel. Ollama is never called.
    CrossEncoder is mocked so the test runs offline.
    """
    from rag.query.reranker import rerank
    from rag.query.not_found import evaluate_not_found
    from rag.query.generator import generate_answer

    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    # All candidates from same doc, all dense-only, flat score → all 3 signals fire.
    # Need >=7 chunks so distinct_doc_count/n = 1/n < 0.15 (the low_doc_diversity threshold).
    # Using 10: 1/10 = 0.10 < 0.15 ✓
    candidates = [
        Candidate(
            chunk_id=f"chk_same_{i:04d}", doc_id="doc_only", ckb_id="ckb_test",
            rrf_score=1.0, bm25_score=None, dense_score=0.5,
            source_retrievers=["dense"], warm_start=False,
        )
        for i in range(10)
    ]
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=15, k_evidence=10, max_per_doc_post_rerank=10)
    candidate_set = _make_candidate_set(candidates)

    # Mock CE to return flat scores so flat_rerank_confidence fires
    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: [1.0] * len(pairs),
    )

    # Step: rerank
    evidence_list = rerank(plan, candidate_set, {"ckb_test": conn})

    # Step: evaluate_not_found (entities=[], so 3-signal gate)
    qur = _make_qur(entities=[])
    config = _make_not_found_config()
    decision = evaluate_not_found(evidence_list, qur, config)

    # The 3 signals (same doc + no BM25 + flat) must all fire
    assert decision.is_not_found is True

    # Step: generate_answer — must short-circuit, Ollama never called
    ollama_called = {"n": 0}

    def _fake_post(self_or_url, *args, **kwargs):
        ollama_called["n"] += 1
        raise AssertionError("Ollama must not be called when is_not_found=True")

    import rag.index.embedder as embedder_module_local
    monkeypatch.setattr(embedder_module_local, "_QUERY_CLIENT", type(
        "_FakeClient", (), {"post": _fake_post}
    )())

    answer, outline = generate_answer(
        _make_bundle(), _make_session(), _make_rag_config(), not_found_decision=decision
    )

    assert answer.final_text == "Not found in selected sources"
    assert outline.units == []
    assert answer.generation_trace.model_id == "none"
    assert ollama_called["n"] == 0


def test_chain_not_found_false_generator_proceeds(monkeypatch):
    """(GAP-07b) is_not_found=False: rerank feeds evaluate_not_found which feeds generate_answer.

    Generator must be called (Ollama mocked). Sentinel NOT returned.
    """
    from rag.query.reranker import rerank
    from rag.query.not_found import evaluate_not_found
    from rag.query.generator import generate_answer, GenerationError

    monkeypatch.setattr("rag.query.reranker._CE_MODEL", reranker_module._UNLOADED)

    # Distinct docs, BM25 present, wide spread → no signals fire
    candidates = [
        Candidate(
            chunk_id=f"chk_doc{i}_{i:04d}", doc_id=f"doc_{i}", ckb_id="ckb_test",
            rrf_score=float(5 - i) / 5, bm25_score=0.5, dense_score=0.5,
            source_retrievers=["bm25", "dense"], warm_start=False,
        )
        for i in range(5)
    ]
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=10, k_evidence=5, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # Wide scores → flat_rerank_confidence will not fire
    fixed_scores = [5.0, 4.0, 3.0, 2.0, 1.0]
    monkeypatch.setattr(
        "sentence_transformers.CrossEncoder.predict",
        lambda self, pairs, **kwargs: fixed_scores,
    )

    evidence_list = rerank(plan, candidate_set, {"ckb_test": conn})
    qur = _make_qur(entities=[])
    config = _make_not_found_config()
    decision = evaluate_not_found(evidence_list, qur, config)

    # Distinct docs + BM25 + wide spread → is_not_found=False
    assert decision.is_not_found is False

    # generate_answer proceeds past gate — either Ollama responds or raises GenerationError
    try:
        answer, _ = generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(), not_found_decision=decision
        )
        assert answer.final_text != "Not found in selected sources"
    except GenerationError:
        pass  # Ollama unreachable — short-circuit was definitely not taken


# ===========================================================================
# SECTION 7 — GAP-08/09/10/11: coherence-gap fixes
# ===========================================================================

import httpx as _real_httpx
from types import SimpleNamespace as _NS


# ---------------------------------------------------------------------------
# Helpers shared by GAP-09 / GAP-10 / GAP-11
# ---------------------------------------------------------------------------

class _MockResp:
    """Mock httpx streaming response."""
    def __init__(self, status_code, lines=None):
        self.status_code = status_code
        self._lines = lines or []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise _real_httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=_real_httpx.Request("POST", "http://localhost:11434/api/generate"),
                response=_real_httpx.Response(self.status_code),
            )

    def iter_lines(self):
        yield from self._lines


class _MockStreamCtx:
    def __init__(self, resp):
        self._resp = resp
    def __enter__(self):
        return self._resp
    def __exit__(self, *args):
        pass


class _MockHttpxClient:
    """Replay a fixed sequence of responses for client.stream() calls."""
    def __init__(self, responses):
        self._seq = iter(responses)
        self.stream_calls = 0

    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass

    def stream(self, *args, **kwargs):
        self.stream_calls += 1
        return _MockStreamCtx(next(self._seq))


def _make_fake_httpx(client):
    """Return a SimpleNamespace that replaces httpx in generator.py."""
    return _NS(
        Client=lambda **kwargs: client,
        Timeout=_real_httpx.Timeout,
        HTTPError=_real_httpx.HTTPError,
        HTTPStatusError=_real_httpx.HTTPStatusError,
    )


_OK_LINES = [
    '{"response":"hello ","done":false}',
    '{"response":"world","done":true,"prompt_eval_count":5,"eval_count":3}',
]


def _make_packager_chunk_db(chunk_specs):
    """In-memory DB with full chunk schema (including token_estimate) for packager tests."""
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id         TEXT PRIMARY KEY,
            doc_id           TEXT NOT NULL,
            ckb_id           TEXT NOT NULL,
            chunk_index      INTEGER NOT NULL,
            text_raw         TEXT,
            text_norm        TEXT,
            text_raw_path    TEXT,
            text_norm_path   TEXT,
            token_estimate   INTEGER,
            active           INTEGER DEFAULT 1,
            metadata_json    TEXT,
            heading_path_json TEXT,
            duplicate_of_chunk_id TEXT,
            boilerplate_flag INTEGER DEFAULT 0,
            chunk_type       TEXT,
            page             INTEGER,
            element_index_start INTEGER,
            element_index_end   INTEGER,
            start_offset     INTEGER,
            end_offset       INTEGER
        )
    """)
    for s in chunk_specs:
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_raw, token_estimate) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (s["chunk_id"], s["doc_id"], s["ckb_id"], s["chunk_index"],
             s.get("text_raw", "x" * 100), s.get("token_estimate")),
        )
    conn.commit()
    return conn


def _make_packager_config(context_window=8192, max_per_doc=5):
    return _NS(
        models={"generation": {"context_window": context_window}},
        token_estimation={"chars_per_token": 4},
        context_packaging_budgets={"ratios": {
            "ctx_evidence_ratio": 0.55,
            "ctx_output_reserve_ratio": 0.25,
            "ctx_safety_buffer_ratio": 0.10,
        }},
        dedup_and_diversity={"max_per_doc_post_rerank": max_per_doc},
    )


def _make_evidence_chunk(chunk_id, doc_id, rank=1):
    return EvidenceChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        ckb_id="ckb_test",
        rerank_score=1.0,
        rerank_rank=rank,
        provenance="retrieval",
        rrf_score=0.5,
        source_retrievers=["bm25", "dense"],
        graph_seed_chunk_id=None,
    )


def _make_reranked(evidence_chunks):
    return RerankedEvidenceList(
        evidence=evidence_chunks,
        trace=RerankTrace(
            model_used="heuristic_fallback",
            batch_size=0,
            rerank_time_ms=0,
            cache_hits=0,
            input_count=len(evidence_chunks),
            output_count=len(evidence_chunks),
            graph_expansions_added=0,
            graph_expansion_time_ms=0,
        ),
    )


# ---------------------------------------------------------------------------
# GAP-08: CrossEncoder retry-on-transient-failure
# ---------------------------------------------------------------------------

def test_gap08_a_first_failure_retry_on_second_call(monkeypatch):
    """First load failure → _CE_LOAD_ATTEMPTS==1, _CE_MODEL is _UNLOADED;
    second call must re-enter the load block (init called twice).
    """
    import rag.query.reranker as rm
    monkeypatch.setattr(rm, "_CE_MODEL", rm._UNLOADED)
    monkeypatch.setattr(rm, "_CE_LOAD_ATTEMPTS", 0)

    init_calls = {"n": 0}

    def _always_fail(self, *args, **kwargs):
        init_calls["n"] += 1
        raise ImportError("transient: no model")

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _always_fail)

    candidates = _make_candidates(2)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=5, k_evidence=2, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # First call — load fails (attempt 1)
    result1 = rerank(plan, candidate_set, {"ckb_test": conn})
    assert rm._CE_LOAD_ATTEMPTS == 1
    assert rm._CE_MODEL is rm._UNLOADED  # still retryable
    assert result1.trace.model_used == "heuristic_fallback"

    # Second call — must re-enter load block (retry confirmed by init being called again)
    rerank(plan, candidate_set, {"ckb_test": conn})
    assert init_calls["n"] == 2


def test_gap08_b_three_failures_permanent(monkeypatch):
    """Three consecutive load failures → _CE_MODEL=None (permanent);
    fourth call uses heuristic and does NOT re-enter load block.
    """
    import rag.query.reranker as rm
    monkeypatch.setattr(rm, "_CE_MODEL", rm._UNLOADED)
    monkeypatch.setattr(rm, "_CE_LOAD_ATTEMPTS", 0)

    init_calls = {"n": 0}

    def _always_fail(self, *args, **kwargs):
        init_calls["n"] += 1
        raise ImportError("always fails")

    monkeypatch.setattr("sentence_transformers.CrossEncoder.__init__", _always_fail)

    candidates = _make_candidates(2)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=5, k_evidence=2, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # Three failures
    for _ in range(3):
        rerank(plan, candidate_set, {"ckb_test": conn})
    assert rm._CE_LOAD_ATTEMPTS == 3
    assert rm._CE_MODEL is None  # permanent

    # Fourth call — does NOT re-enter load block
    calls_before = init_calls["n"]
    result4 = rerank(plan, candidate_set, {"ckb_test": conn})
    assert init_calls["n"] == calls_before  # init never called again
    assert result4.trace.model_used == "heuristic_fallback"


def test_gap08_c_successful_second_attempt(monkeypatch):
    """Successful load on second attempt → CE used; heuristic NOT invoked for that call."""
    import rag.query.reranker as rm
    monkeypatch.setattr(rm, "_CE_MODEL", rm._UNLOADED)
    monkeypatch.setattr(rm, "_CE_LOAD_ATTEMPTS", 0)

    call_n = {"n": 0}

    class _FailFirstCE:
        def __init__(self, model_id, **kwargs):
            call_n["n"] += 1
            if call_n["n"] == 1:
                raise ImportError("first transient fail")
            # Second call succeeds; predict works

        def predict(self, pairs, **kwargs):
            return [float(i + 1) for i in range(len(pairs))]

    monkeypatch.setattr("sentence_transformers.CrossEncoder", _FailFirstCE)

    candidates = _make_candidates(3)
    chunk_specs = [
        {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id, "chunk_index": i}
        for i, c in enumerate(candidates)
    ]
    conn = _make_chunk_db(chunk_specs)
    plan = _make_plan(k_rerank_in=5, k_evidence=3, max_per_doc_post_rerank=5)
    candidate_set = _make_candidate_set(candidates)

    # First call: transient failure → heuristic
    result1 = rerank(plan, candidate_set, {"ckb_test": conn})
    assert result1.trace.model_used == "heuristic_fallback"
    assert rm._CE_MODEL is rm._UNLOADED

    # Second call: load succeeds → CE model used
    result2 = rerank(plan, candidate_set, {"ckb_test": conn})
    assert rm._CE_MODEL is not None
    assert rm._CE_MODEL is not rm._UNLOADED
    assert result2.trace.model_used != "heuristic_fallback"


# ---------------------------------------------------------------------------
# GAP-09: Generator retry on Ollama 500
# ---------------------------------------------------------------------------

def test_gap09_a_500_then_200_returns_answer(monkeypatch):
    """First call returns 500, second returns 200 → GeneratedAnswer returned;
    WARNING logged once; stream called exactly twice.
    """
    import rag.query.generator as gen_module

    client = _MockHttpxClient([
        _MockResp(500),
        _MockResp(200, _OK_LINES),
    ])
    monkeypatch.setattr(gen_module, "httpx", _make_fake_httpx(client))
    monkeypatch.setattr(gen_module, "_RETRY_SLEEP_S", 0)

    answer, outline = gen_module.generate_answer(
        _make_bundle(), _make_session(), _make_rag_config(),
    )

    assert answer.final_text == "hello world"
    assert client.stream_calls == 2
    assert outline is not None


def test_gap09_b_two_500s_raises_generation_error(monkeypatch):
    """Two consecutive 500s → GenerationError raised; stream called exactly twice."""
    import rag.query.generator as gen_module

    client = _MockHttpxClient([
        _MockResp(500),
        _MockResp(500),
    ])
    monkeypatch.setattr(gen_module, "httpx", _make_fake_httpx(client))
    monkeypatch.setattr(gen_module, "_RETRY_SLEEP_S", 0)

    with pytest.raises(gen_module.GenerationError):
        gen_module.generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(),
        )

    assert client.stream_calls == 2


def test_gap09_c_4xx_raises_immediately_no_retry(monkeypatch):
    """4xx → GenerationError raised immediately; stream called exactly once; no sleep."""
    import rag.query.generator as gen_module

    sleep_calls = {"n": 0}
    monkeypatch.setattr(gen_module.time, "sleep", lambda s: sleep_calls.__setitem__("n", sleep_calls["n"] + 1))

    client = _MockHttpxClient([
        _MockResp(400),
    ])
    monkeypatch.setattr(gen_module, "httpx", _make_fake_httpx(client))
    monkeypatch.setattr(gen_module, "_RETRY_SLEEP_S", 0)

    with pytest.raises(gen_module.GenerationError):
        gen_module.generate_answer(
            _make_bundle(), _make_session(), _make_rag_config(),
        )

    assert client.stream_calls == 1
    assert sleep_calls["n"] == 0  # no sleep on 4xx


# ---------------------------------------------------------------------------
# GAP-10: Packager prefers stored token_estimate
# ---------------------------------------------------------------------------

def test_gap10_a_stored_estimate_used_over_char_ratio(monkeypatch):
    """Stored token_estimate=80 with 400-char text → packager uses 80, not 100."""
    from rag.query.packager import package_context

    chunk_id, doc_id = "chk_test_0000", "doc_test"
    conn = _make_packager_chunk_db([{
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "ckb_id": "ckb_test",
        "chunk_index": 0,
        "text_raw": "A" * 400,  # char-ratio = 100 tokens
        "token_estimate": 80,   # stored = 80 (differs from char-ratio)
    }])
    evidence = _make_reranked([_make_evidence_chunk(chunk_id, doc_id)])
    plan = _make_plan(k_rerank_in=5, k_evidence=5, max_per_doc_post_rerank=5)
    cfg = _make_packager_config()

    result = package_context(evidence, plan, {"ckb_test": conn}, cfg)

    # Stored value 80 used — NOT 100 (char-ratio)
    assert result.trace.evidence_token_count == 80


def test_gap10_b_none_estimate_falls_back_to_char_ratio(monkeypatch):
    """token_estimate=None → packager falls back to len(text_raw) // chars_per_token."""
    from rag.query.packager import package_context

    chunk_id, doc_id = "chk_test_0000", "doc_test"
    conn = _make_packager_chunk_db([{
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "ckb_id": "ckb_test",
        "chunk_index": 0,
        "text_raw": "A" * 400,  # char-ratio = 100
        "token_estimate": None,
    }])
    evidence = _make_reranked([_make_evidence_chunk(chunk_id, doc_id)])
    plan = _make_plan(k_rerank_in=5, k_evidence=5, max_per_doc_post_rerank=5)
    cfg = _make_packager_config()

    result = package_context(evidence, plan, {"ckb_test": conn}, cfg)

    assert result.trace.evidence_token_count == 100  # char-ratio fallback


def test_gap10_c_zero_estimate_falls_back_to_char_ratio(monkeypatch):
    """token_estimate=0 (falsy) → packager falls back to char-ratio (0 is invalid)."""
    from rag.query.packager import package_context

    chunk_id, doc_id = "chk_test_0000", "doc_test"
    conn = _make_packager_chunk_db([{
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "ckb_id": "ckb_test",
        "chunk_index": 0,
        "text_raw": "A" * 400,  # char-ratio = 100
        "token_estimate": 0,
    }])
    evidence = _make_reranked([_make_evidence_chunk(chunk_id, doc_id)])
    plan = _make_plan(k_rerank_in=5, k_evidence=5, max_per_doc_post_rerank=5)
    cfg = _make_packager_config()

    result = package_context(evidence, plan, {"ckb_test": conn}, cfg)

    assert result.trace.evidence_token_count == 100  # char-ratio fallback


def test_gap10_d_budget_cap_uses_stored_value(monkeypatch):
    """Budget enforcement uses stored token_estimate:
    chunk with stored=4000 (text 400 chars, char-ratio=100) consumes 4000 tokens,
    leaving less room than char-ratio would — evidenced by total >> char-ratio total.
    """
    from rag.query.packager import package_context

    conn = _make_packager_chunk_db([
        {
            "chunk_id": "chk_a_0000", "doc_id": "doc_a",
            "ckb_id": "ckb_test", "chunk_index": 0,
            "text_raw": "A" * 400, "token_estimate": 4000,
        },
        {
            "chunk_id": "chk_b_0000", "doc_id": "doc_b",
            "ckb_id": "ckb_test", "chunk_index": 0,
            "text_raw": "B" * 400, "token_estimate": 4000,
        },
    ])
    evidence = _make_reranked([
        _make_evidence_chunk("chk_a_0000", "doc_a", rank=1),
        _make_evidence_chunk("chk_b_0000", "doc_b", rank=2),
    ])
    plan = _make_plan(k_rerank_in=5, k_evidence=5, max_per_doc_post_rerank=5)
    cfg = _make_packager_config()

    result = package_context(evidence, plan, {"ckb_test": conn}, cfg)

    # Stored values (4000 + something) >> char-ratio would give (100 + 100 = 200)
    # If stored was ignored, total would be ~200; using stored gives ~4100
    char_ratio_total = (400 // 4) + (400 // 4)  # = 200
    assert result.trace.evidence_token_count > char_ratio_total


# ---------------------------------------------------------------------------
# GAP-11: metadata_denorm warns on missing doc
# ---------------------------------------------------------------------------

def _make_denorm_db(doc_specs=None):
    """In-memory SQLite with doc, source, chunk tables for denorm tests.

    doc_specs: list of dicts with source_id, doc_id (and optional fields).
    """
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE source (
            source_id TEXT PRIMARY KEY,
            url_final TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE doc (
            doc_id       TEXT PRIMARY KEY,
            source_id    TEXT NOT NULL,
            quality_score REAL,
            quality_tier  TEXT,
            version       INTEGER,
            title         TEXT,
            doc_type      TEXT,
            language      TEXT,
            published_at  TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id     TEXT PRIMARY KEY,
            doc_id       TEXT NOT NULL,
            metadata_json TEXT
        )
    """)
    for spec in (doc_specs or []):
        conn.execute(
            "INSERT INTO source (source_id, url_final) VALUES (?, ?)",
            (spec["source_id"], spec.get("url_final", "https://example.com")),
        )
        conn.execute(
            "INSERT INTO doc (doc_id, source_id, quality_score, quality_tier, version, "
            "title, doc_type, language, published_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (spec["doc_id"], spec["source_id"],
             spec.get("quality_score", 0.8), spec.get("quality_tier", "ok"),
             spec.get("version", 1), spec.get("title", "Test Doc"),
             spec.get("doc_type", "article"), spec.get("language", "en"),
             spec.get("published_at")),
        )
    conn.commit()
    return conn


def _make_chunk_record(chunk_id, doc_id):
    from rag.models.chunk import ChunkRecord
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        ckb_id="ckb_test",
        chunk_index=0,
        active=True,
        heading_path=[],
        chunk_type="paragraph",
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=None,
        end_offset=None,
        text_raw="text",
        text_norm="text",
        token_estimate=10,
    )


def test_gap11_a_all_docs_found_no_warning(caplog):
    """All chunk doc_ids have matching doc/source rows → no WARNING, metadata populated."""
    from rag.index.metadata_denorm import denormalize_metadata

    conn = _make_denorm_db([
        {"source_id": "src_1", "doc_id": "doc_1"},
        {"source_id": "src_2", "doc_id": "doc_2"},
    ])
    # Insert chunk rows so UPDATE works
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_1", "doc_1"))
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_2", "doc_2"))
    conn.commit()

    chunks = [_make_chunk_record("chk_1", "doc_1"), _make_chunk_record("chk_2", "doc_2")]

    with caplog.at_level("WARNING", logger="rag.index.metadata_denorm"):
        result = denormalize_metadata(conn, chunks)

    assert not any("not found" in r.message for r in caplog.records)
    # Metadata was populated for both
    assert result[0].metadata_json.get("doc_quality_score") is not None
    assert result[1].metadata_json.get("doc_quality_score") is not None


def test_gap11_b_one_doc_missing_warning_logged(caplog):
    """One doc_id has no matching row → WARNING logged with doc_id; other docs updated."""
    from rag.index.metadata_denorm import denormalize_metadata

    conn = _make_denorm_db([
        {"source_id": "src_1", "doc_id": "doc_1"},
        # doc_2 intentionally absent
    ])
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_1", "doc_1"))
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_2", "doc_2"))
    conn.commit()

    chunks = [_make_chunk_record("chk_1", "doc_1"), _make_chunk_record("chk_2", "doc_2")]

    with caplog.at_level("WARNING", logger="rag.index.metadata_denorm"):
        result = denormalize_metadata(conn, chunks)

    # Warning must mention the missing doc_id
    warning_texts = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert any("doc_2" in t for t in warning_texts), f"Expected doc_2 in warnings: {warning_texts}"

    # doc_1's chunk is still updated
    assert result[0].metadata_json.get("doc_quality_score") is not None
    # doc_2's chunk is NOT updated (partial metadata)
    assert result[1].metadata_json.get("doc_quality_score") is None


def test_gap11_c_all_docs_missing_warning_for_each(caplog):
    """All doc_ids missing → WARNING for each; 0 chunks updated; original list returned."""
    from rag.index.metadata_denorm import denormalize_metadata

    conn = _make_denorm_db([])  # no rows in doc/source
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_1", "doc_x"))
    conn.execute("INSERT INTO chunk (chunk_id, doc_id) VALUES (?, ?)", ("chk_2", "doc_y"))
    conn.commit()

    chunks = [_make_chunk_record("chk_1", "doc_x"), _make_chunk_record("chk_2", "doc_y")]

    with caplog.at_level("WARNING", logger="rag.index.metadata_denorm"):
        result = denormalize_metadata(conn, chunks)

    warning_texts = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert any("doc_x" in t for t in warning_texts)
    assert any("doc_y" in t for t in warning_texts)
    # No metadata updated
    assert result[0].metadata_json == {}
    assert result[1].metadata_json == {}
    assert len(result) == 2  # original list returned unmodified
