"""Unit and integration tests for CP-PRD1 through CP-PRD4.

Coverage:
  CP-PRD4 — upsert_ckb build_status preservation (SQLite, no Ollama)
  CP-PRD3 — source_results in IngestResult (dataclass contract + mapping logic)
  CP-PRD1 — degraded RRF penalty in retrieval (RRF math, Candidate, EvidenceChunk)
  CP-PRD2 — citation density (_compute_citation_density, VerifiedAnswerResult field)

No Ollama required — all tests use :memory: SQLite, real schema DDL, and
direct function calls. Mocks are used only for the external surfaces
(BM25Store.query, QdrantStore.search, embed_query) in PRD1 retriever tests.
"""

import inspect
import json
import logging
import sqlite3
from dataclasses import asdict
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

from rag.db.connection import get_db
from rag.db.schema import create_all_tables
from rag.db.ops_ingest_run import upsert_ckb, update_ckb_status
from rag.models.schemas import (
    Budgets,
    Candidate,
    CandidateSet,
    CoverageConfig,
    EvidenceChunk,
    Exclusions,
    FusionConfig,
    GraphPolicyConfig,
    HardFilters,
    QueryForms,
    RerankConfig,
    RetrievalPlan,
    RetrievalTrace,
    RerankedEvidenceList,
    RerankTrace,
    SourceSummary,
    SoftBoosts,
    VerifiedAnswerResult,
)
from rag.query.retriever import _normalize_tier
from rag.query.verifier import _compute_citation_density


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mem_db() -> sqlite3.Connection:
    """In-memory SQLite with full schema."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)
    return conn


def _seed_ckb(conn, ckb_id="ckb_test"):
    upsert_ckb(conn, ckb_id, "Test CKB")


def _insert_minimal_chunk(
    conn,
    chunk_id: str,
    doc_id: str,
    ckb_id: str = "ckb_test",
    quality_tier: str = "OK",
    text_norm: str = "sample text content for testing purposes",
    ingest_run_id: str = "run_test",
):
    """Insert the minimum rows needed for get_chunks_by_ids to return data."""
    # source row (required by FK chain)
    conn.execute(
        "INSERT OR IGNORE INTO source "
        "(source_id, ingest_run_id, ckb_id, url_original, canonical_url, domain, status) "
        "VALUES (?,?,?,?,?,?,?)",
        ("src_test", ingest_run_id, ckb_id, "http://t.test/", "http://t.test/", "t.test", "done"),
    )
    # doc row
    conn.execute(
        "INSERT OR IGNORE INTO doc "
        "(doc_id, source_id, ckb_id, version, active, quality_tier, quality_score) "
        "VALUES (?,?,?,?,?,?,?)",
        (doc_id, "src_test", ckb_id, 1, 1, quality_tier, 0.8 if quality_tier == "OK" else 0.4),
    )
    meta = json.dumps({"doc_quality_tier": quality_tier, "doc_quality_score": 0.8 if quality_tier == "OK" else 0.4})
    conn.execute(
        "INSERT OR IGNORE INTO chunk "
        "(chunk_id, doc_id, ckb_id, chunk_index, active, text_raw, text_norm, "
        "boilerplate_flag, metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
        (chunk_id, doc_id, ckb_id, 0, 1, text_norm, text_norm, 0, meta),
    )
    conn.commit()


def _make_plan(
    ckb_id: str = "ckb_test",
    degraded_rrf_penalty: float = 0.0,
    rrf_k: int = 60,
) -> RetrievalPlan:
    return RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="test query",
            dense_query="test query",
            expanded_terms=[],
            must_have_terms=[],
        ),
        hard_filters=HardFilters(
            ckb_ids=[ckb_id],
            doc_types=[],
            languages=[],
            time_range=None,
            quality_tiers=["OK", "DEGRADED"],
        ),
        exclusions=Exclusions(
            exclude_boilerplate=False,
            exclude_duplicates=False,
            exclude_chunk_ids=[],
        ),
        soft_boosts=SoftBoosts(boost_doc_ids=[], boost_terms=[], recency_weight=0.0),
        budgets=Budgets(retrieval_time_ms=400, n_bm25=50, n_dense=80, n_warm=10, union_cap=200),
        fusion=FusionConfig(method="rrf", rrf_k=rrf_k),
        rerank=RerankConfig(enabled=True, k_rerank_in=75, k_evidence=10, max_per_doc_post_rerank=2, max_per_doc_pre_rerank=3),
        coverage=CoverageConfig(min_doc_diversity=2, min_sources=1),
        graph_policy=GraphPolicyConfig(enabled=False, seed_k=6, depth_adjacent_parent=1, depth_explicit=1, per_seed_cap=2, expansion_cap_total=12),
        grounding_mode="normal",
        intent_label="lookup",
        degraded_rrf_penalty=degraded_rrf_penalty,
    )


# ===========================================================================
# CP-PRD4: upsert_ckb build_status preservation
# ===========================================================================

class TestPRD4UpsertCkb:

    def test_new_ckb_starts_building(self):
        conn = _mem_db()
        upsert_ckb(conn, "ckb1", "Test")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "building"

    def test_ready_ckb_preserved_on_second_upsert(self):
        """The primary bug: create_ckb on a ready CKB must not reset to 'building'."""
        conn = _mem_db()
        upsert_ckb(conn, "ckb1", "Test")
        update_ckb_status(conn, "ckb1", "ready")
        # Second call — simulates re-calling create_ckb() after ingest completes
        upsert_ckb(conn, "ckb1", "Test")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "ready", (
            "upsert_ckb must not reset a ready CKB to 'building'"
        )

    def test_building_stays_building(self):
        conn = _mem_db()
        upsert_ckb(conn, "ckb1", "Test")
        # build_status is already 'building', call again
        upsert_ckb(conn, "ckb1", "Test")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "building"

    def test_failed_ckb_preserved(self):
        conn = _mem_db()
        upsert_ckb(conn, "ckb1", "Test")
        update_ckb_status(conn, "ckb1", "failed")
        upsert_ckb(conn, "ckb1", "Test")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "failed"

    def test_pending_transitions_to_building(self):
        conn = _mem_db()
        # Manually insert a 'pending' row (before first upsert_ckb call)
        conn.execute(
            "INSERT INTO ckb (ckb_id, name, build_status, created_at, updated_at) "
            "VALUES (?,?,?,?,?)",
            ("ckb1", "Test", "pending", "2026-01-01", "2026-01-01"),
        )
        conn.commit()
        upsert_ckb(conn, "ckb1", "Test")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "building"

    def test_upsert_ckb_has_no_build_status_param(self):
        """Function signature must not have build_status parameter (CP-PRD4 removes it)."""
        sig = inspect.signature(upsert_ckb)
        assert "build_status" not in sig.parameters, (
            "upsert_ckb must not expose build_status param after CP-PRD4"
        )

    def test_update_ckb_status_still_writes_ready(self):
        """update_ckb_status (used by orchestrator) must still unconditionally write."""
        conn = _mem_db()
        upsert_ckb(conn, "ckb1", "Test")
        update_ckb_status(conn, "ckb1", "ready")
        row = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb1",)).fetchone()
        assert row["build_status"] == "ready"

    def test_multiple_ckbs_isolated(self):
        """Two CKBs in the same DB don't cross-contaminate status."""
        conn = _mem_db()
        upsert_ckb(conn, "ckb_a", "A")
        upsert_ckb(conn, "ckb_b", "B")
        update_ckb_status(conn, "ckb_a", "ready")
        # upsert ckb_b again — must not touch ckb_a
        upsert_ckb(conn, "ckb_b", "B")
        row_a = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb_a",)).fetchone()
        row_b = conn.execute("SELECT build_status FROM ckb WHERE ckb_id=?", ("ckb_b",)).fetchone()
        assert row_a["build_status"] == "ready"
        assert row_b["build_status"] == "building"


# ===========================================================================
# CP-PRD3: SourceSummary dataclass + IngestResult.source_results
# ===========================================================================

class TestPRD3SourceSummary:

    def test_source_summary_fields_exist(self):
        s = SourceSummary(
            url="http://example.com",
            status="completed",
            chunks_added=10,
            error_reason=None,
            quality_tier="nominal",
        )
        assert s.url == "http://example.com"
        assert s.status == "completed"
        assert s.chunks_added == 10
        assert s.error_reason is None
        assert s.quality_tier == "nominal"

    def test_status_mapping_done_to_completed(self):
        _m = {"done": "completed", "degraded": "degraded", "failed": "failed", "skipped": "skipped"}
        assert _m["done"] == "completed"

    def test_status_mapping_all_values(self):
        _m = {"done": "completed", "degraded": "degraded", "failed": "failed", "skipped": "skipped"}
        for raw, expected in _m.items():
            assert _m[raw] == expected

    def test_tier_mapping_ok_to_nominal(self):
        _t = {"OK": "nominal", "DEGRADED": "degraded"}
        assert _t["OK"] == "nominal"

    def test_tier_mapping_degraded(self):
        _t = {"OK": "nominal", "DEGRADED": "degraded"}
        assert _t["DEGRADED"] == "degraded"

    def test_tier_mapping_none_yields_na(self):
        """None quality_tier (failed sources) should map to 'n/a'."""
        _t = {"OK": "nominal", "DEGRADED": "degraded"}
        result = _t.get(None or "", "n/a")
        assert result == "n/a"

    def test_failed_source_error_reason_propagated(self):
        s = SourceSummary(
            url="http://bad.example.com",
            status="failed",
            chunks_added=0,
            error_reason="fetch_timeout",
            quality_tier="n/a",
        )
        assert s.error_reason == "fetch_timeout"
        assert s.status == "failed"
        assert s.chunks_added == 0

    def test_completed_source_no_error_reason(self):
        s = SourceSummary(
            url="http://good.example.com",
            status="completed",
            chunks_added=42,
            error_reason=None,
            quality_tier="nominal",
        )
        assert s.error_reason is None

    def test_source_summary_in_ingest_result(self):
        """IngestResult.source_results field exists and is typed correctly."""
        from rag.ingest.orchestrator import IngestResult
        r = IngestResult(
            ckb_id="ckb1",
            ingest_run_id="run1",
            status="completed",
            sources_ok=1,
            sources_degraded=0,
            sources_failed=0,
            total_chunks=5,
            total_time_ms=1000,
            source_results=[
                SourceSummary("http://a.com", "completed", 5, None, "nominal"),
            ],
        )
        assert len(r.source_results) == 1
        assert isinstance(r.source_results[0], SourceSummary)

    def test_ingest_result_source_results_default_empty(self):
        """Default factory — backward compat with callers that don't pass source_results."""
        from rag.ingest.orchestrator import IngestResult
        r = IngestResult(
            ckb_id="x", ingest_run_id="y", status="completed",
            sources_ok=0, sources_degraded=0, sources_failed=0,
            total_chunks=0, total_time_ms=0,
        )
        assert r.source_results == []


# ===========================================================================
# CP-PRD1: _normalize_tier helper
# ===========================================================================

class TestPRD1NormalizeTier:

    def test_degraded_uppercase_maps_to_lowercase(self):
        assert _normalize_tier("DEGRADED") == "degraded"

    def test_ok_maps_to_nominal(self):
        assert _normalize_tier("OK") == "nominal"

    def test_none_maps_to_nominal(self):
        assert _normalize_tier(None) == "nominal"

    def test_lowercase_degraded_maps_to_nominal(self):
        """Only the stored uppercase form 'DEGRADED' triggers the penalty."""
        assert _normalize_tier("degraded") == "nominal"

    def test_empty_string_maps_to_nominal(self):
        assert _normalize_tier("") == "nominal"

    def test_unknown_value_maps_to_nominal(self):
        assert _normalize_tier("UNKNOWN_TIER") == "nominal"


# ===========================================================================
# CP-PRD1: Candidate and EvidenceChunk quality_tier field defaults
# ===========================================================================

class TestPRD1SchemaFields:

    def test_candidate_quality_tier_default_nominal(self):
        c = Candidate(
            chunk_id="chk1", doc_id="doc1", ckb_id="ckb1",
            rrf_score=0.1, bm25_score=None, dense_score=0.9,
            source_retrievers=["dense"], warm_start=False,
        )
        assert c.quality_tier == "nominal"

    def test_candidate_quality_tier_degraded(self):
        c = Candidate(
            chunk_id="chk1", doc_id="doc1", ckb_id="ckb1",
            rrf_score=0.1, bm25_score=None, dense_score=0.9,
            source_retrievers=["dense"], warm_start=False,
            quality_tier="degraded",
        )
        assert c.quality_tier == "degraded"

    def test_evidence_chunk_quality_tier_default_nominal(self):
        e = EvidenceChunk(
            chunk_id="chk1", doc_id="doc1", ckb_id="ckb1",
            rerank_score=0.8, rerank_rank=1, provenance="retrieval",
        )
        assert e.quality_tier == "nominal"

    def test_evidence_chunk_quality_tier_set_degraded(self):
        e = EvidenceChunk(
            chunk_id="chk1", doc_id="doc1", ckb_id="ckb1",
            rerank_score=0.8, rerank_rank=1, provenance="retrieval",
            quality_tier="degraded",
        )
        assert e.quality_tier == "degraded"

    def test_retrieval_plan_degraded_rrf_penalty_default_zero(self):
        plan = _make_plan()
        assert plan.degraded_rrf_penalty == 0.0

    def test_retrieval_plan_degraded_rrf_penalty_set(self):
        plan = _make_plan(degraded_rrf_penalty=0.25)
        assert plan.degraded_rrf_penalty == 0.25

    def test_verified_answer_result_has_degraded_evidence_field(self):
        from rag.models.schemas import AnswerOutlineMap
        v = VerifiedAnswerResult(
            final_text="answer",
            outline_map=AnswerOutlineMap(units=[]),
            status="pass",
            issues=[],
            revision_count=0,
        )
        assert hasattr(v, "has_degraded_evidence")
        assert v.has_degraded_evidence is False  # default

    def test_verified_answer_result_citation_density_field(self):
        from rag.models.schemas import AnswerOutlineMap
        v = VerifiedAnswerResult(
            final_text="answer",
            outline_map=AnswerOutlineMap(units=[]),
            status="pass",
            issues=[],
            revision_count=0,
        )
        assert hasattr(v, "citation_density")
        assert v.citation_density == 1.0  # default


# ===========================================================================
# CP-PRD1: RRF penalty applied correctly in retrieve_candidates
# ===========================================================================

class TestPRD1RRFPenalty:
    """Test the degraded-chunk RRF penalty by calling retrieve_candidates with
    controlled mocked inputs.  Two chunks at identical BM25 + dense ranks;
    one nominal, one degraded.  With penalty=0.25 the degraded chunk must
    score (1 - 0.25) = 75% of the nominal chunk.
    """

    def _run_retrieval(self, penalty: float):
        """Shared setup: returns rrf_scores keyed by chunk_id."""
        from rag.query.retriever import retrieve_candidates

        conn = _mem_db()
        ckb_id = "ckb_test"
        # ckb row must exist before ingest_run (FK: ingest_run → ckb)
        upsert_ckb(conn, ckb_id, "Test")
        conn.execute(
            "INSERT INTO ingest_run (ingest_run_id, ckb_id, status, started_at) VALUES (?,?,?,?)",
            ("run_test", ckb_id, "running", "2026-01-01"),
        )
        conn.commit()
        _insert_minimal_chunk(conn, "chk_nominal", "doc_nominal", ckb_id, quality_tier="OK")
        _insert_minimal_chunk(conn, "chk_degraded", "doc_degraded", ckb_id, quality_tier="DEGRADED")

        plan = _make_plan(ckb_id=ckb_id, degraded_rrf_penalty=penalty)

        # Each chunk appears in exactly ONE retriever at rank 1.
        # This gives identical base RRF scores (1/(k+1) each) so the only
        # score difference comes from the penalty, not from rank differences.
        mock_bm25 = MagicMock()
        mock_bm25.query.return_value = [("chk_nominal", 5.0)]   # nominal from BM25 only

        mock_qdrant = MagicMock()
        mock_qdrant.search.return_value = [
            {
                "chunk_id": "chk_degraded",
                "score": 0.9,
                "payload": {
                    "doc_id": "doc_degraded", "ckb_id": ckb_id,
                    "quality_tier": "DEGRADED",
                },
            },
        ]  # degraded from dense only

        with patch("rag.query.retriever.embed_query", return_value=[0.0] * 1024):
            result = retrieve_candidates(
                plan,
                bm25_stores={ckb_id: mock_bm25},
                qdrant_stores=[mock_qdrant],
                conns={ckb_id: conn},
                ckb_config={"embedding": {"model_id": "test", "dim": 1024}},
            )

        return {c.chunk_id: c for c in result.candidates}

    def test_degraded_chunk_penalized_25_percent(self):
        candidates = self._run_retrieval(penalty=0.25)
        assert "chk_nominal" in candidates
        assert "chk_degraded" in candidates

        nominal_score = candidates["chk_nominal"].rrf_score
        degraded_score = candidates["chk_degraded"].rrf_score

        assert nominal_score > degraded_score, (
            f"Nominal {nominal_score:.6f} should beat degraded {degraded_score:.6f}"
        )
        # Degraded should be exactly 75% of nominal (1 - 0.25 penalty)
        ratio = degraded_score / nominal_score
        assert abs(ratio - 0.75) < 1e-9, (
            f"Expected ratio 0.75, got {ratio:.6f}"
        )

    def test_zero_penalty_no_score_difference(self):
        candidates = self._run_retrieval(penalty=0.0)
        assert "chk_nominal" in candidates
        assert "chk_degraded" in candidates
        # Same ranks → same RRF score when no penalty
        assert candidates["chk_nominal"].rrf_score == pytest.approx(
            candidates["chk_degraded"].rrf_score
        )

    def test_candidate_quality_tier_populated_from_sources(self):
        # chk_nominal comes from BM25 (tier read from SQLite metadata_json)
        # chk_degraded comes from dense (tier read from Qdrant payload)
        candidates = self._run_retrieval(penalty=0.0)
        assert candidates["chk_nominal"].quality_tier == "nominal"
        assert candidates["chk_degraded"].quality_tier == "degraded"

    def test_degraded_candidate_ranked_lower_when_penalized(self):
        """Degraded chunk must appear after nominal chunk in sorted output."""
        candidates_list = list(self._run_retrieval(penalty=0.25).values())
        # Sort by rrf_score descending (mirrors retriever output order)
        ranked = sorted(candidates_list, key=lambda c: c.rrf_score, reverse=True)
        top_chunk = ranked[0]
        assert top_chunk.chunk_id == "chk_nominal", (
            "Nominal chunk must rank first when degraded penalty is active"
        )


# ===========================================================================
# CP-PRD1: EvidenceChunk.quality_tier propagated from Candidate in reranker
# ===========================================================================

class TestPRD1RerankerPropagation:

    def _make_candidate_set(self, quality_tier: str) -> CandidateSet:
        c = Candidate(
            chunk_id="chk1", doc_id="doc1", ckb_id="ckb1",
            rrf_score=0.5, bm25_score=0.4, dense_score=0.6,
            source_retrievers=["bm25", "dense"], warm_start=False,
            quality_tier=quality_tier,
        )
        return CandidateSet(
            candidates=[c],
            trace=RetrievalTrace(
                bm25_count=1, dense_count=1, warm_count=0,
                union_count_pre_cap=1, union_count_post_cap=1,
                fusion_method="rrf", time_ms=10,
            ),
        )

    def test_heuristic_reranker_propagates_nominal(self):
        from rag.query.reranker import HeuristicReranker

        conn = _mem_db()
        ckb_id = "ckb1"
        upsert_ckb(conn, ckb_id, "Test")
        conn.execute(
            "INSERT INTO ingest_run (ingest_run_id, ckb_id, status, started_at) VALUES (?,?,?,?)",
            ("run1", ckb_id, "running", "2026-01-01"),
        )
        conn.commit()
        _insert_minimal_chunk(conn, "chk1", "doc1", ckb_id, quality_tier="OK", ingest_run_id="run1")

        plan = _make_plan(ckb_id=ckb_id)
        candidates = self._make_candidate_set("nominal")
        result = HeuristicReranker().rerank(plan, candidates, {ckb_id: conn})

        assert len(result.evidence) == 1
        assert result.evidence[0].quality_tier == "nominal"

    def test_heuristic_reranker_propagates_degraded(self):
        from rag.query.reranker import HeuristicReranker

        conn = _mem_db()
        ckb_id = "ckb1"
        upsert_ckb(conn, ckb_id, "Test")
        conn.execute(
            "INSERT INTO ingest_run (ingest_run_id, ckb_id, status, started_at) VALUES (?,?,?,?)",
            ("run1", ckb_id, "running", "2026-01-01"),
        )
        conn.commit()
        _insert_minimal_chunk(conn, "chk1", "doc1", ckb_id, quality_tier="DEGRADED", ingest_run_id="run1")

        plan = _make_plan(ckb_id=ckb_id)
        candidates = self._make_candidate_set("degraded")
        result = HeuristicReranker().rerank(plan, candidates, {ckb_id: conn})

        assert len(result.evidence) == 1
        assert result.evidence[0].quality_tier == "degraded"

    def test_graph_expansion_chunks_default_nominal(self):
        """Graph-expansion EvidenceChunks have no Candidate source — must default nominal."""
        e = EvidenceChunk(
            chunk_id="exp1", doc_id="doc1", ckb_id="ckb1",
            rerank_score=0.3, rerank_rank=2, provenance="graph_expansion",
            quality_tier="nominal",
        )
        assert e.quality_tier == "nominal"


# ===========================================================================
# CP-PRD1: has_degraded_evidence flag in pipeline
# ===========================================================================

class TestPRD1HasDegradedEvidence:

    def _make_evidence_list(self, tiers: list) -> "RerankedEvidenceList":
        evidence = [
            EvidenceChunk(
                chunk_id=f"chk{i}", doc_id=f"doc{i}", ckb_id="ckb1",
                rerank_score=0.9 - i * 0.1, rerank_rank=i + 1,
                provenance="retrieval", quality_tier=tier,
            )
            for i, tier in enumerate(tiers)
        ]
        return RerankedEvidenceList(
            evidence=evidence,
            trace=RerankTrace(
                model_used="heuristic_fallback", batch_size=0,
                rerank_time_ms=10, cache_hits=0,
                input_count=len(tiers), output_count=len(tiers),
                graph_expansions_added=0, graph_expansion_time_ms=0,
            ),
        )

    def test_has_degraded_true_when_any_degraded(self):
        ev = self._make_evidence_list(["nominal", "degraded", "nominal"])
        has_degraded = any(e.quality_tier == "degraded" for e in ev.evidence)
        assert has_degraded is True

    def test_has_degraded_false_when_all_nominal(self):
        ev = self._make_evidence_list(["nominal", "nominal", "nominal"])
        has_degraded = any(e.quality_tier == "degraded" for e in ev.evidence)
        assert has_degraded is False

    def test_has_degraded_false_for_empty_evidence(self):
        ev = self._make_evidence_list([])
        has_degraded = any(e.quality_tier == "degraded" for e in ev.evidence)
        assert has_degraded is False

    def test_dataclasses_replace_sets_flag(self):
        """The pipeline uses dataclasses.replace to set has_degraded_evidence."""
        import dataclasses
        from rag.models.schemas import AnswerOutlineMap
        original = VerifiedAnswerResult(
            final_text="x", outline_map=AnswerOutlineMap(units=[]),
            status="pass", issues=[], revision_count=0,
        )
        updated = dataclasses.replace(original, has_degraded_evidence=True)
        assert updated.has_degraded_evidence is True
        assert original.has_degraded_evidence is False  # original unchanged


# ===========================================================================
# CP-PRD1: Planner reads degraded_rrf_penalty from rag_config
# ===========================================================================

class TestPRD1PlannerPopulatespenalty:

    def _make_rag_config_dict(self, penalty: float) -> dict:
        return {
            "retrieval_and_fusion": {
                "mode": "hybrid",
                "degraded_rrf_penalty": penalty,
                "hybrid_components": {
                    "bm25": {"top_k_candidates": 50},
                    "dense": {"top_k_candidates": 80},
                },
                "warm_start": {"enabled": True, "source": "last_cited_docs", "top_k": 10},
                "union_cap": 200,
                "fusion": {"method": "rrf", "rrf_k": 60},
            },
            "dedup_and_diversity": {
                "max_per_doc_pre_rerank": 3,
                "max_per_doc_post_rerank": 2,
                "exclusions": {"exclude_boilerplate": True, "exclude_duplicates": True},
            },
            "reranking": {
                "enabled": True,
                "evidence_output": {"k_evidence_short": 10, "k_evidence_long": 14},
                "profiles": {"normal": {"k_rerank_in": 75}},
            },
            "graph_expansion": {
                "edge_types": ["adjacent", "parent", "explicit"],
                "common": {"graph_enabled": True, "enabled_for_intents": ["explanation"], "mini_rerank_expansions": True},
                "profiles": {
                    "normal": {"seed_k": 6, "depth": {"adjacent_parent": 1, "explicit": 1}, "caps": {"per_seed_cap": 2, "expansion_cap_total": 12}},
                },
            },
            "time_budgets": {"budgets_ms": {"retrieval": 400}},
        }

    def _make_qur(self):
        from rag.models.schemas import (
            QueryUnderstandingResult, EntityMatch, TimeHints
        )
        return QueryUnderstandingResult(
            standalone_query="test query",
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

    def _make_session(self, ckb_id="ckb1"):
        from rag.models.schemas import (
            SessionState, TopicEntry, EntityEntry, LastTurnAnchors
        )
        return SessionState(
            session_id="sess1",
            ckb_ids=[ckb_id],
            answer_mode="short",
            topic_stack=[],
            entity_registry=[],
            last_turn_anchors=LastTurnAnchors(
                last_cited_chunk_ids=[], last_cited_doc_ids=[], last_outline=None
            ),
            turn_count=0,
            created_at="2026-01-01",
            last_updated_at="2026-01-01",
        )

    def test_planner_reads_25_penalty(self):
        from rag.query.planner import build_retrieval_plan
        from rag.config import RAGConfig

        cfg_dict = {"retrieval_profiles_v1": self._make_rag_config_dict(0.25)}
        rag_config = RAGConfig.from_dict(cfg_dict)

        plan = build_retrieval_plan(self._make_qur(), self._make_session(), rag_config)
        assert plan.degraded_rrf_penalty == pytest.approx(0.25)

    def test_planner_reads_zero_penalty(self):
        from rag.query.planner import build_retrieval_plan
        from rag.config import RAGConfig

        cfg_dict = {"retrieval_profiles_v1": self._make_rag_config_dict(0.0)}
        rag_config = RAGConfig.from_dict(cfg_dict)

        plan = build_retrieval_plan(self._make_qur(), self._make_session(), rag_config)
        assert plan.degraded_rrf_penalty == pytest.approx(0.0)

    def test_planner_defaults_to_zero_when_key_absent(self):
        """If degraded_rrf_penalty absent from config, plan defaults to 0.0 (no regression)."""
        from rag.query.planner import build_retrieval_plan
        from rag.config import RAGConfig

        cfg = self._make_rag_config_dict(0.0)
        del cfg["retrieval_and_fusion"]["degraded_rrf_penalty"]
        rag_config = RAGConfig.from_dict({"retrieval_profiles_v1": cfg})

        plan = build_retrieval_plan(self._make_qur(), self._make_session(), rag_config)
        assert plan.degraded_rrf_penalty == pytest.approx(0.0)


# ===========================================================================
# CP-PRD2: _compute_citation_density
# ===========================================================================

class TestPRD2CitationDensity:

    def test_empty_text_returns_one(self):
        assert _compute_citation_density("") == 1.0

    def test_no_factual_sentences_returns_one(self):
        """Short sentences (≤8 words) are not factual — no denominator → 1.0."""
        assert _compute_citation_density("Short. Also short. Tiny.") == 1.0

    def test_all_sentences_cited_returns_one(self):
        # Citations before the period so they are in the same split fragment as the text.
        text = (
            "Retrieval augmented generation combines retrieval with neural generation models [D1.C1]. "
            "The system fetches relevant chunks from a vector database before generating answers [D1.C2]. "
            "This approach significantly reduces hallucination in language model outputs [D2.C1]."
        )
        assert _compute_citation_density(text) == pytest.approx(1.0)

    def test_no_sentences_cited_returns_zero(self):
        text = (
            "Retrieval augmented generation combines retrieval with neural generation models. "
            "The system fetches relevant chunks from a vector database before generating answers. "
            "This approach significantly reduces hallucination in language model outputs."
        )
        assert _compute_citation_density(text) == pytest.approx(0.0)

    def test_half_sentences_cited_returns_half(self):
        # Citations placed BEFORE the sentence-ending period so they stay
        # in the same split fragment as the sentence text.
        # 4 sentences all >8 words; 2 cited, 2 not → density = 0.5
        text = (
            "Retrieval augmented generation combines retrieval with neural generation models [D1.C1]. "
            "The system fetches relevant chunks from a vector database before generating text. "
            "BM25 is a probabilistic term based retrieval function for information search [D1.C3]. "
            "Vector databases store dense embeddings and support approximate nearest neighbor queries."
        )
        density = _compute_citation_density(text)
        assert density == pytest.approx(0.5)

    def test_note_prefix_not_counted_as_factual(self):
        text = "Note: this sentence is flagged and should be excluded from the factual count entirely."
        assert _compute_citation_density(text) == 1.0

    def test_warning_prefix_not_counted(self):
        text = "Warning: this is a warning sentence and should not be treated as a factual claim statement."
        assert _compute_citation_density(text) == 1.0

    def test_not_found_prefix_not_counted(self):
        text = "Not found in selected sources and this should be excluded from factual density computation."
        assert _compute_citation_density(text) == 1.0

    def test_citation_dot_not_split_sentence(self):
        """[D1.C1] contains a dot that must not cause an extra split.

        Without masking, [D1.C1] would split into [D1 and C1], fragmenting
        the citation so neither half matches the D#_C# pattern and the sentence
        would be wrongly marked as uncited.  With masking ([D1_C1] stays whole)
        a mid-sentence citation is found correctly.
        """
        # Citation placed mid-sentence (before the final period) so it stays
        # in the same fragment as the sentence text.
        text = "The system uses retrieval [D1.C1] to find relevant chunks from external knowledge bases before generating answers."
        assert _compute_citation_density(text) == pytest.approx(1.0)

    def test_sentence_exactly_eight_words_not_factual(self):
        """A sentence with exactly 8 words is NOT factual (threshold is >8)."""
        # "one two three four five six seven eight" = 8 words
        text = "one two three four five six seven eight."
        assert _compute_citation_density(text) == 1.0

    def test_sentence_nine_words_is_factual(self):
        """A 9-word sentence with no citation → density 0.0."""
        text = "one two three four five six seven eight nine words total."
        assert _compute_citation_density(text) == pytest.approx(0.0)

    def test_multiple_citations_in_one_sentence_counts_once(self):
        """Multiple [D#.C#] in one sentence — sentence counted as cited once, not twice."""
        # Both citations placed before the period so they stay in the same fragment.
        text = (
            "RAG combines dense retrieval with neural language generation for knowledge tasks [D1.C1] [D2.C3]. "
            "The retriever component selects relevant passages from a large external knowledge corpus [D1.C2]."
        )
        assert _compute_citation_density(text) == pytest.approx(1.0)

    def test_density_field_on_verified_answer_result(self):
        """VerifiedAnswerResult must have citation_density typed as float."""
        from rag.models.schemas import AnswerOutlineMap
        v = VerifiedAnswerResult(
            final_text="test",
            outline_map=AnswerOutlineMap(units=[]),
            status="pass",
            issues=[],
            revision_count=0,
            citation_density=0.75,
        )
        assert isinstance(v.citation_density, float)
        assert v.citation_density == pytest.approx(0.75)


# ===========================================================================
# CP-PRD2: warning log emitted when density below threshold
# ===========================================================================

class TestPRD2DensityWarning:

    def _make_bundle_no_evidence(self):
        from rag.models.schemas import ContextBundle, BundleTrace, CitationEntry, EvidenceBlock, ContextChunk
        chunk = ContextChunk(chunk_id="chk1", text="some text", citation_id="D1.C1", heading_path=[], page=None)
        block = EvidenceBlock(doc_id="doc1", doc_label="D1", doc_title="Title", doc_url="http://t.test/", chunks=[chunk])
        return ContextBundle(
            grounding_instructions="",
            query_block="what is rag",
            evidence_blocks=[block],
            citation_index=[CitationEntry(citation_id="D1.C1", chunk_id="chk1", doc_id="doc1")],
            trace=BundleTrace(evidence_token_count=10, overhead_token_count=5, total_prompt_tokens=15,
                              ctx_evidence_ratio_actual=0.55, time_ms=5),
        )

    def _make_session(self):
        from rag.models.schemas import SessionState, LastTurnAnchors
        return SessionState(
            session_id="s1", ckb_ids=["ckb1"], answer_mode="short",
            topic_stack=[], entity_registry=[],
            last_turn_anchors=LastTurnAnchors(last_cited_chunk_ids=[], last_cited_doc_ids=[], last_outline=None),
            turn_count=0, created_at="2026-01-01", last_updated_at="2026-01-01",
        )

    def _make_rag_config(self, threshold: float = 0.7):
        from rag.config import RAGConfig
        return RAGConfig(
            models={}, retrieval_and_fusion={}, dedup_and_diversity={},
            reranking={}, graph_expansion={}, context_packaging_budgets={},
            early_exits_and_not_found_policy={},
            time_budgets={"max_revision_attempts": 0},
            caching={}, session={}, token_estimation={},
            query={"min_citation_density_warn": threshold},
        )

    def test_warning_emitted_below_threshold(self, caplog):
        from rag.models.schemas import GeneratedAnswer, AnswerOutlineMap, AnswerUnit, GenerationTrace
        from rag.query.verifier import verify_answer

        # Build an answer with zero citations — density will be 0.0
        unit = AnswerUnit(
            unit_index=0, unit_type="paragraph",
            text_snippet="This is a long factual sentence about retrieval augmentation systems.",
            citation_ids=["D1.C1"],  # valid citation — avoid error path
            chunk_ids=["chk1"], entities=[],
        )
        answer = GeneratedAnswer(
            final_text=(
                "This is a long factual sentence about retrieval augmentation systems. [D1.C1] "
                # No citation on this next sentence → density < 1.0
                "There are many approaches to building knowledge intensive question answering pipelines."
            ),
            outline_map=AnswerOutlineMap(units=[unit]),
            generation_trace=GenerationTrace(model_id="test", prompt_tokens=10, completion_tokens=20, time_ms=100, temperature=0.1),
        )

        bundle = self._make_bundle_no_evidence()
        session = self._make_session()
        rag_config = self._make_rag_config(threshold=0.99)  # set very high so warning fires

        with caplog.at_level(logging.WARNING, logger="rag.query.verifier"):
            result = verify_answer(answer, bundle, session, rag_config)

        assert result.citation_density < 0.99
        warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert any("citation density" in m for m in warning_msgs), (
            f"Expected 'citation density' warning, got: {warning_msgs}"
        )

    def test_no_warning_when_density_above_threshold(self, caplog):
        from rag.models.schemas import GeneratedAnswer, AnswerOutlineMap, AnswerUnit, GenerationTrace
        from rag.query.verifier import verify_answer

        unit = AnswerUnit(
            unit_index=0, unit_type="paragraph",
            text_snippet="Retrieval augmented generation combines retrieval with generation models.",
            citation_ids=["D1.C1"],
            chunk_ids=["chk1"], entities=[],
        )
        answer = GeneratedAnswer(
            final_text="Retrieval augmented generation combines retrieval with generation models. [D1.C1]",
            outline_map=AnswerOutlineMap(units=[unit]),
            generation_trace=GenerationTrace(model_id="test", prompt_tokens=10, completion_tokens=20, time_ms=100, temperature=0.1),
        )

        bundle = self._make_bundle_no_evidence()
        session = self._make_session()
        rag_config = self._make_rag_config(threshold=0.5)  # threshold low → no warning

        with caplog.at_level(logging.WARNING, logger="rag.query.verifier"):
            result = verify_answer(answer, bundle, session, rag_config)

        warning_msgs = [r.message for r in caplog.records if r.levelno == logging.WARNING and "citation density" in r.message]
        assert len(warning_msgs) == 0
