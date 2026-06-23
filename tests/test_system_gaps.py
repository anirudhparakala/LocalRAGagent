"""System-level gap coverage tests.

Tests for GAP-02, GAP-03, GAP-04, GAP-05, GAP-06 which are fixed in code
but have no test coverage.  Also includes one strengthened GAP-07b chain test
(the existing test in test_cp15.py passes vacuously when Ollama is offline).

All tests run fully offline — no Ollama, no Qdrant server required.

Run: pytest tests/test_system_gaps.py -v
"""

import json
import sqlite3
import time
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

import rag.index.embedder as embedder_module
from rag.models.schemas import (
    AnswerOutlineMap,
    AnswerUnit,
    Budgets,
    Candidate,
    CandidateSet,
    CitationEntry,
    ContextBundle,
    ContextChunk,
    CoverageConfig,
    EvidenceBlock,
    EvidenceChunk,
    Exclusions,
    FusionConfig,
    GeneratedAnswer,
    GenerationTrace,
    GraphPolicyConfig,
    HardFilters,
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
    BundleTrace,
)
from rag.query.retriever import retrieve_candidates
from rag.query.verifier import verify_answer


# ===========================================================================
# Shared helpers
# ===========================================================================

def _make_plan(
    ckb_ids=None,
    k_rerank_in=10,
    k_evidence=5,
    max_per_doc_post_rerank=5,
    max_per_doc_pre_rerank=3,
    rrf_k=60,
):
    return RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="test query",
            dense_query="test query",
            expanded_terms=[],
            must_have_terms=[],
        ),
        hard_filters=HardFilters(
            ckb_ids=ckb_ids or [],
            doc_types=[],
            languages=[],
            time_range=None,
            quality_tiers=[],
        ),
        exclusions=Exclusions(
            exclude_boilerplate=False,
            exclude_duplicates=False,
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
        fusion=FusionConfig(method="rrf", rrf_k=rrf_k),
        rerank=RerankConfig(
            enabled=True,
            k_rerank_in=k_rerank_in,
            k_evidence=k_evidence,
            max_per_doc_post_rerank=max_per_doc_post_rerank,
            max_per_doc_pre_rerank=max_per_doc_pre_rerank,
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


def _make_chunk_db(chunk_specs):
    """In-memory SQLite with chunk table."""
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id TEXT PRIMARY KEY,
            doc_id   TEXT NOT NULL,
            ckb_id   TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text_norm   TEXT,
            text_raw    TEXT,
            active      INTEGER DEFAULT 1,
            metadata_json TEXT,
            heading_path_json TEXT,
            boilerplate_flag  INTEGER DEFAULT 0,
            duplicate_of_chunk_id TEXT
        )
    """)
    for spec in chunk_specs:
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                spec["chunk_id"],
                spec["doc_id"],
                spec["ckb_id"],
                spec.get("chunk_index", 0),
                spec.get("text_norm", f"text for {spec['chunk_id']}"),
            ),
        )
    conn.commit()
    return conn


class _FakeBM25Store:
    """Deterministic BM25Store mock returning preset results."""

    def __init__(self, results: List[Tuple[str, float]]):
        self._results = results

    def query(self, text: str, top_k: int = 50) -> List[Tuple[str, float]]:
        return self._results[:top_k]


class _FakeQdrantStore:
    """QdrantStore mock returning preset hits."""

    def __init__(self, hits=None):
        self._hits = hits or []

    def search(self, query_vector, limit=80, filters=None):
        return self._hits[:limit]


def _qdrant_hit(chunk_id, doc_id, ckb_id, score=0.5):
    return {
        "chunk_id": chunk_id,
        "score": score,
        "payload": {
            "doc_id": doc_id,
            "ckb_id": ckb_id,
        },
    }


# ===========================================================================
# GAP-02: Multi-CKB retrieval
# ===========================================================================

class TestGap02MultiCKBRetrieval:
    """GAP-02: retrieve_candidates must union BM25 across all CKBs and use
    MatchAny for Qdrant filtering.  Previously only ckb_ids[0] was queried."""

    def test_empty_ckb_ids_raises(self, monkeypatch):
        """Empty ckb_ids → ValueError before any retrieval attempt."""
        # No mocking needed — guard fires before touching BM25/Qdrant
        plan = _make_plan(ckb_ids=[])
        conn = _make_chunk_db([])
        with pytest.raises(ValueError, match="ckb_ids must not be empty"):
            retrieve_candidates(
                plan,
                bm25_stores={},
                qdrant_stores=[_FakeQdrantStore()],
                conns={"_": conn},
                ckb_config={"embedding": {"model_id": "test", "host": "http://localhost:11434",
                                           "query_keep_alive": "0"}},
            )

    def test_single_ckb_bm25_results_included(self, monkeypatch):
        """Single CKB: BM25 results from that CKB appear in candidates."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        conn = _make_chunk_db([
            {"chunk_id": "chk_a_0000", "doc_id": "doc_a", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([("chk_a_0000", 1.0)]),
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(ckb_ids=["ckb_1"])
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        chunk_ids = [c.chunk_id for c in result.candidates]
        assert "chk_a_0000" in chunk_ids

    def test_two_ckbs_bm25_union_both_appear(self, monkeypatch):
        """Two CKBs: chunks from both BM25 stores appear in fused candidates."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        conn = _make_chunk_db([
            {"chunk_id": "chk_ckb1_0000", "doc_id": "doc_ckb1", "ckb_id": "ckb_1"},
            {"chunk_id": "chk_ckb2_0000", "doc_id": "doc_ckb2", "ckb_id": "ckb_2"},
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([("chk_ckb1_0000", 0.9)]),
            "ckb_2": _FakeBM25Store([("chk_ckb2_0000", 0.8)]),
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(ckb_ids=["ckb_1", "ckb_2"])
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        chunk_ids = [c.chunk_id for c in result.candidates]
        assert "chk_ckb1_0000" in chunk_ids, "ckb_1 chunk must appear in union"
        assert "chk_ckb2_0000" in chunk_ids, "ckb_2 chunk must appear in union"

    def test_two_ckbs_bm25_dedup_keeps_higher_score(self, monkeypatch):
        """Same chunk_id appearing in both BM25 stores → highest score wins.

        When the same chunk_id is indexed in two CKB stores (e.g., shared docs),
        dedup must keep the highest score before RRF.
        """
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        # Same chunk_id in both stores with different scores
        conn = _make_chunk_db([
            {"chunk_id": "chk_shared_0000", "doc_id": "doc_shared", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([("chk_shared_0000", 0.4)]),
            "ckb_2": _FakeBM25Store([("chk_shared_0000", 0.9)]),  # higher score
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(ckb_ids=["ckb_1", "ckb_2"])
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        # Chunk must appear exactly once
        matching = [c for c in result.candidates if c.chunk_id == "chk_shared_0000"]
        assert len(matching) == 1, "Deduped chunk must appear exactly once"
        # BM25 score stored is the higher one (used in pre-rerank diversity sort)
        assert matching[0].bm25_score == 0.9, "Higher BM25 score (0.9) must be kept after dedup"

    def test_missing_ckb_in_bm25_stores_does_not_crash(self, monkeypatch):
        """ckb_id in plan.hard_filters with no matching bm25_stores entry → skip silently."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        conn = _make_chunk_db([
            {"chunk_id": "chk_ckb1_0000", "doc_id": "doc_1", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([("chk_ckb1_0000", 0.9)]),
            # ckb_2 intentionally absent — no BM25 index built yet
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(ckb_ids=["ckb_1", "ckb_2"])
        # Must not raise; ckb_2 BM25 contributions are just zero
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        assert result is not None


# ===========================================================================
# GAP-03: Verifier anti-laundering uses unit.text_snippet, not full answer
# ===========================================================================

class TestGap03AntiLaundering:
    """GAP-03: verify_answer must check overlap on each unit's text_snippet (first
    200 chars), NOT on the full answer text.  The old code used answer.final_text
    for every unit's overlap check, which always passed because the full answer
    shared vocabulary with every cited chunk."""

    def _make_session(self):
        return SessionState(
            session_id="sess_test",
            ckb_ids=["ckb_1"],
            answer_mode="short",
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

    def _make_rag_config(self, max_revisions=0):
        return SimpleNamespace(
            time_budgets={"max_revision_attempts": max_revisions},
            models={"generation": {"model_id": "qwen", "decoding": {}, "timeouts": {}}},
            token_estimation={"chars_per_token": 4},
            context_packaging_budgets={"ratios": {
                "ctx_output_reserve_ratio": 0.25,
                "ctx_safety_buffer_ratio": 0.10,
            }},
        )

    def _make_bundle_with_evidence(self, citation_id, chunk_text):
        """Build a minimal ContextBundle with one citation and known chunk text."""
        context_chunk = ContextChunk(
            chunk_id="chk_test_0000",
            text=chunk_text,
            citation_id=citation_id,
            heading_path=[],
            truncated=False,
            page=None,
        )
        block = EvidenceBlock(
            doc_id="doc_test",
            doc_label="D1",
            doc_title="Test Doc",
            doc_url="https://example.com",
            chunks=[context_chunk],
        )
        citation_entry = CitationEntry(
            citation_id=citation_id,
            chunk_id="chk_test_0000",
            doc_id="doc_test",
        )
        return ContextBundle(
            grounding_instructions="Be factual.",
            query_block="What is the topic?",
            evidence_blocks=[block],
            citation_index=[citation_entry],
            trace=BundleTrace(
                evidence_token_count=50,
                overhead_token_count=10,
                total_prompt_tokens=60,
                ctx_evidence_ratio_actual=0.55,
                time_ms=5,
            ),
        )

    def _make_answer_with_unit(self, final_text, unit_text_snippet, citation_id):
        unit = AnswerUnit(
            unit_index=0,
            unit_type="bullet",
            text_snippet=unit_text_snippet,
            citation_ids=[citation_id],
            chunk_ids=["chk_test_0000"],
            entities=[],
        )
        return GeneratedAnswer(
            final_text=final_text,
            outline_map=AnswerOutlineMap(units=[unit]),
            generation_trace=GenerationTrace(
                model_id="test",
                prompt_tokens=50,
                completion_tokens=20,
                time_ms=100,
                temperature=0.1,
            ),
        )

    def test_unit_snippet_no_overlap_with_cited_chunk_raises_issue(self):
        """Unit text_snippet has zero shared tokens with cited chunk → low_overlap issue."""
        chunk_evidence_text = "Python is a programming language with clear syntax"
        # Unit snippet talks about completely unrelated topic
        unit_snippet = "xyzzy quux frobnicate wibble zap"
        # Full answer still has some words from chunk (Python, language)
        full_answer_text = "xyzzy quux frobnicate [D1.C1]. Python language is used."

        bundle = self._make_bundle_with_evidence("D1.C1", chunk_evidence_text)
        answer = self._make_answer_with_unit(full_answer_text, unit_snippet, "D1.C1")
        result = verify_answer(answer, bundle, self._make_session(), self._make_rag_config())

        issue_types = [i.issue_type for i in result.issues]
        assert "low_overlap" in issue_types, (
            "Unit snippet has zero overlap with cited chunk; low_overlap issue must be raised"
        )

    def test_unit_snippet_matches_cited_chunk_no_issue(self):
        """Unit text_snippet shares tokens with cited chunk → no low_overlap issue."""
        chunk_evidence_text = "Python is a programming language with clean syntax and readability"
        unit_snippet = "Python programming language clean syntax [D1.C1]"
        full_answer_text = unit_snippet

        bundle = self._make_bundle_with_evidence("D1.C1", chunk_evidence_text)
        answer = self._make_answer_with_unit(full_answer_text, unit_snippet, "D1.C1")
        result = verify_answer(answer, bundle, self._make_session(), self._make_rag_config())

        issue_types = [i.issue_type for i in result.issues]
        assert "low_overlap" not in issue_types

    def test_empty_unit_snippet_skips_check_no_issue(self):
        """Empty text_snippet → overlap check is skipped; no low_overlap raised."""
        chunk_evidence_text = "database normalization reduces redundancy"
        unit_snippet = ""  # empty
        full_answer_text = "xyzzy quux [D1.C1]"

        bundle = self._make_bundle_with_evidence("D1.C1", chunk_evidence_text)
        answer = self._make_answer_with_unit(full_answer_text, unit_snippet, "D1.C1")
        result = verify_answer(answer, bundle, self._make_session(), self._make_rag_config())

        issue_types = [i.issue_type for i in result.issues]
        assert "low_overlap" not in issue_types

    def test_full_text_matches_but_unit_snippet_does_not_issue_raised(self):
        """Critical case: full answer text shares vocabulary with cited evidence,
        but the specific unit's snippet does NOT.  The old code (using full answer text)
        would miss this.  The fixed code (using unit.text_snippet) catches it."""
        chunk_evidence_text = "transformer architecture uses attention mechanism neural networks"
        # Full answer includes 'transformer' and 'attention' from a different bullet,
        # but THIS unit's snippet is about a completely different topic.
        unit_snippet = "quantum computing superposition qubits"
        full_answer_text = (
            "- transformer attention mechanism [D1.C1].\n"
            f"- {unit_snippet} [D1.C1].\n"
        )

        bundle = self._make_bundle_with_evidence("D1.C1", chunk_evidence_text)
        answer = self._make_answer_with_unit(full_answer_text, unit_snippet, "D1.C1")
        result = verify_answer(answer, bundle, self._make_session(), self._make_rag_config())

        # The unit "quantum computing superposition qubits" shares NO tokens with
        # the cited chunk about "transformer attention mechanism".
        # Old code: would NOT raise (full text has 'transformer', 'attention').
        # New code: raises because unit_snippet has 0 shared tokens.
        issue_types = [i.issue_type for i in result.issues]
        assert "low_overlap" in issue_types, (
            "Unit snippet about quantum computing has zero overlap with transformer evidence; "
            "bug would be: old code uses full_text which DOES share tokens, silently passing"
        )


# ===========================================================================
# GAP-04: Config-driven pre-rerank diversity cap
# ===========================================================================

class TestGap04PreRerankDiversityCap:
    """GAP-04: max_per_doc_pre_rerank must come from config (via planner → RerankConfig),
    not be hardcoded as 3.  If config sets it to 1, at most 1 chunk per doc should
    survive into the RRF union."""

    def test_planner_reads_max_per_doc_pre_rerank_from_config(self):
        """Planner sets max_per_doc_pre_rerank on RerankConfig from dedup_and_diversity config."""
        from rag.query.planner import build_retrieval_plan
        from rag.query.understanding import understand_query

        session = SessionState(
            session_id="sess_test",
            ckb_ids=["ckb_1"],
            answer_mode="short",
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
        qur = QueryUnderstandingResult(
            standalone_query="test",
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

        # Config with custom pre-rerank cap of 1
        rag_config = SimpleNamespace(**{
            "retrieval_and_fusion": {
                "hybrid_components": {"bm25": {"top_k_candidates": 50}, "dense": {"top_k_candidates": 80}},
                "warm_start": {"enabled": False, "top_k": 10},
                "union_cap": 200,
                "fusion": {"method": "rrf", "rrf_k": 60},
            },
            "dedup_and_diversity": {
                "max_per_doc_pre_rerank": 1,   # ← custom value
                "max_per_doc_post_rerank": 2,
            },
            "reranking": {
                "enabled": True,
                "evidence_output": {"k_evidence_short": 10, "k_evidence_long": 14},
                "profiles": {"normal": {"k_rerank_in": 75}, "deep": {"k_rerank_in": 100}},
            },
            "graph_expansion": {
                "common": {"graph_enabled": True},
                "profiles": {
                    "normal": {
                        "seed_k": 6,
                        "depth": {"adjacent_parent": 1, "explicit": 1},
                        "caps": {"per_seed_cap": 2, "expansion_cap_total": 12},
                    }
                },
            },
            "time_budgets": {
                "budgets_ms": {
                    "retrieval": 400,
                    "rerank": {"normal": 1200, "deep": 1800},
                }
            },
            "session": {"max_topic_stack": 5},
        })

        plan = build_retrieval_plan(qur, session, rag_config)
        assert plan.rerank.max_per_doc_pre_rerank == 1, (
            "Planner must read max_per_doc_pre_rerank=1 from config into RerankConfig"
        )

    def test_retriever_enforces_pre_rerank_cap_1(self, monkeypatch):
        """max_per_doc_pre_rerank=1 → at most 1 chunk per doc survives into RRF union."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        # 4 chunks from same doc
        conn = _make_chunk_db([
            {"chunk_id": f"chk_samedoc_{i:04d}", "doc_id": "doc_A", "ckb_id": "ckb_1",
             "chunk_index": i}
            for i in range(4)
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([
                (f"chk_samedoc_{i:04d}", float(4 - i)) for i in range(4)
            ]),
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(
            ckb_ids=["ckb_1"],
            max_per_doc_pre_rerank=1,  # ← strict cap
            k_evidence=10,
        )
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        doc_a_chunks = [c for c in result.candidates if c.doc_id == "doc_A"]
        assert len(doc_a_chunks) <= 1, (
            f"max_per_doc_pre_rerank=1 must allow at most 1 chunk from doc_A; "
            f"got {len(doc_a_chunks)}"
        )

    def test_retriever_default_pre_rerank_cap_3(self, monkeypatch):
        """Default max_per_doc_pre_rerank=3 → up to 3 chunks per doc allowed."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        conn = _make_chunk_db([
            {"chunk_id": f"chk_samedoc_{i:04d}", "doc_id": "doc_A", "ckb_id": "ckb_1",
             "chunk_index": i}
            for i in range(5)
        ])
        bm25_stores = {
            "ckb_1": _FakeBM25Store([
                (f"chk_samedoc_{i:04d}", float(5 - i)) for i in range(5)
            ]),
        }
        qdrant_store = _FakeQdrantStore()
        plan = _make_plan(
            ckb_ids=["ckb_1"],
            max_per_doc_pre_rerank=3,  # default
            k_evidence=10,
        )
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        doc_a_chunks = [c for c in result.candidates if c.doc_id == "doc_A"]
        assert len(doc_a_chunks) <= 3
        assert len(doc_a_chunks) >= 1, "Some chunks from doc_A must be present"


# ===========================================================================
# GAP-05: RRF score correctness (dict-based O(1) lookup regression)
# ===========================================================================

class TestGap05RRFScoreCorrectness:
    """GAP-05: The retriever was changed from O(n²) list.index() to O(1) dict lookup.
    These tests verify that the RRF scores produced by the dict-based implementation
    are mathematically correct and that no regression was introduced."""

    def test_rrf_score_bm25_and_dense_formula(self, monkeypatch):
        """Chunk appearing at BM25 rank 1 and dense rank 1:
        RRF = 1/(k+1) + 1/(k+1) where k=60 → 2/(61) ≈ 0.03279."""
        k = 60
        expected_rrf = 1.0 / (k + 1) + 1.0 / (k + 1)

        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        chunk_id = "chk_both_0000"
        conn = _make_chunk_db([
            {"chunk_id": chunk_id, "doc_id": "doc_0", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {"ckb_1": _FakeBM25Store([(chunk_id, 1.0)])}  # rank 1
        qdrant_store = _FakeQdrantStore([
            _qdrant_hit(chunk_id, "doc_0", "ckb_1", score=1.0)  # rank 1
        ])
        plan = _make_plan(ckb_ids=["ckb_1"], rrf_k=k)
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        matches = [c for c in result.candidates if c.chunk_id == chunk_id]
        assert len(matches) == 1
        assert abs(matches[0].rrf_score - expected_rrf) < 1e-9, (
            f"Expected RRF {expected_rrf:.6f}, got {matches[0].rrf_score:.6f}"
        )

    def test_rrf_score_bm25_only_formula(self, monkeypatch):
        """Chunk in BM25 at rank 2 but absent from dense: RRF = 1/(k+2)."""
        k = 60
        expected_rrf = 1.0 / (k + 2)  # rank 2 in BM25, not in dense

        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        chunk_a = "chk_bm25top_0000"  # rank 1 in BM25 (decoy)
        chunk_b = "chk_bm25only_0001"  # rank 2 in BM25, not in dense
        conn = _make_chunk_db([
            {"chunk_id": chunk_a, "doc_id": "doc_0", "ckb_id": "ckb_1"},
            {"chunk_id": chunk_b, "doc_id": "doc_1", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {"ckb_1": _FakeBM25Store([
            (chunk_a, 1.0),  # rank 1
            (chunk_b, 0.9),  # rank 2
        ])}
        # Dense does NOT return chunk_b
        qdrant_store = _FakeQdrantStore([
            _qdrant_hit(chunk_a, "doc_0", "ckb_1", score=0.8)
        ])
        plan = _make_plan(ckb_ids=["ckb_1"], rrf_k=k)
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        b_candidates = [c for c in result.candidates if c.chunk_id == chunk_b]
        assert len(b_candidates) == 1
        assert abs(b_candidates[0].rrf_score - expected_rrf) < 1e-9, (
            f"BM25-only chunk at rank 2: expected {expected_rrf:.6f}, "
            f"got {b_candidates[0].rrf_score:.6f}"
        )

    def test_rrf_rank_ordering_descending(self, monkeypatch):
        """Candidates are returned sorted by RRF score descending (highest first)."""
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        # chunk_a: BM25 rank 1 + dense rank 1 → highest RRF
        # chunk_b: BM25 rank 2 → lower RRF
        # chunk_c: dense rank 2 → lower RRF
        conn = _make_chunk_db([
            {"chunk_id": "chk_a", "doc_id": "doc_0", "ckb_id": "ckb_1"},
            {"chunk_id": "chk_b", "doc_id": "doc_1", "ckb_id": "ckb_1"},
            {"chunk_id": "chk_c", "doc_id": "doc_2", "ckb_id": "ckb_1"},
        ])
        bm25_stores = {"ckb_1": _FakeBM25Store([
            ("chk_a", 1.0),  # rank 1
            ("chk_b", 0.8),  # rank 2
        ])}
        qdrant_store = _FakeQdrantStore([
            _qdrant_hit("chk_a", "doc_0", "ckb_1", score=1.0),  # rank 1
            _qdrant_hit("chk_c", "doc_2", "ckb_1", score=0.8),  # rank 2
        ])
        plan = _make_plan(ckb_ids=["ckb_1"])
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        rrf_scores = [c.rrf_score for c in result.candidates]
        assert rrf_scores == sorted(rrf_scores, reverse=True), (
            "Candidates must be sorted by RRF score descending"
        )
        # chunk_a must be first (both BM25 rank 1 and dense rank 1)
        assert result.candidates[0].chunk_id == "chk_a"

    def test_rrf_200_candidates_completes_quickly(self, monkeypatch):
        """Performance regression: 200 candidates completes under 50ms (was O(n²))."""
        n = 200
        monkeypatch.setattr(
            "rag.query.retriever.embed_query",
            lambda text, config: [0.1] * 4,
        )
        chunk_specs = [
            {"chunk_id": f"chk_{i:04d}", "doc_id": f"doc_{i}", "ckb_id": "ckb_1",
             "chunk_index": 0}
            for i in range(n)
        ]
        conn = _make_chunk_db(chunk_specs)
        bm25_stores = {
            "ckb_1": _FakeBM25Store([(s["chunk_id"], float(n - i)) for i, s in enumerate(chunk_specs)]),
        }
        qdrant_hits = [
            _qdrant_hit(s["chunk_id"], s["doc_id"], "ckb_1", score=float(n - i) / n)
            for i, s in enumerate(chunk_specs)
        ]
        qdrant_store = _FakeQdrantStore(qdrant_hits)
        plan = _make_plan(ckb_ids=["ckb_1"])
        start = time.time()
        result = retrieve_candidates(plan, bm25_stores, [qdrant_store], {"ckb_1": conn, "ckb_2": conn}, {})
        elapsed_ms = (time.time() - start) * 1000
        assert len(result.candidates) > 0
        assert elapsed_ms < 50, (
            f"RRF computation took {elapsed_ms:.1f}ms for 200 candidates; "
            "expected < 50ms (dict-based O(1) lookup)"
        )


# ===========================================================================
# GAP-06: embed_query uses module-level _QUERY_CLIENT
# ===========================================================================

class TestGap06EmbedQueryClientReuse:
    """GAP-06: embed_query must use the module-level _QUERY_CLIENT singleton,
    not create a new httpx.Client per call.  Connection overhead on localhost
    is ~1-2ms per call; the singleton eliminates this."""

    def test_query_client_is_module_level_singleton(self):
        """_QUERY_CLIENT is defined at module level, not None."""
        import rag.index.embedder as em
        assert hasattr(em, "_QUERY_CLIENT"), "_QUERY_CLIENT must be a module-level attribute"
        assert em._QUERY_CLIENT is not None, "_QUERY_CLIENT must be initialized at import time"

    def test_embed_query_uses_module_client(self, monkeypatch):
        """embed_query calls _QUERY_CLIENT.post(), not a fresh httpx.Client."""
        calls = {"n": 0}

        class _TrackingClient:
            def post(self, url, json=None, **kwargs):
                calls["n"] += 1
                # Return a minimal valid response
                resp = MagicMock()
                resp.raise_for_status = lambda: None
                resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
                return resp

            def __enter__(self): return self
            def __exit__(self, *args): pass

        tracking_client = _TrackingClient()
        monkeypatch.setattr(embedder_module, "_QUERY_CLIENT", tracking_client)

        # Also mock _wait_for_embed_eviction to avoid Ollama call
        monkeypatch.setattr(
            "rag.index.embedder._wait_for_embed_eviction",
            lambda model_id, host: None,
        )

        config = {"embedding": {
            "model_id": "test-model",
            "host": "http://localhost:11434",
            "query_keep_alive": "0",
        }}
        embedder_module.embed_query("hello world", config)
        embedder_module.embed_query("second call", config)

        assert calls["n"] == 2, (
            f"_QUERY_CLIENT.post must be called for each embed_query call; got {calls['n']}"
        )

    def test_module_client_reused_not_recreated(self, monkeypatch):
        """The same client object is used for two consecutive embed_query calls.

        If embed_query created a new client each time, the second call would use
        a different object identity.  The singleton means both calls go through
        the exact same client instance.
        """
        seen_ids = []

        class _IdTrackingClient:
            def post(self, url, json=None, **kwargs):
                seen_ids.append(id(self))
                resp = MagicMock()
                resp.raise_for_status = lambda: None
                resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
                return resp

            def __enter__(self): return self
            def __exit__(self, *args): pass

        client_instance = _IdTrackingClient()
        monkeypatch.setattr(embedder_module, "_QUERY_CLIENT", client_instance)
        monkeypatch.setattr(
            "rag.index.embedder._wait_for_embed_eviction",
            lambda model_id, host: None,
        )

        config = {"embedding": {
            "model_id": "test-model",
            "host": "http://localhost:11434",
            "query_keep_alive": "0",
        }}
        embedder_module.embed_query("first", config)
        embedder_module.embed_query("second", config)

        assert len(seen_ids) == 2
        assert seen_ids[0] == seen_ids[1], (
            "Both embed_query calls must use the exact same client object (singleton); "
            "different object IDs indicate a new client is created per call (the bug)"
        )


# ===========================================================================
# GAP-07b: Strengthened chain test — generator called with mock Ollama
# ===========================================================================

class TestGap07bChainNotFoundFalseWithMockOllama:
    """GAP-07b: The existing test_chain_not_found_false passes vacuously when
    Ollama is unreachable (GenerationError is caught and the test passes).  This
    test uses httpx.MockTransport to guarantee the generator IS called with a
    deterministic mock, independently of Ollama availability."""

    def test_not_found_false_generator_called_with_mock_ollama(self, monkeypatch):
        """is_not_found=False → generator must reach Ollama; confirmed via mock transport.

        Uses the same mock infrastructure as test_gap09_a/b/c so we can
        verify the generator was called AND returned a non-sentinel response.
        """
        import rag.query.generator as gen_module
        import httpx as _real_httpx

        class _MockResp:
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
            def __enter__(self): return self._resp
            def __exit__(self, *args): pass

        stream_calls = {"n": 0}

        class _MockClient:
            def __enter__(self): return self
            def __exit__(self, *args): pass

            def stream(self, *args, **kwargs):
                stream_calls["n"] += 1
                ok_lines = [
                    '{"response":"answer text ","done":false}',
                    '{"response":"here","done":true,"prompt_eval_count":5,"eval_count":3}',
                ]
                return _MockStreamCtx(_MockResp(200, ok_lines))

        fake_httpx = SimpleNamespace(
            Client=lambda **kwargs: _MockClient(),
            Timeout=_real_httpx.Timeout,
            HTTPError=_real_httpx.HTTPError,
            HTTPStatusError=_real_httpx.HTTPStatusError,
        )
        monkeypatch.setattr(gen_module, "httpx", fake_httpx)
        monkeypatch.setattr(gen_module, "_RETRY_SLEEP_S", 0)

        # Rerank → not-found → generate chain
        from rag.query.reranker import rerank
        import rag.query.reranker as reranker_module
        from rag.query.not_found import evaluate_not_found
        from rag.models.schemas import (
            Candidate, CandidateSet, RetrievalTrace, EntityMatch
        )

        monkeypatch.setattr(reranker_module, "_CE_MODEL", reranker_module._UNLOADED)
        candidates = [
            Candidate(
                chunk_id=f"chk_doc{i}_{i:04d}", doc_id=f"doc_{i}", ckb_id="ckb_test",
                rrf_score=float(5 - i) / 5, bm25_score=0.5, dense_score=0.5,
                source_retrievers=["bm25", "dense"], warm_start=False,
            )
            for i in range(5)
        ]
        conn = _make_chunk_db([
            {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "ckb_id": c.ckb_id,
             "chunk_index": i}
            for i, c in enumerate(candidates)
        ])
        plan = _make_plan(k_rerank_in=10, k_evidence=5, max_per_doc_post_rerank=5)

        monkeypatch.setattr(
            "sentence_transformers.CrossEncoder.predict",
            lambda self, pairs, **kwargs: [5.0 - i for i in range(len(pairs))],
        )

        candidate_set = CandidateSet(
            candidates=candidates,
            trace=RetrievalTrace(
                bm25_count=5, dense_count=5, warm_count=0,
                union_count_pre_cap=5, union_count_post_cap=5,
                fusion_method="rrf", time_ms=0,
            ),
        )
        evidence_list = rerank(plan, candidate_set, {"ckb_test": conn})

        not_found_config = {
            "not_found_policy": {
                "signal_definitions": {
                    "low_doc_diversity_in_top_evidence":            {"threshold": 0.15},
                    "low_entity_overlap_query_vs_evidence":         {"threshold": 0.20},
                    "weak_lexical_anchoring_bm25_low_contribution": {"threshold": 0.10},
                    "flat_rerank_confidence_top_not_separable":     {"threshold": 0.05},
                }
            }
        }
        qur = QueryUnderstandingResult(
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
        decision = evaluate_not_found(evidence_list, qur, not_found_config)
        assert decision.is_not_found is False, (
            "Distinct docs + BM25 + wide scores must NOT fire not-found gate"
        )

        bundle = ContextBundle(
            grounding_instructions="Be factual.",
            query_block="test query",
            evidence_blocks=[],
            citation_index=[],
            trace=BundleTrace(
                evidence_token_count=0, overhead_token_count=0,
                total_prompt_tokens=0, ctx_evidence_ratio_actual=0.0, time_ms=0,
            ),
        )
        session = SessionState(
            session_id="sess_test", ckb_ids=["ckb_test"], answer_mode="short",
            topic_stack=[], entity_registry=[],
            last_turn_anchors=LastTurnAnchors(
                last_cited_chunk_ids=[], last_cited_doc_ids=[], last_outline=None,
            ),
            turn_count=1,
            created_at="2026-01-01T00:00:00",
            last_updated_at="2026-01-01T00:00:00",
        )
        rag_config = SimpleNamespace(
            models={"generation": {
                "model_id": "qwen2.5:14b-instruct",
                "host": "http://localhost:11434",
                "decoding": {"temperature": 0.1, "top_p": 0.9, "repeat_penalty": 1.1,
                             "max_tokens_short": 1024, "max_tokens_long": 3072},
                "timeouts": {"connect_s": 10.0, "read_s": 30.0},
                "context_window": 8192,
                "keep_alive": "10m",
            }},
            token_estimation={"chars_per_token": 4},
            context_packaging_budgets={"ratios": {
                "ctx_output_reserve_ratio": 0.25,
                "ctx_safety_buffer_ratio": 0.10,
            }},
            time_budgets={"max_revision_attempts": 0},
        )

        answer, outline = gen_module.generate_answer(
            bundle, session, rag_config, not_found_decision=decision
        )

        # Verify Ollama was actually called (stream_calls > 0)
        assert stream_calls["n"] >= 1, (
            "Generator must call Ollama when is_not_found=False; "
            "stream_calls=0 means short-circuit was incorrectly taken"
        )
        # Verify response is NOT the not-found sentinel
        assert answer.final_text != "Not found in selected sources"
        assert answer.final_text == "answer text here"
