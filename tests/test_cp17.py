"""CP-17 tests: Graph expansion (post-rerank) + warm-start.

Coverage matrix:
  Graph expander (expand_graph):
    (a) Provenance and seed link — adjacent neighbor found with correct graph_seed_chunk_id
    (b) text_norm populated after batch fetch — no None values in returned candidates
    (c) per_seed_cap enforced — no seed contributes more than per_seed_cap neighbors
    (d) expansion_cap_total enforced — total results <= expansion_cap_total
    (e) Cross-doc explicit edge included when in allowlist
    (f) Seed chunks not re-added as expansion candidates
    (g) mini_rerank=True: sorted by mini_rerank_score descending, score > 0
    (h) mini_rerank=False: score = 0.0 for all, sorted by edge_type then chunk_id
    (i) DB miss for a neighbor: that candidate silently removed
    (j) Empty seeds list: returns []
    (k) No edges in DB: returns []
    (l) Duplicate neighbor reachable from two seeds: only first occurrence kept

  Reranker graph merge (HeuristicReranker):
    (m) graph_expansions_added >= 1 in trace when graph enabled and edges exist
    (n) Expansion chunks have provenance="graph_expansion", rrf_score=0.0, source_retrievers=[]
    (o) Merged list sorted by rerank_score descending; rerank_rank 1-based sequential
    (p) graph_policy.enabled=False: no expansions, graph_expansions_added=0
    (q) Per-doc cap respected in merge: expansion chunk skipped if doc already at cap
    (r) Already-in-evidence chunk not re-added by expansion

  Warm-start retriever:
    (s) warm_count >= 1 when boost_doc_ids non-empty
    (t) Warm-only chunk has warm_start=True and "warm" in source_retrievers
    (u) Warm-only chunk has rrf_score > 0
    (v) boost_doc_ids=[] (first turn): warm_candidates empty, warm_count=0
    (w) Chunk appearing in BM25 + warm accumulates both RRF contributions

  Planner intent gate:
    (x) intent_label="evidence" → graph_policy.enabled=False
    (y) intent_label="explanation" → graph_policy.enabled=True
    (z) intent_label="continuity" → graph_policy.enabled=True
    (aa) intent_label="lookup" → graph_policy.enabled=False (not in enabled_for_intents)
    (bb) mini_rerank and edge_allowlist populated from config

Run: pytest tests/test_cp17.py -v
"""

import json
import sqlite3
from typing import Dict, List
from unittest.mock import MagicMock

import pytest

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
    LastTurnAnchors,
    QueryForms,
    RerankConfig,
    RetrievalPlan,
    RetrievalTrace,
    SessionState,
    SoftBoosts,
    TopicEntry,
    EntityEntry,
)
from rag.query.graph_expander import expand_graph
from rag.query.reranker import HeuristicReranker
from rag.query.planner import build_retrieval_plan
from rag.models.schemas import QueryUnderstandingResult, TimeHints, AmbiguityOption


# ===========================================================================
# DB fixture helpers
# ===========================================================================

def _make_db(chunk_specs, edge_specs=None):
    """Build in-memory SQLite with chunk + edge tables.

    chunk_specs: list of dicts — chunk_id, doc_id, ckb_id, chunk_index required.
    edge_specs: list of dicts — edge_id, from_chunk_id, to_chunk_id, edge_type, ckb_id.
    """
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row

    conn.execute("""
        CREATE TABLE chunk (
            chunk_id              TEXT PRIMARY KEY,
            doc_id                TEXT NOT NULL,
            ckb_id                TEXT NOT NULL,
            chunk_index           INTEGER NOT NULL,
            active                INTEGER DEFAULT 1,
            text_norm             TEXT,
            text_norm_path        TEXT,
            text_raw              TEXT,
            text_raw_path         TEXT,
            boilerplate_flag      INTEGER DEFAULT 0,
            duplicate_of_chunk_id TEXT,
            metadata_json         TEXT,
            heading_path_json     TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE edge (
            edge_id       TEXT PRIMARY KEY,
            ckb_id        TEXT NOT NULL,
            from_chunk_id TEXT NOT NULL,
            to_chunk_id   TEXT,
            edge_type     TEXT NOT NULL,
            active        INTEGER DEFAULT 1,
            suggested     INTEGER DEFAULT 0,
            confidence    REAL,
            provenance    TEXT,
            evidence_json TEXT,
            created_at    TEXT
        )
    """)

    for spec in chunk_specs:
        conn.execute(
            """INSERT INTO chunk
               (chunk_id, doc_id, ckb_id, chunk_index, active, text_norm,
                boilerplate_flag, duplicate_of_chunk_id, metadata_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                spec["chunk_id"],
                spec["doc_id"],
                spec["ckb_id"],
                spec["chunk_index"],
                spec.get("active", 1),
                spec.get("text_norm", f"text for {spec['chunk_id']}"),
                spec.get("boilerplate_flag", 0),
                spec.get("duplicate_of_chunk_id"),
                spec.get("metadata_json", json.dumps({"doc_quality_score": 0.7})),
            ),
        )

    for spec in (edge_specs or []):
        conn.execute(
            """INSERT INTO edge
               (edge_id, ckb_id, from_chunk_id, to_chunk_id, edge_type, active)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                spec["edge_id"],
                spec.get("ckb_id", "ckb_1"),
                spec["from_chunk_id"],
                spec["to_chunk_id"],
                spec["edge_type"],
                spec.get("active", 1),
            ),
        )

    conn.commit()
    return conn


def _make_graph_policy(
    enabled=True,
    seed_k=6,
    per_seed_cap=2,
    expansion_cap_total=12,
    mini_rerank=True,
    edge_allowlist=None,
    depth_adjacent_parent=1,
    depth_explicit=1,
):
    return GraphPolicyConfig(
        enabled=enabled,
        seed_k=seed_k,
        depth_adjacent_parent=depth_adjacent_parent,
        depth_explicit=depth_explicit,
        per_seed_cap=per_seed_cap,
        expansion_cap_total=expansion_cap_total,
        mini_rerank=mini_rerank,
        edge_allowlist=edge_allowlist or ["adjacent", "parent", "explicit"],
    )


def _make_evidence(chunk_id, doc_id, ckb_id="ckb_1", rerank_rank=1, rerank_score=0.9):
    return EvidenceChunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        ckb_id=ckb_id,
        rerank_score=rerank_score,
        rerank_rank=rerank_rank,
        provenance="retrieval",
        rrf_score=0.05,
        source_retrievers=["bm25"],
        graph_seed_chunk_id=None,
    )


def _make_plan(k_rerank_in=20, k_evidence=10, max_per_doc_post_rerank=5,
               graph_policy=None, boost_doc_ids=None):
    return RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="test query",
            dense_query="test query",
            expanded_terms=[],
            must_have_terms=[],
        ),
        hard_filters=HardFilters(
            ckb_ids=["ckb_1"],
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
            boost_doc_ids=boost_doc_ids or [],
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
        graph_policy=graph_policy or _make_graph_policy(),
        grounding_mode="normal",
        intent_label="explanation",
    )


def _make_session(ckb_ids=None, answer_mode="short", boost_doc_ids=None):
    return SessionState(
        session_id="sess_1",
        ckb_ids=ckb_ids or ["ckb_1"],
        answer_mode=answer_mode,
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=boost_doc_ids or [],
            last_outline=None,
        ),
        turn_count=1,
        created_at="2026-01-01T00:00:00",
        last_updated_at="2026-01-01T00:00:00",
    )


# ===========================================================================
# Standard fixture: 2 docs, 3 chunks each, adjacent + explicit edges
# ===========================================================================

CHUNK_SPECS = [
    {"chunk_id": "chk_d1_0", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Alpha text"},
    {"chunk_id": "chk_d1_1", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 1, "text_norm": "Beta text"},
    {"chunk_id": "chk_d1_2", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 2, "text_norm": "Gamma text"},
    {"chunk_id": "chk_d2_0", "doc_id": "doc_2", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Delta text"},
    {"chunk_id": "chk_d2_1", "doc_id": "doc_2", "ckb_id": "ckb_1", "chunk_index": 1, "text_norm": "Epsilon text"},
    {"chunk_id": "chk_d2_2", "doc_id": "doc_2", "ckb_id": "ckb_1", "chunk_index": 2, "text_norm": "Zeta text"},
]

EDGE_SPECS = [
    # adjacent edges within doc_1
    {"edge_id": "e_d1_01", "from_chunk_id": "chk_d1_0", "to_chunk_id": "chk_d1_1", "edge_type": "adjacent"},
    {"edge_id": "e_d1_12", "from_chunk_id": "chk_d1_1", "to_chunk_id": "chk_d1_2", "edge_type": "adjacent"},
    # adjacent edges within doc_2
    {"edge_id": "e_d2_01", "from_chunk_id": "chk_d2_0", "to_chunk_id": "chk_d2_1", "edge_type": "adjacent"},
    {"edge_id": "e_d2_12", "from_chunk_id": "chk_d2_1", "to_chunk_id": "chk_d2_2", "edge_type": "adjacent"},
    # cross-doc explicit edge
    {"edge_id": "e_cross", "from_chunk_id": "chk_d1_1", "to_chunk_id": "chk_d2_0", "edge_type": "explicit"},
]


# ===========================================================================
# (a) Provenance and seed link
# ===========================================================================

def test_a_provenance_and_seed_link():
    """Expansion chunk has correct graph_seed_chunk_id and edge_type."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    chunk_ids = [ec.chunk_id for ec in results]
    # chk_d1_0 and chk_d1_2 are adjacent; chk_d2_0 is explicit
    assert any(ec.edge_type == "adjacent" for ec in results), "Expected adjacent neighbor"
    for ec in results:
        assert ec.graph_seed_chunk_id == "chk_d1_1"


# ===========================================================================
# (b) text_norm populated after batch fetch
# ===========================================================================

def test_b_text_norm_populated():
    """All returned candidates have non-None text_norm."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=3, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) > 0
    for ec in results:
        assert ec.text_norm is not None
        assert len(ec.text_norm) > 0


# ===========================================================================
# (c) per_seed_cap enforced
# ===========================================================================

def test_c_per_seed_cap_enforced():
    """No single seed contributes more than per_seed_cap neighbors."""
    # Build 4 adjacent neighbors for chk_d1_1 (via two forward + two backward hops)
    # We'll create extra chunks and edges
    chunks = CHUNK_SPECS + [
        {"chunk_id": "chk_d1_3", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 3, "text_norm": "Extra1"},
        {"chunk_id": "chk_d1_4", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 4, "text_norm": "Extra2"},
    ]
    edges = EDGE_SPECS + [
        {"edge_id": "e_d1_23", "from_chunk_id": "chk_d1_2", "to_chunk_id": "chk_d1_3", "edge_type": "adjacent"},
        {"edge_id": "e_d1_34", "from_chunk_id": "chk_d1_3", "to_chunk_id": "chk_d1_4", "edge_type": "adjacent"},
    ]
    conn = _make_db(chunks, edges)

    seeds = [
        _make_evidence("chk_d1_1", "doc_1", rerank_rank=1),
        _make_evidence("chk_d2_1", "doc_2", rerank_rank=2),
        _make_evidence("chk_d1_3", "doc_1", rerank_rank=3),
    ]
    per_seed_cap = 1
    policy = _make_graph_policy(seed_k=3, per_seed_cap=per_seed_cap, expansion_cap_total=20)

    results = expand_graph(seeds, policy, {"ckb_1": conn})

    # Count how many results trace back to each seed
    seed_chunk_ids = {s.chunk_id for s in seeds}
    from collections import Counter
    seed_contrib = Counter(ec.graph_seed_chunk_id for ec in results)
    for seed_id, count in seed_contrib.items():
        assert count <= per_seed_cap, (
            f"Seed {seed_id} contributed {count} > per_seed_cap={per_seed_cap}"
        )


# ===========================================================================
# (d) expansion_cap_total enforced
# ===========================================================================

def test_d_expansion_cap_total_enforced():
    """Total expansion results never exceed expansion_cap_total."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seeds = [
        _make_evidence("chk_d1_1", "doc_1", rerank_rank=1),
        _make_evidence("chk_d2_1", "doc_2", rerank_rank=2),
    ]
    cap = 2
    policy = _make_graph_policy(seed_k=6, per_seed_cap=5, expansion_cap_total=cap)

    results = expand_graph(seeds, policy, {"ckb_1": conn})

    assert len(results) <= cap


# ===========================================================================
# (e) Cross-doc explicit edge included when in allowlist
# ===========================================================================

def test_e_explicit_edge_included():
    """Cross-doc explicit edge produces an expansion candidate."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=3, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    explicit_results = [ec for ec in results if ec.edge_type == "explicit"]
    assert len(explicit_results) >= 1
    assert explicit_results[0].chunk_id == "chk_d2_0"


# ===========================================================================
# (f) Seed chunks not re-added as expansion candidates
# ===========================================================================

def test_f_seed_not_in_expansion():
    """Seed chunk_ids never appear in expand_graph results."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seeds = [
        _make_evidence("chk_d1_0", "doc_1", rerank_rank=1),
        _make_evidence("chk_d1_1", "doc_1", rerank_rank=2),
        _make_evidence("chk_d2_1", "doc_2", rerank_rank=3),
    ]
    seed_ids = {s.chunk_id for s in seeds}
    policy = _make_graph_policy(seed_k=3, per_seed_cap=3, expansion_cap_total=20)

    results = expand_graph(seeds, policy, {"ckb_1": conn})

    for ec in results:
        assert ec.chunk_id not in seed_ids, f"{ec.chunk_id} is a seed but appeared in expansion"


# ===========================================================================
# (g) mini_rerank=True: sorted descending, scores > 0
# ===========================================================================

def test_g_mini_rerank_true_sorted():
    """When mini_rerank=True, candidates are sorted by score desc and score > 0."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=5, expansion_cap_total=20, mini_rerank=True)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) > 0
    for ec in results:
        assert ec.mini_rerank_score > 0.0, "mini_rerank_score should be > 0 when text_norm present"
    scores = [ec.mini_rerank_score for ec in results]
    assert scores == sorted(scores, reverse=True), "Results not sorted by mini_rerank_score descending"


# ===========================================================================
# (h) mini_rerank=False: score=0.0, sorted by edge_type then chunk_id
# ===========================================================================

def test_h_mini_rerank_false():
    """When mini_rerank=False, all scores are 0.0 and results are sorted by edge_type priority then chunk_id."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=5, expansion_cap_total=20, mini_rerank=False)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) > 0
    for ec in results:
        assert ec.mini_rerank_score == 0.0

    # Sort order: adjacent (0) before explicit (2), ties broken by chunk_id lexicographic.
    # From chk_d1_1: adjacent neighbors = chk_d1_0, chk_d1_2; explicit = chk_d2_0
    expected_order = ["chk_d1_0", "chk_d1_2", "chk_d2_0"]
    actual_order = [ec.chunk_id for ec in results]
    assert actual_order == expected_order, (
        f"mini_rerank=False must sort by edge_type priority then chunk_id: "
        f"expected {expected_order}, got {actual_order}"
    )


# ===========================================================================
# (i) DB miss for a neighbor silently removed
# ===========================================================================

def test_i_db_miss_neighbor_removed():
    """Neighbor not in DB chunk table is silently dropped from results."""
    # Edge points to a chunk_id that doesn't exist in the chunk table
    chunks = [
        {"chunk_id": "chk_real", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 0},
    ]
    edges = [
        {"edge_id": "e_ghost", "from_chunk_id": "chk_real", "to_chunk_id": "chk_ghost_xxx", "edge_type": "adjacent"},
    ]
    conn = _make_db(chunks, edges)
    seed = _make_evidence("chk_real", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    for ec in results:
        assert ec.chunk_id != "chk_ghost_xxx"


# ===========================================================================
# (j) Empty seeds list returns []
# ===========================================================================

def test_j_empty_seeds():
    """expand_graph with empty seeds returns []."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    policy = _make_graph_policy()
    results = expand_graph([], policy, {"ckb_1": conn})
    assert results == []


# ===========================================================================
# (k) No edges in DB returns []
# ===========================================================================

def test_k_no_edges():
    """expand_graph returns [] when edge table is empty."""
    conn = _make_db(CHUNK_SPECS, edge_specs=[])
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)
    policy = _make_graph_policy()

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert results == []


# ===========================================================================
# (l) Duplicate neighbor reachable from two seeds: only first kept
# ===========================================================================

def test_l_duplicate_neighbor_deduplicated():
    """chunk_id reachable from two seeds only appears once in results."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    # chk_d1_0 is adjacent to chk_d1_1 (seed1) and also adjacent (backward) from chk_d1_0 itself
    # But more importantly: chk_d1_2 is adjacent to chk_d1_1 (seed) and chk_d1_1 is adjacent to chk_d1_2 (via forward)
    # Let's use: seed1=chk_d1_0, seed2=chk_d1_2 — both have chk_d1_1 as neighbor
    seeds = [
        _make_evidence("chk_d1_0", "doc_1", rerank_rank=1),
        _make_evidence("chk_d1_2", "doc_1", rerank_rank=2),
    ]
    policy = _make_graph_policy(seed_k=2, per_seed_cap=5, expansion_cap_total=20)

    results = expand_graph(seeds, policy, {"ckb_1": conn})

    chunk_ids = [ec.chunk_id for ec in results]
    # No duplicates
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_id in expansion results"
    # chk_d1_1 appears exactly once
    assert chunk_ids.count("chk_d1_1") == 1


# ===========================================================================
# (m) graph_expansions_added >= 1 in HeuristicReranker when graph enabled
# ===========================================================================

def test_m_reranker_graph_expansions_added():
    """HeuristicReranker: graph_expansions_added >= 1 when graph enabled and edges exist."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=True, seed_k=2, per_seed_cap=2, expansion_cap_total=12),
    )

    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
            Candidate(chunk_id="chk_d2_1", doc_id="doc_2", ckb_id="ckb_1",
                      rrf_score=0.08, bm25_score=0.8, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=2, dense_count=0, warm_count=0,
            union_count_pre_cap=2, union_count_post_cap=2,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    assert result.trace.graph_expansions_added >= 1
    assert result.trace.graph_expansion_time_ms >= 0


# ===========================================================================
# (n) Expansion chunks have correct provenance and empty source_retrievers
# ===========================================================================

def test_n_expansion_chunk_provenance():
    """Expansion EvidenceChunks have provenance='graph_expansion', rrf_score=0.0."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=True, seed_k=2, per_seed_cap=2, expansion_cap_total=12),
    )

    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=1, dense_count=0, warm_count=0,
            union_count_pre_cap=1, union_count_post_cap=1,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    expansion_chunks = [e for e in result.evidence if e.provenance == "graph_expansion"]
    assert len(expansion_chunks) >= 1
    for ec in expansion_chunks:
        assert ec.rrf_score == 0.0
        assert ec.source_retrievers == []
        assert ec.graph_seed_chunk_id is not None


# ===========================================================================
# (o) Merged list sorted descending; rerank_rank 1-based sequential
# ===========================================================================

def test_o_merged_list_sorted_and_ranked():
    """After graph merge: sorted by rerank_score desc, rerank_rank is 1-based sequential."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=True, seed_k=2, per_seed_cap=2, expansion_cap_total=12),
    )

    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
            Candidate(chunk_id="chk_d2_1", doc_id="doc_2", ckb_id="ckb_1",
                      rrf_score=0.08, bm25_score=0.8, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=2, dense_count=0, warm_count=0,
            union_count_pre_cap=2, union_count_post_cap=2,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    scores = [e.rerank_score for e in result.evidence]
    assert scores == sorted(scores, reverse=True), "Evidence not sorted by rerank_score desc"

    ranks = [e.rerank_rank for e in result.evidence]
    assert ranks == list(range(1, len(ranks) + 1)), "rerank_rank not 1-based sequential"


# ===========================================================================
# (p) graph_policy.enabled=False: no expansions
# ===========================================================================

def test_p_graph_disabled_no_expansions():
    """When graph_policy.enabled=False, graph_expansions_added=0."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=5,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=False),
    )

    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=1, dense_count=0, warm_count=0,
            union_count_pre_cap=1, union_count_post_cap=1,
            fusion_method="rrf", time_ms=1,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    assert result.trace.graph_expansions_added == 0
    assert result.trace.graph_expansion_time_ms == 0
    for e in result.evidence:
        assert e.provenance == "retrieval"


# ===========================================================================
# (q) Per-doc cap respected in merge
# ===========================================================================

def test_q_per_doc_cap_in_merge():
    """Expansion chunk for a doc already at post-rerank cap is skipped."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=1,  # tight cap
        graph_policy=_make_graph_policy(enabled=True, seed_k=3, per_seed_cap=3, expansion_cap_total=12),
    )

    # doc_1 will already be at cap=1 after rerank (one chunk from doc_1 in evidence)
    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
            Candidate(chunk_id="chk_d2_1", doc_id="doc_2", ckb_id="ckb_1",
                      rrf_score=0.09, bm25_score=0.9, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=2, dense_count=0, warm_count=0,
            union_count_pre_cap=2, union_count_post_cap=2,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    from collections import Counter
    doc_counts = Counter(e.doc_id for e in result.evidence)
    for doc_id, count in doc_counts.items():
        assert count <= 1, f"doc {doc_id} has {count} evidence chunks > max_per_doc=1"


# ===========================================================================
# (r) Already-in-evidence chunk not re-added
# ===========================================================================

def test_r_no_duplicate_evidence():
    """expand_graph result chunks already present in evidence are not re-added."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=True, seed_k=6, per_seed_cap=3, expansion_cap_total=12),
    )

    # Include both chk_d1_1 and its neighbor chk_d1_0 in the initial candidates
    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
            Candidate(chunk_id="chk_d1_0", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.09, bm25_score=0.9, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=2, dense_count=0, warm_count=0,
            union_count_pre_cap=2, union_count_post_cap=2,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    chunk_ids = [e.chunk_id for e in result.evidence]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_id in final evidence list"


# ===========================================================================
# Warm-start retriever tests — use retrieve_candidates with mocked BM25/Qdrant
# ===========================================================================

def _make_mock_bm25_store():
    store = MagicMock()
    store.query.return_value = []
    return store


def _make_mock_qdrant_store():
    store = MagicMock()
    store.search.return_value = []
    return store


def _make_mock_ckb_config():
    return {
        "embedding": {
            "host": "http://localhost:11434",
            "model_id": "snowflake-arctic-embed2:568m",
            "dim": 1024,
            "context_tokens": 8192,
            "query_keep_alive": 0,
        }
    }


# ===========================================================================
# (s) warm_count >= 1 when boost_doc_ids non-empty
# ===========================================================================

def test_s_warm_count_non_zero(monkeypatch):
    """retrieve_candidates sets warm_count >= 1 when boost_doc_ids non-empty."""
    from rag.query import retriever

    # Patch embed_query so no Ollama call needed
    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)

    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        boost_doc_ids=["doc_2"],  # should pull warm chunks from doc_2
    )

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    assert result.trace.warm_count >= 1, f"Expected warm_count >= 1, got {result.trace.warm_count}"


# ===========================================================================
# (t) Warm-only chunk has warm_start=True and "warm" in source_retrievers
# ===========================================================================

def test_t_warm_only_chunk_flags(monkeypatch):
    """Warm-only chunk (not from BM25/dense) has warm_start=True and 'warm' in source_retrievers."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(boost_doc_ids=["doc_2"])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    warm_candidates = [c for c in result.candidates if c.warm_start]
    assert len(warm_candidates) >= 1
    for c in warm_candidates:
        assert "warm" in c.source_retrievers


# ===========================================================================
# (u) Warm-only chunk has rrf_score > 0
# ===========================================================================

def test_u_warm_only_rrf_score(monkeypatch):
    """Warm-only chunk has rrf_score > 0."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(boost_doc_ids=["doc_2"])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    warm_candidates = [c for c in result.candidates if c.warm_start]
    assert len(warm_candidates) >= 1
    for c in warm_candidates:
        assert c.rrf_score > 0.0, f"warm chunk {c.chunk_id} has rrf_score={c.rrf_score}"


# ===========================================================================
# (v) boost_doc_ids=[] → warm_count=0
# ===========================================================================

def test_v_no_boost_doc_ids_no_warm(monkeypatch):
    """When boost_doc_ids is empty, warm_count=0."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(boost_doc_ids=[])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    assert result.trace.warm_count == 0


# ===========================================================================
# (w) BM25 + warm same chunk accumulates both contributions
# ===========================================================================

def test_w_bm25_and_warm_accumulate(monkeypatch):
    """A chunk in both BM25 and warm accumulates RRF from both lists."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    # BM25 mock returns chk_d2_0 (which is in doc_2, our boost_doc_id)
    bm25_store = MagicMock()
    bm25_store.query.return_value = [("chk_d2_0", 5.0)]

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(boost_doc_ids=["doc_2"])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={"ckb_1": bm25_store},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    # Find chk_d2_0 in candidates
    target = next((c for c in result.candidates if c.chunk_id == "chk_d2_0"), None)
    assert target is not None
    # Should have "bm25" and "warm" in source_retrievers
    assert "bm25" in target.source_retrievers
    assert "warm" in target.source_retrievers

    # RRF should incorporate both BM25 rank and warm rank contributions
    # bm25_rank=1 → 1/(60+1) ≈ 0.01639; warm_rank=1 → 1/(60+1) ≈ 0.01639
    # combined > single BM25 only
    bm25_only_score = 1.0 / (60 + 1)
    assert target.rrf_score > bm25_only_score


# ===========================================================================
# Planner intent gate tests
# ===========================================================================

def _make_qur(intent_label, boost_doc_ids=None):
    return QueryUnderstandingResult(
        standalone_query="test query",
        intent_label=intent_label,
        entities=[],
        time_hints=TimeHints(before=None, after=None, around=None, explicit_dates=[]),
        grounding_mode="normal",
        resolution_method="direct",
        needs_resolution=False,
        needs_decomposition=False,
        subquestion_estimate=0,
        expanded_terms=[],
        boost_doc_ids=boost_doc_ids or [],
        ambiguity_candidates=None,
    )


def _make_rag_config_with_intents(enabled_for_intents=None):
    """Minimal rag_config dict matching retrieval_profiles_v1 structure."""

    class _Ns:
        def get(self, key, default=None):
            return getattr(self, key, default) if hasattr(self, key) else default

    import types
    cfg = types.SimpleNamespace()
    cfg.retrieval_and_fusion = {
        "mode": "hybrid",
        "hybrid_components": {"bm25": {"top_k_candidates": 50}, "dense": {"top_k_candidates": 80}},
        "warm_start": {"enabled": True, "top_k": 10},
        "union_cap": 200,
        "fusion": {"method": "rrf", "rrf_k": 60},
    }
    cfg.dedup_and_diversity = {
        "max_per_doc_pre_rerank": 3,
        "max_per_doc_post_rerank": 2,
        "exclusions": {"exclude_boilerplate": True, "exclude_duplicates": True},
    }
    cfg.reranking = {
        "enabled": True,
        "evidence_output": {"k_evidence_short": 10, "k_evidence_long": 14},
        "profiles": {
            "normal": {"k_rerank_in": 75},
            "deep": {"k_rerank_in": 100},
        },
    }
    cfg.graph_expansion = {
        "edge_types": ["adjacent", "parent", "explicit"],
        "common": {
            "graph_enabled": True,
            "enabled_for_intents": enabled_for_intents or ["explanation", "timeline", "continuity"],
            "mini_rerank_expansions": True,
        },
        "profiles": {
            "normal": {
                "seed_k": 6,
                "depth": {"adjacent_parent": 1, "explicit": 1},
                "caps": {"per_seed_cap": 2, "expansion_cap_total": 12},
            },
            "deep": {
                "seed_k": 10,
                "depth": {"adjacent_parent": 1, "explicit": 2},
                "caps": {"per_seed_cap": 3, "expansion_cap_total": 25},
            },
        },
    }
    cfg.time_budgets = {"budgets_ms": {"retrieval": 400}}
    return cfg


# ===========================================================================
# (x) intent_label="evidence" → graph_policy.enabled=False
# ===========================================================================

def test_x_intent_evidence_disables_graph():
    qur = _make_qur("evidence")
    session = _make_session()
    rag_config = _make_rag_config_with_intents()

    plan = build_retrieval_plan(qur, session, rag_config)

    assert plan.graph_policy.enabled is False, "Graph should be disabled for 'evidence' intent"


# ===========================================================================
# (y) intent_label="explanation" → graph_policy.enabled=True
# ===========================================================================

def test_y_intent_explanation_enables_graph():
    qur = _make_qur("explanation")
    session = _make_session()
    rag_config = _make_rag_config_with_intents()

    plan = build_retrieval_plan(qur, session, rag_config)

    assert plan.graph_policy.enabled is True, "Graph should be enabled for 'explanation' intent"


# ===========================================================================
# (z) intent_label="continuity" → graph_policy.enabled=True
# ===========================================================================

def test_z_intent_continuity_enables_graph():
    qur = _make_qur("continuity")
    session = _make_session()
    rag_config = _make_rag_config_with_intents()

    plan = build_retrieval_plan(qur, session, rag_config)

    assert plan.graph_policy.enabled is True, "Graph should be enabled for 'continuity' intent"


# ===========================================================================
# (aa) intent_label="lookup" → graph_policy.enabled=False (not in list)
# ===========================================================================

def test_aa_intent_lookup_disables_graph():
    qur = _make_qur("lookup")
    session = _make_session()
    rag_config = _make_rag_config_with_intents()

    plan = build_retrieval_plan(qur, session, rag_config)

    assert plan.graph_policy.enabled is False, "Graph should be disabled for 'lookup' intent"


# ===========================================================================
# (bb) mini_rerank and edge_allowlist populated from config
# ===========================================================================

def test_bb_graph_policy_fields_from_config():
    """GraphPolicyConfig.mini_rerank and edge_allowlist populated from rag_config."""
    qur = _make_qur("explanation")
    session = _make_session()
    rag_config = _make_rag_config_with_intents()

    plan = build_retrieval_plan(qur, session, rag_config)

    assert plan.graph_policy.mini_rerank is True
    assert set(plan.graph_policy.edge_allowlist) == {"adjacent", "parent", "explicit"}
    assert plan.graph_policy.seed_k == 6
    assert plan.graph_policy.per_seed_cap == 2
    assert plan.graph_policy.expansion_cap_total == 12
    assert plan.graph_policy.depth_adjacent_parent == 1
    assert plan.graph_policy.depth_explicit == 1


# ===========================================================================
# (cc) Inactive edge not traversed
# ===========================================================================

def test_cc_inactive_edge_not_traversed():
    """An edge with active=0 is never followed; its target never appears in results."""
    chunks = [
        {"chunk_id": "chk_a", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 0,
         "text_norm": "Seed text"},
        {"chunk_id": "chk_b", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 1,
         "text_norm": "Neighbor text"},
    ]
    edges = [
        {"edge_id": "e_dead", "from_chunk_id": "chk_a", "to_chunk_id": "chk_b",
         "edge_type": "adjacent", "active": 0},
    ]
    conn = _make_db(chunks, edges)
    seed = _make_evidence("chk_a", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert results == [], "Inactive edge must not produce any expansion candidates"


# ===========================================================================
# (dd) Edge type preference enforced: adjacent beats explicit at per_seed_cap=1
# ===========================================================================

def test_dd_edge_type_preference_adjacent_beats_explicit():
    """When per_seed_cap=1 and seed has both adjacent and explicit neighbors, adjacent wins."""
    chunks = [
        {"chunk_id": "chk_seed", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 0},
        {"chunk_id": "chk_adj",  "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 1,
         "text_norm": "Adjacent text"},
        {"chunk_id": "chk_exp",  "doc_id": "doc_2", "ckb_id": "ckb_1", "chunk_index": 0,
         "text_norm": "Explicit text"},
    ]
    edges = [
        {"edge_id": "e_adj", "from_chunk_id": "chk_seed", "to_chunk_id": "chk_adj",
         "edge_type": "adjacent"},
        {"edge_id": "e_exp", "from_chunk_id": "chk_seed", "to_chunk_id": "chk_exp",
         "edge_type": "explicit"},
    ]
    conn = _make_db(chunks, edges)
    seed = _make_evidence("chk_seed", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=1, expansion_cap_total=10)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) == 1, f"Expected exactly 1 result (per_seed_cap=1), got {len(results)}"
    assert results[0].chunk_id == "chk_adj", (
        f"Expected adjacent 'chk_adj' preferred over explicit 'chk_exp', "
        f"got '{results[0].chunk_id}'"
    )
    assert results[0].edge_type == "adjacent"


# ===========================================================================
# (ee) Mini-rerank formula exact values
# ===========================================================================

def test_ee_mini_rerank_formula_exact():
    """Mini-rerank score matches the spec formula exactly for known inputs.

    seed_rank=1, doc_quality_score=0.7, edge_type=adjacent, text present:
    expected = 0.40*(1/(1+1)) + 0.20*0.7 + 0.25*1.0 + 0.15*1.0
             = 0.20 + 0.14 + 0.25 + 0.15 = 0.74
    """
    chunks = [
        {"chunk_id": "chk_seed", "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 0,
         "text_norm": "Seed text"},
        {"chunk_id": "chk_nbr",  "doc_id": "doc_1", "ckb_id": "ckb_1", "chunk_index": 1,
         "text_norm": "Neighbor text",
         "metadata_json": json.dumps({"doc_quality_score": 0.7})},
    ]
    edges = [
        {"edge_id": "e1", "from_chunk_id": "chk_seed", "to_chunk_id": "chk_nbr",
         "edge_type": "adjacent"},
    ]
    conn = _make_db(chunks, edges)
    seed = _make_evidence("chk_seed", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10,
                                mini_rerank=True)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) == 1
    expected = 0.40 * (1.0 / (1 + 1)) + 0.20 * 0.7 + 0.25 * 1.0 + 0.15 * 1.0
    assert abs(results[0].mini_rerank_score - expected) < 1e-9, (
        f"Formula mismatch: expected {expected}, got {results[0].mini_rerank_score}"
    )


# ===========================================================================
# (ff) Determinism: same input always produces identical output
# ===========================================================================

def test_ff_deterministic_output():
    """expand_graph called twice with identical inputs returns identical results."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seeds = [
        _make_evidence("chk_d1_1", "doc_1", rerank_rank=1),
        _make_evidence("chk_d2_1", "doc_2", rerank_rank=2),
    ]
    policy = _make_graph_policy(seed_k=2, per_seed_cap=2, expansion_cap_total=10)

    results_1 = expand_graph(seeds, policy, {"ckb_1": conn})
    results_2 = expand_graph(seeds, policy, {"ckb_1": conn})

    assert len(results_1) == len(results_2), "Output length changed across calls"
    for ec1, ec2 in zip(results_1, results_2):
        assert ec1.chunk_id == ec2.chunk_id
        assert ec1.edge_type == ec2.edge_type
        assert ec1.graph_seed_chunk_id == ec2.graph_seed_chunk_id
        assert abs(ec1.mini_rerank_score - ec2.mini_rerank_score) < 1e-9


# ===========================================================================
# (gg) text_norm_path fallback: file-backed chunk text is read into expansion
# ===========================================================================

def test_gg_text_norm_path_fallback(tmp_path):
    """Expansion candidate whose text is stored in a file (text_norm=NULL, text_norm_path
    set) has text_norm correctly populated after the batch fetch."""
    file_text = "This is file-backed text content for the neighbor chunk"
    text_file = tmp_path / "chk_filebacked_norm.txt"
    text_file.write_text(file_text, encoding="utf-8")

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ckb_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL, active INTEGER DEFAULT 1,
            text_norm TEXT, text_norm_path TEXT, text_raw TEXT, text_raw_path TEXT,
            boilerplate_flag INTEGER DEFAULT 0, duplicate_of_chunk_id TEXT,
            metadata_json TEXT, heading_path_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE edge (
            edge_id TEXT PRIMARY KEY, ckb_id TEXT NOT NULL,
            from_chunk_id TEXT NOT NULL, to_chunk_id TEXT,
            edge_type TEXT NOT NULL, active INTEGER DEFAULT 1,
            suggested INTEGER DEFAULT 0, confidence REAL,
            provenance TEXT, evidence_json TEXT, created_at TEXT
        )
    """)
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm, metadata_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("chk_seed_fb", "doc_1", "ckb_1", 0, "Seed text",
         json.dumps({"doc_quality_score": 0.7})),
    )
    # Neighbor: text_norm=NULL, text_norm_path points to the temp file
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm, text_norm_path,"
        " metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("chk_filebacked", "doc_1", "ckb_1", 1, None, str(text_file),
         json.dumps({"doc_quality_score": 0.7})),
    )
    conn.execute(
        "INSERT INTO edge (edge_id, ckb_id, from_chunk_id, to_chunk_id, edge_type, active)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("e_fb", "ckb_1", "chk_seed_fb", "chk_filebacked", "adjacent", 1),
    )
    conn.commit()

    seed = _make_evidence("chk_seed_fb", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10,
                                mini_rerank=True)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    assert len(results) == 1
    assert results[0].chunk_id == "chk_filebacked"
    assert results[0].text_norm == file_text, (
        f"Expected file-backed text, got: {results[0].text_norm!r}"
    )
    # Score must reflect text present (not zero-penalised)
    # 0.40*(1/2) + 0.20*0.7 + 0.25*1.0 + 0.15*1.0 = 0.74
    expected = 0.40 * 0.5 + 0.20 * 0.7 + 0.25 * 1.0 + 0.15 * 1.0
    assert abs(results[0].mini_rerank_score - expected) < 1e-9


# ===========================================================================
# (hh) Warm-start n_warm cap respected
# ===========================================================================

def test_hh_warm_start_n_warm_cap(monkeypatch):
    """Warm-start fetches at most n_warm chunks even when the boost doc has more."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    # Doc with 5 chunks; n_warm will be set to 2
    chunks = [
        {"chunk_id": f"chk_big_{i}", "doc_id": "doc_big", "ckb_id": "ckb_1",
         "chunk_index": i, "text_norm": f"text {i}"}
        for i in range(5)
    ]
    conn = _make_db(chunks)

    plan = RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="q", dense_query="q", expanded_terms=[], must_have_terms=[]),
        hard_filters=HardFilters(
            ckb_ids=["ckb_1"], doc_types=[], languages=[],
            time_range=None, quality_tiers=[]),
        exclusions=Exclusions(
            exclude_boilerplate=False, exclude_duplicates=False, exclude_chunk_ids=[]),
        soft_boosts=SoftBoosts(
            boost_doc_ids=["doc_big"], boost_terms=[], recency_weight=0.0),
        budgets=Budgets(
            retrieval_time_ms=400, n_bm25=50, n_dense=80, n_warm=2, union_cap=200),
        fusion=FusionConfig(method="rrf", rrf_k=60),
        rerank=RerankConfig(
            enabled=True, k_rerank_in=20, k_evidence=10, max_per_doc_post_rerank=5),
        coverage=CoverageConfig(min_doc_diversity=1, min_sources=1),
        graph_policy=_make_graph_policy(enabled=False),
        grounding_mode="normal",
        intent_label="lookup",
    )

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    warm_candidates = [c for c in result.candidates if c.warm_start]
    assert len(warm_candidates) == 2, (
        f"n_warm=2 but got {len(warm_candidates)} warm candidates"
    )


# ===========================================================================
# (ii) Warm-start excludes boilerplate and duplicate chunks
# ===========================================================================

def test_ii_warm_start_excludes_boilerplate_and_duplicates(monkeypatch):
    """Warm-start SQL filter (boilerplate_flag=0, duplicate_of_chunk_id IS NULL) is enforced."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    chunks = [
        {"chunk_id": "chk_valid",  "doc_id": "doc_filt", "ckb_id": "ckb_1",
         "chunk_index": 0, "text_norm": "Valid content"},
        {"chunk_id": "chk_boiler", "doc_id": "doc_filt", "ckb_id": "ckb_1",
         "chunk_index": 1, "text_norm": "Nav bar | Home | About",
         "boilerplate_flag": 1},
        {"chunk_id": "chk_dup",    "doc_id": "doc_filt", "ckb_id": "ckb_1",
         "chunk_index": 2, "text_norm": "Dup content",
         "duplicate_of_chunk_id": "chk_valid"},
    ]
    conn = _make_db(chunks)
    plan = _make_plan(boost_doc_ids=["doc_filt"])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    warm_ids = {c.chunk_id for c in result.candidates if c.warm_start}
    assert "chk_boiler" not in warm_ids, "boilerplate_flag=1 chunk must be excluded from warm-start"
    assert "chk_dup" not in warm_ids, "duplicate chunk must be excluded from warm-start"
    assert "chk_valid" in warm_ids, "valid chunk must be present in warm-start"


# ===========================================================================
# (jj) Warm-start excludes inactive (active=0) chunks
# ===========================================================================

def test_jj_warm_start_excludes_inactive_chunks(monkeypatch):
    """Warm-start SQL filter (active=1) excludes deactivated chunks (e.g. post-versioning)."""
    from rag.query import retriever

    monkeypatch.setattr(retriever, "embed_query", lambda q, cfg: [0.0] * 1024)

    chunks = [
        {"chunk_id": "chk_live", "doc_id": "doc_ia", "ckb_id": "ckb_1",
         "chunk_index": 0, "text_norm": "Live content", "active": 1},
        {"chunk_id": "chk_dead", "doc_id": "doc_ia", "ckb_id": "ckb_1",
         "chunk_index": 1, "text_norm": "Old version content", "active": 0},
    ]
    conn = _make_db(chunks)
    plan = _make_plan(boost_doc_ids=["doc_ia"])

    result = retriever.retrieve_candidates(
        plan=plan,
        bm25_stores={},
        qdrant_stores=[_make_mock_qdrant_store()],
        conns={"ckb_1": conn},
        ckb_config=_make_mock_ckb_config(),
    )

    warm_ids = {c.chunk_id for c in result.candidates if c.warm_start}
    assert "chk_dead" not in warm_ids, "active=0 chunk must be excluded from warm-start"
    assert "chk_live" in warm_ids, "active=1 chunk must be present in warm-start"


# ===========================================================================
# (kk) CrossEncoderReranker graph expansion fires in the CE code path
# ===========================================================================

def test_kk_cross_encoder_graph_expansion_ce_path(monkeypatch):
    """CrossEncoderReranker runs graph expansion in its own code path (mocked CE model)."""
    import rag.query.reranker as reranker_module
    from rag.query.reranker import CrossEncoderReranker

    # Inject a fake CrossEncoder that returns deterministic scores
    class _FakeCE:
        def predict(self, pairs, batch_size=32):
            return [0.9 - i * 0.05 for i in range(len(pairs))]

    monkeypatch.setattr(reranker_module, "_CE_MODEL", _FakeCE())

    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(
            enabled=True, seed_k=2, per_seed_cap=2, expansion_cap_total=12),
    )
    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_d1_1", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=1, dense_count=0, warm_count=0,
            union_count_pre_cap=1, union_count_post_cap=1,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = CrossEncoderReranker().rerank(plan, candidates, {"ckb_1": conn})

    assert result.trace.graph_expansions_added >= 1, (
        "CrossEncoderReranker must run graph expansion in its own code path"
    )
    expansion_chunks = [e for e in result.evidence if e.provenance == "graph_expansion"]
    assert len(expansion_chunks) >= 1
    for ec in expansion_chunks:
        assert ec.rrf_score == 0.0
        assert ec.source_retrievers == []
        assert ec.graph_seed_chunk_id is not None


# ===========================================================================
# (ll) Reranker seed_k correctly limits which evidence chunks become seeds
# ===========================================================================

def test_ll_reranker_seed_k_limits_seeds():
    """HeuristicReranker: only evidence[:seed_k] chunks become graph seeds.

    Lower-ranked evidence chunks must never appear as graph_seed_chunk_id,
    and their exclusive neighbors must not appear in expansion results.
    """
    chunks = [
        # Higher-ranked (first in input → higher heuristic score due to rank)
        {"chunk_id": "chk_top1", "doc_id": "doc_a", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Top1"},
        {"chunk_id": "chk_top2", "doc_id": "doc_b", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Top2"},
        # Lower-ranked (later in input → lower heuristic score)
        {"chunk_id": "chk_low3", "doc_id": "doc_c", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Low3"},
        {"chunk_id": "chk_low4", "doc_id": "doc_d", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "Low4"},
        # Exclusive neighbor of top seed (chk_top1) — must appear
        {"chunk_id": "chk_nbr_top", "doc_id": "doc_e", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "NbrTop"},
        # Exclusive neighbor of low seed (chk_low3) — must NOT appear
        {"chunk_id": "chk_nbr_low", "doc_id": "doc_f", "ckb_id": "ckb_1", "chunk_index": 0, "text_norm": "NbrLow"},
    ]
    edges = [
        {"edge_id": "e_top", "from_chunk_id": "chk_top1", "to_chunk_id": "chk_nbr_top", "edge_type": "explicit"},
        {"edge_id": "e_low", "from_chunk_id": "chk_low3", "to_chunk_id": "chk_nbr_low", "edge_type": "explicit"},
    ]
    conn = _make_db(chunks, edges)

    # seed_k=2: only top-2 evidence chunks are seeds
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=True, seed_k=2, per_seed_cap=3, expansion_cap_total=12),
    )

    # Candidates ordered so chk_top1/chk_top2 receive higher heuristic rank scores
    # (all in separate docs, no proximity bonus, no bm25/dense hits → rank position decides)
    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_top1", doc_id="doc_a", ckb_id="ckb_1",
                      rrf_score=0.10, bm25_score=None, dense_score=None,
                      source_retrievers=[], warm_start=False),
            Candidate(chunk_id="chk_top2", doc_id="doc_b", ckb_id="ckb_1",
                      rrf_score=0.09, bm25_score=None, dense_score=None,
                      source_retrievers=[], warm_start=False),
            Candidate(chunk_id="chk_low3", doc_id="doc_c", ckb_id="ckb_1",
                      rrf_score=0.08, bm25_score=None, dense_score=None,
                      source_retrievers=[], warm_start=False),
            Candidate(chunk_id="chk_low4", doc_id="doc_d", ckb_id="ckb_1",
                      rrf_score=0.07, bm25_score=None, dense_score=None,
                      source_retrievers=[], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=0, dense_count=0, warm_count=0,
            union_count_pre_cap=4, union_count_post_cap=4,
            fusion_method="rrf", time_ms=5,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    seed_chunk_ids = {e.graph_seed_chunk_id for e in result.evidence if e.graph_seed_chunk_id}
    assert "chk_low3" not in seed_chunk_ids, (
        "chk_low3 is evidence rank 3 — must not be a seed when seed_k=2"
    )
    assert "chk_low4" not in seed_chunk_ids, (
        "chk_low4 is evidence rank 4 — must not be a seed when seed_k=2"
    )

    expansion_ids = {e.chunk_id for e in result.evidence if e.provenance == "graph_expansion"}
    assert "chk_nbr_low" not in expansion_ids, (
        "chk_nbr_low is only reachable from low-ranked seed chk_low3 — must not appear in expansion"
    )
    assert "chk_nbr_top" in expansion_ids, (
        "chk_nbr_top is reachable from top-ranked seed chk_top1 — must appear in expansion"
    )


# ===========================================================================
# (mm) edge_allowlist exclusion: type not in list must not be traversed
# ===========================================================================

def test_mm_edge_allowlist_excludes_explicit():
    """When 'explicit' is absent from edge_allowlist, explicit-edge neighbors are not traversed."""
    conn = _make_db(CHUNK_SPECS, EDGE_SPECS)
    seed = _make_evidence("chk_d1_1", "doc_1", rerank_rank=1)

    # allowlist excludes 'explicit' — chk_d2_0 reachable only via explicit edge e_cross
    policy = _make_graph_policy(
        seed_k=1, per_seed_cap=5, expansion_cap_total=10,
        edge_allowlist=["adjacent", "parent"],
    )

    results = expand_graph([seed], policy, {"ckb_1": conn})

    result_ids = {ec.chunk_id for ec in results}
    assert "chk_d2_0" not in result_ids, (
        "chk_d2_0 is reachable only via explicit edge — must be excluded when 'explicit' not in allowlist"
    )
    # Adjacent neighbors are still returned
    assert any(ec.edge_type == "adjacent" for ec in results), (
        "Adjacent neighbors must still be returned when 'adjacent' is in allowlist"
    )


# ===========================================================================
# (nn) Heuristic reranker silently drops candidates with no DB row
# ===========================================================================

def test_nn_reranker_db_miss_dropped():
    """HeuristicReranker silently drops candidates whose chunk_id is absent from the DB."""
    chunks = [
        {"chunk_id": "chk_real", "doc_id": "doc_1", "ckb_id": "ckb_1",
         "chunk_index": 0, "text_norm": "Real text"},
    ]
    conn = _make_db(chunks)
    plan = _make_plan(
        k_evidence=10,
        max_per_doc_post_rerank=5,
        graph_policy=_make_graph_policy(enabled=False),
    )

    candidates = CandidateSet(
        candidates=[
            Candidate(chunk_id="chk_real", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.1, bm25_score=1.0, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
            # This chunk_id does not exist in the DB
            Candidate(chunk_id="chk_ghost_zzz", doc_id="doc_1", ckb_id="ckb_1",
                      rrf_score=0.09, bm25_score=0.9, dense_score=None,
                      source_retrievers=["bm25"], warm_start=False),
        ],
        trace=RetrievalTrace(
            bm25_count=2, dense_count=0, warm_count=0,
            union_count_pre_cap=2, union_count_post_cap=2,
            fusion_method="rrf", time_ms=1,
        ),
    )

    result = HeuristicReranker().rerank(plan, candidates, {"ckb_1": conn})

    chunk_ids = [e.chunk_id for e in result.evidence]
    assert "chk_ghost_zzz" not in chunk_ids, (
        "DB-miss candidate must be silently dropped from evidence"
    )
    assert "chk_real" in chunk_ids, "DB-present candidate must remain in evidence"
    assert result.trace.output_count == 1, (
        f"output_count must reflect only scored candidates: expected 1, got {result.trace.output_count}"
    )


# ===========================================================================
# (oo) NULL text_norm (no file path) included with text_present=0 penalty
# ===========================================================================

def test_oo_null_text_norm_without_path_penalty():
    """Expansion candidate with text_norm=NULL and no text_norm_path is included
    but penalized: text_present=0.0 in the mini_rerank formula."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ckb_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL, active INTEGER DEFAULT 1,
            text_norm TEXT, text_norm_path TEXT, text_raw TEXT, text_raw_path TEXT,
            boilerplate_flag INTEGER DEFAULT 0, duplicate_of_chunk_id TEXT,
            metadata_json TEXT, heading_path_json TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE edge (
            edge_id TEXT PRIMARY KEY, ckb_id TEXT NOT NULL,
            from_chunk_id TEXT NOT NULL, to_chunk_id TEXT,
            edge_type TEXT NOT NULL, active INTEGER DEFAULT 1,
            suggested INTEGER DEFAULT 0, confidence REAL,
            provenance TEXT, evidence_json TEXT, created_at TEXT
        )
    """)
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm, metadata_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("chk_seed_oo", "doc_1", "ckb_1", 0, "Seed text",
         json.dumps({"doc_quality_score": 0.7})),
    )
    # Neighbor: text_norm=NULL, text_norm_path=NULL (no file-backed fallback)
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm, text_norm_path, metadata_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("chk_null_text", "doc_1", "ckb_1", 1, None, None,
         json.dumps({"doc_quality_score": 0.7})),
    )
    conn.execute(
        "INSERT INTO edge (edge_id, ckb_id, from_chunk_id, to_chunk_id, edge_type, active)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("e_oo", "ckb_1", "chk_seed_oo", "chk_null_text", "adjacent", 1),
    )
    conn.commit()

    seed = _make_evidence("chk_seed_oo", "doc_1", rerank_rank=1)
    policy = _make_graph_policy(seed_k=1, per_seed_cap=2, expansion_cap_total=10, mini_rerank=True)

    results = expand_graph([seed], policy, {"ckb_1": conn})

    # Chunk IS included (not silently removed) despite missing text
    assert len(results) == 1
    assert results[0].chunk_id == "chk_null_text"
    assert results[0].text_norm == "", "NULL text_norm with no path must be resolved to empty string"

    # text_present=0.0 penalises the score:
    # 0.40*(1/(1+1)) + 0.20*0.7 + 0.25*1.0 (adjacent) + 0.15*0.0 (no text) = 0.59
    expected = 0.40 * (1.0 / 2) + 0.20 * 0.7 + 0.25 * 1.0 + 0.15 * 0.0
    assert abs(results[0].mini_rerank_score - expected) < 1e-9, (
        f"NULL text_norm must penalize score to {expected}, got {results[0].mini_rerank_score}"
    )
