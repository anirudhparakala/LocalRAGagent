"""CP-HRD4 tests: datetime.utcnow() deprecation.

Per spec_patch_hardening.md §CP-HRD4 §Tests.
"""

import sqlite3
import warnings
from datetime import datetime, timedelta, timezone

import pytest

from rag.db.schema import create_all_tables
from rag.db.ops_session import prune_old_traces, cleanup_expired_sessions, save_session
from rag.query.session import update_session
from rag.query.trace import persist_turn_trace
from rag.models.schemas import (
    SessionState,
    TopicEntry,
    EntityEntry,
    LastTurnAnchors,
    QueryUnderstandingResult,
    TimeHints,
    RetrievalPlan,
    QueryForms,
    HardFilters,
    Exclusions,
    SoftBoosts,
    Budgets,
    FusionConfig,
    RerankConfig,
    CoverageConfig,
    GraphPolicyConfig,
    CandidateSet,
    RetrievalTrace,
    RerankedEvidenceList,
    RerankTrace,
    NotFoundDecision,
    ContextBundle,
    BundleTrace,
    GeneratedAnswer,
    AnswerOutlineMap,
    GenerationTrace,
    VerifiedAnswerResult,
    CitationEntry,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _in_mem_conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    create_all_tables(c)
    return c


def _naive_now() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _minimal_session(session_id: str = "s1") -> SessionState:
    return SessionState(
        session_id=session_id,
        ckb_ids=["ckb_a"],
        answer_mode="short",
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=0,
        created_at=_naive_now(),
        last_updated_at=_naive_now(),
    )


def _minimal_turn_result():
    """Build the minimal TurnResult required by update_session and persist_turn_trace."""
    from rag.models.turn import TurnResult

    qur = QueryUnderstandingResult(
        standalone_query="test query",
        intent_label="factual",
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
    plan = RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="test query",
            dense_query="test query",
            expanded_terms=[],
            must_have_terms=[],
        ),
        hard_filters=HardFilters(
            ckb_ids=["ckb_a"],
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
            k_rerank_in=75,
            k_evidence=10,
            max_per_doc_post_rerank=2,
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
        intent_label="factual",
    )
    candidates = CandidateSet(
        candidates=[],
        trace=RetrievalTrace(
            bm25_count=0,
            dense_count=0,
            warm_count=0,
            union_count_pre_cap=0,
            union_count_post_cap=0,
            fusion_method="rrf",
            time_ms=5,
        ),
    )
    evidence = RerankedEvidenceList(
        evidence=[],
        trace=RerankTrace(
            model_used="heuristic_fallback",
            batch_size=0,
            rerank_time_ms=5,
            cache_hits=0,
            input_count=0,
            output_count=0,
            graph_expansions_added=0,
            graph_expansion_time_ms=0,
        ),
    )
    not_found = NotFoundDecision(
        is_not_found=False,
        fired_signals=[],
        signal_values={},
        partial_answer_possible=False,
    )
    bundle = ContextBundle(
        grounding_instructions="Answer only from provided sources.",
        query_block="test query",
        evidence_blocks=[],
        citation_index=[],
        trace=BundleTrace(
            evidence_token_count=50,
            overhead_token_count=10,
            total_prompt_tokens=60,
            ctx_evidence_ratio_actual=0.5,
            time_ms=5,
        ),
    )
    outline = AnswerOutlineMap(units=[])
    answer = GeneratedAnswer(
        final_text="answer text",
        outline_map=outline,
        generation_trace=GenerationTrace(
            model_id="test", prompt_tokens=0, completion_tokens=0,
            time_ms=0, temperature=0.1,
        ),
    )
    verified = VerifiedAnswerResult(
        final_text="answer text",
        outline_map=outline,
        status="pass",
        issues=[],
        revision_count=0,
    )
    return TurnResult(
        qur=qur,
        plan=plan,
        candidates=candidates,
        evidence=evidence,
        not_found_decision=not_found,
        bundle=bundle,
        answer=answer,
        verified=verified,
        step_timings_ms={
            "understand": 1, "plan": 1, "retrieve": 1, "rerank": 1,
            "notfound": 1, "package": 1, "generate": 1, "verify": 1,
        },
    )


# ---------------------------------------------------------------------------
# Zero DeprecationWarnings checks
# ---------------------------------------------------------------------------

def test_no_deprecation_update_session():
    session = _minimal_session("s_upd")
    turn_result = _minimal_turn_result()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        update_session(session, turn_result, "test query")
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


def test_no_deprecation_persist_turn_trace():
    conn = _in_mem_conn()
    # Need a session row first (FK)
    session = _minimal_session("s_trace")
    save_session(conn, session)
    turn_result = _minimal_turn_result()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        persist_turn_trace(conn, "s_trace", 1, "test query", turn_result)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


def test_no_deprecation_prune_old_traces():
    conn = _in_mem_conn()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prune_old_traces(conn, retention_days=30)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


def test_no_deprecation_cleanup_expired_sessions():
    conn = _in_mem_conn()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cleanup_expired_sessions(conn, timeout_minutes=120)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


def test_no_deprecation_graph_builder():
    from rag.models.chunk import ChunkRecord
    from rag.ingest.graph_builder import build_graph
    from rag.config import CKBConfig

    config = CKBConfig(
        config_version="v1",
        runtime={"graph": {"add_adjacency_edges": True, "add_parent_edges": True}},
    )
    chunks = [
        ChunkRecord(
            chunk_id="chk_001",
            ckb_id="ckb_a",
            doc_id="doc_001",
            chunk_index=0,
            chunk_type="paragraph",
            text_norm="hello world",
            text_raw="hello world",
            heading_path=[],
            active=True,
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=None,
            end_offset=None,
            token_estimate=5,
        ),
        ChunkRecord(
            chunk_id="chk_002",
            ckb_id="ckb_a",
            doc_id="doc_001",
            chunk_index=1,
            chunk_type="paragraph",
            text_norm="second chunk",
            text_raw="second chunk",
            heading_path=[],
            active=True,
            page=None,
            element_index_start=1,
            element_index_end=1,
            start_offset=None,
            end_offset=None,
            token_estimate=3,
        ),
    ]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        edges = build_graph(chunks, config)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"
    assert len(edges) > 0  # at least one adjacency edge produced


try:
    import spacy
    spacy.load("en_core_web_sm")
    spacy_available = True
except Exception:
    spacy_available = False


@pytest.mark.skipif(not spacy_available, reason="spaCy en_core_web_sm not available")
def test_no_deprecation_spacy_matcher():
    from rag.models.chunk import ChunkRecord
    from rag.ingest.edge_extractors.spacy_matcher import extract_spacy_edges
    from rag.config import CKBConfig

    config = CKBConfig(config_version="v1", runtime={})
    chunk = ChunkRecord(
        chunk_id="chk_spacy",
        ckb_id="ckb_a",
        doc_id="doc_001",
        chunk_index=0,
        chunk_type="paragraph",
        text_norm="See Section 3.2 for more details.",
        text_raw="See Section 3.2 for more details.",
        heading_path=[],
        active=True,
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=None,
        end_offset=None,
        token_estimate=8,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        extract_spacy_edges([chunk], config)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


def test_no_deprecation_pattern_matcher():
    from rag.models.chunk import ChunkRecord
    from rag.ingest.edge_extractors.pattern_matcher import extract_pattern_edges
    from rag.config import CKBConfig

    config = CKBConfig(config_version="v1", runtime={})
    chunk = ChunkRecord(
        chunk_id="chk_pat",
        ckb_id="ckb_a",
        doc_id="doc_001",
        chunk_index=0,
        chunk_type="paragraph",
        text_norm="See https://doi.org/10.1234/example for reference.",
        text_raw="See https://doi.org/10.1234/example for reference.",
        heading_path=[],
        active=True,
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=None,
        end_offset=None,
        token_estimate=10,
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        extract_pattern_edges([chunk], config)
    dep_warnings = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep_warnings == [], f"Got DeprecationWarnings: {dep_warnings}"


# ---------------------------------------------------------------------------
# Cutoff regression tests
# ---------------------------------------------------------------------------

def test_prune_old_traces_cutoff_correctness():
    """Traces older than retention_days are deleted; fresh ones are kept."""
    conn = _in_mem_conn()

    # Insert session (FK required)
    session = _minimal_session("s_prune")
    save_session(conn, session)

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    old_created = (now - timedelta(days=2)).isoformat()
    new_created = now.isoformat()

    conn.execute(
        "INSERT INTO turn_trace (trace_id, session_id, turn_number, created_at,"
        " raw_query, standalone_query, intent_label, plan_json, candidates_top_m_json,"
        " reranked_top_k_json, context_included_ids_json, context_dropped_ids_json,"
        " final_answer_text, citations_used_json, verification_status,"
        " verification_issues_json, timings_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("trace_old", "s_prune", 1, old_created,
         "q", "q", "factual", "{}", "[]", "[]", "[]", "[]",
         "ans", "[]", "pass", "[]", "{}"),
    )
    conn.execute(
        "INSERT INTO turn_trace (trace_id, session_id, turn_number, created_at,"
        " raw_query, standalone_query, intent_label, plan_json, candidates_top_m_json,"
        " reranked_top_k_json, context_included_ids_json, context_dropped_ids_json,"
        " final_answer_text, citations_used_json, verification_status,"
        " verification_issues_json, timings_json)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("trace_new", "s_prune", 2, new_created,
         "q2", "q2", "factual", "{}", "[]", "[]", "[]", "[]",
         "ans2", "[]", "pass", "[]", "{}"),
    )
    conn.commit()

    deleted = prune_old_traces(conn, retention_days=1)
    assert deleted == 1

    remaining = conn.execute("SELECT trace_id FROM turn_trace").fetchall()
    trace_ids = [r[0] for r in remaining]
    assert "trace_old" not in trace_ids
    assert "trace_new" in trace_ids


def test_cleanup_expired_sessions_cutoff_correctness():
    """Sessions expired beyond timeout_minutes are deleted; fresh ones are kept."""
    conn = _in_mem_conn()

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    old_updated = (now - timedelta(minutes=120)).isoformat()
    new_updated = now.isoformat()

    conn.execute(
        "INSERT INTO session (session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json)"
        " VALUES (?,?,?,?,?,?)",
        ("sess_old", old_updated, old_updated, '["ckb_a"]', "short", '{"session_id":"sess_old","ckb_ids":["ckb_a"],"answer_mode":"short","topic_stack":[],"entity_registry":[],"last_turn_anchors":{"last_cited_chunk_ids":[],"last_cited_doc_ids":[],"last_outline":null},"turn_count":0,"created_at":"","last_updated_at":""}'),
    )
    conn.execute(
        "INSERT INTO session (session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json)"
        " VALUES (?,?,?,?,?,?)",
        ("sess_new", new_updated, new_updated, '["ckb_a"]', "short", '{"session_id":"sess_new","ckb_ids":["ckb_a"],"answer_mode":"short","topic_stack":[],"entity_registry":[],"last_turn_anchors":{"last_cited_chunk_ids":[],"last_cited_doc_ids":[],"last_outline":null},"turn_count":0,"created_at":"","last_updated_at":""}'),
    )
    conn.commit()

    deleted = cleanup_expired_sessions(conn, timeout_minutes=60)
    assert deleted == 1

    remaining = conn.execute("SELECT session_id FROM session").fetchall()
    session_ids = [r[0] for r in remaining]
    assert "sess_old" not in session_ids
    assert "sess_new" in session_ids
