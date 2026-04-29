"""Full system end-to-end test for CP-21.

Multi-URL ingest → multi-turn conversational QA → add-later ingest → re-query.

Mock strategy:
    - basic_fetch: mocked — returns fixture HTML bytes per URL
    - Ollama embed: REAL (snowflake-arctic-embed2:568m)
    - Ollama generate: REAL (from rag_config.models.generation.model_id)
    - Cross-encoder: REAL if available; heuristic fallback engages automatically
    - Qdrant: REAL (local embedded, temp dir per module)
    - SQLite: REAL (temp dir per module)
    - BM25: REAL (built from actual fixture chunk text during ingest)

Test ordering:
    - test_a: ingest counts (module fixture setup)
    - test_b–test_e: shared conversation_session, must run a→b→c→d→e in order
    - test_f: add-later ingest (modifies shared e2e_env CKB state)
    - test_g–test_j: run after test_f; create fresh sessions each time
"""

import dataclasses
import hashlib
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from rag.config import load_ckb_config, load_rag_config
from rag.main import create_ckb, ingest, query
from rag.models.fetch import FetchResult

# ---------------------------------------------------------------------------
# Skip guard — entire module requires a reachable Ollama instance
# ---------------------------------------------------------------------------

def _ollama_reachable() -> bool:
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable — skipping CP-21 E2E tests",
)

# ---------------------------------------------------------------------------
# Fixture file mapping
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cp21"

INITIAL_URLS = [
    "http://fixture.local/doc1",
    "http://fixture.local/doc2",
    "http://fixture.local/doc3",
    "http://fixture.local/doc4",
    "http://fixture.local/doc5",
]

ADD_LATER_URLS = [
    "http://fixture.local/doc6",
    "http://fixture.local/doc7",
]

_URL_TO_FIXTURE: dict = {
    "http://fixture.local/doc1": FIXTURES_DIR / "doc1.html",
    "http://fixture.local/doc2": FIXTURES_DIR / "doc2.html",
    "http://fixture.local/doc3": FIXTURES_DIR / "doc3.html",
    "http://fixture.local/doc4": FIXTURES_DIR / "doc4.html",
    "http://fixture.local/doc5": FIXTURES_DIR / "doc5.html",
    "http://fixture.local/doc6": FIXTURES_DIR / "doc6.html",
    "http://fixture.local/doc7": FIXTURES_DIR / "doc7.html",
}


def _mock_fetch(url, *args, **kwargs):
    """Return a FetchResult from the cp21 fixture directory."""
    b = _URL_TO_FIXTURE[url].read_bytes()
    return FetchResult(
        status_code=200,
        content_bytes=b,
        headers={"content-type": "text/html; charset=utf-8"},
        url_final=url,
        content_hash=hashlib.sha256(b).hexdigest(),
        etag=None,
        last_modified=None,
    )


# ---------------------------------------------------------------------------
# Module-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def e2e_env(tmp_path_factory):
    """Create + ingest the initial 5-URL CKB once for all tests in this module."""
    base_dir = tmp_path_factory.mktemp("cp21_ckb")
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=base_dir)
    rag_config = load_rag_config()
    ckb_id = "cp21_test"

    create_ckb(ckb_id, "CP-21 E2E Test CKB", ckb_config)

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result = ingest(ckb_id, INITIAL_URLS, ckb_config)

    yield ckb_id, ckb_config, rag_config, result

    shutil.rmtree(base_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def conversation_session(e2e_env):
    """Single SessionState shared across tests b/c/d/e to accumulate multi-turn state."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    from rag.query.session import create_session

    runtime = {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)}
    return create_session([ckb_id], "short", runtime, rag_config)


def _fresh_session(e2e_env):
    """Helper: create a fresh session pointing at the temp CKB dir."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    from rag.query.session import create_session
    runtime = {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)}
    return create_session([ckb_id], "short", runtime, rag_config)


# ---------------------------------------------------------------------------
# Tests a–e: initial ingest + multi-turn conversation
# ---------------------------------------------------------------------------

def test_a_ingest_counts(e2e_env):
    """Ingest completes with correct source counts, chunk counts, and CKB marked ready."""
    ckb_id, ckb_config, rag_config, result = e2e_env

    # All 5 initial URLs must succeed (no failures, no skips)
    assert result.status == "completed"
    assert result.sources_failed == 0
    assert result.sources_skipped == 0
    assert result.sources_ok + result.sources_degraded == 5

    # Rich fixtures (700-1100 words each) must produce ≥ 3 chunks per doc → ≥ 15 total.
    # This catches the case where content is too thin to be a meaningful test corpus.
    assert result.total_chunks >= 15, (
        f"Expected ≥15 chunks from 5 rich docs, got {result.total_chunks}. "
        "Check fixture content length."
    )

    # CKB build_status must be "ready" (readiness.check_readiness passed)
    from rag.db.connection import get_db
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id=?", (ckb_id,)
    ).fetchone()
    conn.close()
    assert row["build_status"] == "ready"


def test_b_turn1_factual(e2e_env, conversation_session):
    """Turn 1: factual BM25 query.

    Checks:
    - not_found=False (topic is in corpus)
    - verification status in {pass, revised}
    - answer is non-empty
    - turn_count incremented to 1
    - all 8 step timings present and non-negative
    - BM25 AND dense retrieval both contributed candidates (hybrid working)
    - at least one citation ID (D#.C# format) appears in the verified answer
    - evidence list is non-empty
    """
    ckb_id, ckb_config, rag_config, _ = e2e_env
    session = conversation_session

    turn1 = query(
        "What is BM25 and how does it rank documents?",
        session,
        ckb_config,
        rag_config,
    )

    # Core correctness
    assert turn1.not_found_decision.is_not_found is False
    assert turn1.verified.status in ("pass", "revised")
    assert turn1.answer.final_text != ""
    assert session.turn_count == 1

    # All 8 pipeline step timing keys must be present and non-negative
    expected_keys = {"understand", "plan", "retrieve", "rerank", "notfound",
                     "package", "generate", "verify"}
    assert expected_keys <= set(turn1.step_timings_ms.keys())
    assert all(v >= 0 for v in turn1.step_timings_ms.values())

    # --- Hybrid retrieval: BOTH BM25 and dense must have contributed ---
    # This catches regressions where one retriever is silently broken.
    assert turn1.candidates.trace.bm25_count >= 1, (
        f"BM25 returned 0 candidates — hybrid retrieval broken. "
        f"Retrieval trace: {turn1.candidates.trace}"
    )
    assert turn1.candidates.trace.dense_count >= 1, (
        f"Dense retrieval returned 0 candidates. "
        f"Retrieval trace: {turn1.candidates.trace}"
    )

    # --- Evidence: at least one chunk must have been reranked and packaged ---
    assert len(turn1.evidence.evidence) >= 1, "No evidence chunks after reranking"
    assert len(turn1.bundle.evidence_blocks) >= 1, "No evidence blocks packaged"

    # --- Citation format: D#.C# must appear in the final answer text ---
    # This is the core E2E property of a citation-first RAG system.
    # If citations are missing, the grounding instruction is broken.
    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn1.verified.final_text)
    assert citation_match is not None, (
        f"No citation (D#.C# format) found in verified answer. "
        f"Answer: {turn1.verified.final_text[:300]!r}"
    )


def test_c_turn2_warmstart(e2e_env, conversation_session):
    """Turn 2: follow-up query fires warm-start from Turn 1 citations."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    session = conversation_session  # already at turn_count == 1

    turn2 = query(
        "Tell me more about the ranking formula",
        session,
        ckb_config,
        rag_config,
    )

    assert session.turn_count == 2
    assert turn2.answer.final_text != ""
    assert turn2.verified.status in ("pass", "revised", "downgraded", "not_found")

    # Warm-start must have fired if Turn 1 produced citations
    if session.last_turn_anchors.last_cited_chunk_ids:
        assert turn2.candidates.trace.warm_count > 0, (
            f"Turn 1 cited {len(session.last_turn_anchors.last_cited_chunk_ids)} chunks "
            f"but Turn 2 warm_count=0. Warm-start not working."
        )

    # last_turn_anchors must be updated after Turn 2 (cited doc IDs recorded)
    assert isinstance(session.last_turn_anchors.last_cited_doc_ids, list)
    assert isinstance(session.last_turn_anchors.last_cited_chunk_ids, list)


def test_d_turn3_multi_entity(e2e_env, conversation_session):
    """Turn 3: multi-entity query — not_found=False, session state accumulates."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    session = conversation_session  # already at turn_count == 2

    turn3 = query(
        "Compare BM25 and dense retrieval methods used since 2019",
        session,
        ckb_config,
        rag_config,
    )

    assert session.turn_count == 3
    assert turn3.answer.final_text != ""
    # Both topics are in the corpus: not_found must not fire
    assert turn3.not_found_decision.is_not_found is False

    # "2019" is a DATE entity that en_core_web_sm reliably detects.
    # Guard: if spaCy is absent (graceful fallback → entities=[]), skip NER assertion.
    if turn3.qur.entities:
        assert len(turn3.qur.entities) >= 1
        # Session entity_registry should accumulate entities across turns
        assert len(session.entity_registry) >= 1, (
            f"Entities detected by understanding step ({turn3.qur.entities}) "
            f"but entity_registry is empty after {session.turn_count} turns"
        )

    # Topic stack must be a valid list after 3 turns
    assert isinstance(session.topic_stack, list), "topic_stack must be a list"
    # entity_registry must be a valid list (even if empty without spaCy)
    assert isinstance(session.entity_registry, list), "entity_registry must be a list"

    # Not-found decision structure must always be well-formed (4 signals computed)
    assert isinstance(turn3.not_found_decision.fired_signals, list)
    assert isinstance(turn3.not_found_decision.signal_values, dict)
    assert len(turn3.not_found_decision.signal_values) == 4, (
        f"Expected 4 not-found signals, got: {turn3.not_found_decision.signal_values.keys()}"
    )


def test_e_turn_traces_persisted(e2e_env, conversation_session):
    """Turn traces: exactly 3 rows with turn_number [1, 2, 3] after 3 turns."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    session = conversation_session  # at turn_count == 3

    from rag.db.connection import get_db
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    rows = conn.execute(
        "SELECT turn_number FROM turn_trace WHERE session_id=? ORDER BY turn_number",
        (session.session_id,),
    ).fetchall()
    conn.close()

    assert len(rows) == 3, f"Expected 3 turn_trace rows, got {len(rows)}"
    assert [r["turn_number"] for r in rows] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Tests f–g: add-later ingest + re-query
# ---------------------------------------------------------------------------

def test_f_add_later_ingest(e2e_env):
    """Add-later ingest: originals skipped (unchanged hash), doc6+doc7 processed."""
    ckb_id, ckb_config, rag_config, _ = e2e_env

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_fetch):
        result2 = ingest(ckb_id, INITIAL_URLS + ADD_LATER_URLS, ckb_config)

    # Original 5 URLs have unchanged content → all skipped
    assert result2.sources_skipped == len(INITIAL_URLS), (
        f"Expected {len(INITIAL_URLS)} skipped (unchanged), got {result2.sources_skipped}"
    )
    # Both new URLs must succeed (no failures)
    assert result2.sources_failed == 0
    assert result2.sources_ok + result2.sources_degraded >= len(ADD_LATER_URLS)

    # New chunks must have been inserted (doc6+doc7 are rich enough for ≥ 3 chunks each)
    assert result2.total_chunks >= 6, (
        f"Expected ≥6 new chunks from doc6+doc7, got {result2.total_chunks}"
    )


def test_g_requery_after_add_later(e2e_env):
    """Fresh session after add-later: RAG-topic answer retrieved (doc5 in initial ingest)."""
    ckb_id, ckb_config, rag_config, _ = e2e_env
    session = _fresh_session(e2e_env)

    turn = query(
        "What is retrieval-augmented generation?",
        session,
        ckb_config,
        rag_config,
    )

    assert turn.answer.final_text != ""
    assert turn.not_found_decision.is_not_found is False
    assert session.turn_count == 1


# ---------------------------------------------------------------------------
# Tests h–j: additional capability coverage (post-add-later CKB state)
# ---------------------------------------------------------------------------

def test_h_out_of_corpus_query_graceful(e2e_env):
    """Pipeline handles an out-of-domain query gracefully — completes without crash.

    The not-found decision machinery must:
    - Compute all 4 signals (structure check)
    - Return a valid (possibly degraded) answer rather than raising

    With a query about mitochondria against an IR/RAG corpus, at least 2 of 4
    not-found signals should fire (low lexical coverage + flat rerank confidence).
    """
    session = _fresh_session(e2e_env)
    ckb_id, ckb_config, rag_config, _ = e2e_env

    turn = query(
        "How do mitochondria produce ATP through oxidative phosphorylation?",
        session,
        ckb_config,
        rag_config,
    )

    # Pipeline must complete: verified result present with valid status
    assert turn.verified is not None
    assert turn.verified.status in ("pass", "revised", "downgraded", "not_found")
    assert turn.verified.final_text != ""

    # Not-found signal structure must be correct regardless of whether gate fired.
    assert isinstance(turn.not_found_decision.fired_signals, list)
    assert isinstance(turn.not_found_decision.signal_values, dict)
    # All 4 signals are always computed (none are skipped in the rebuilt gate)
    always_present = {"thin_retrieval", "low_lexical_coverage", "weak_bm25_anchoring", "flat_rerank_confidence"}
    assert always_present <= set(turn.not_found_decision.signal_values.keys()), (
        f"Expected always-present signals {always_present}, "
        f"got: {set(turn.not_found_decision.signal_values.keys())}"
    )
    # All signal values must be floats and non-negative.
    # thin_retrieval stores a raw candidate count (not a ratio), so no upper-bound check.
    ratio_signals = {"low_lexical_coverage", "weak_bm25_anchoring", "flat_rerank_confidence"}
    for k, v in turn.not_found_decision.signal_values.items():
        assert isinstance(v, float), f"Signal {k} value must be float, got {type(v)}"
        assert v >= 0.0, f"Signal {k} value {v} is negative"
        if k in ratio_signals:
            assert v <= 1.0, f"Signal {k} ratio value {v} out of [0, 1]"

    # Core capability: an out-of-corpus query must be handled gracefully.
    # The system can surface "not found" via two paths:
    #   (a) the AND gate fires (is_not_found=True), or
    #   (b) the LLM self-reports "Not found" when evidence is irrelevant.
    # Either path is correct. If NEITHER fires, the system is hallucinating an answer
    # about mitochondria from an IR/RAG corpus — that is a hard failure.
    not_found_handled = (
        turn.not_found_decision.is_not_found is True
        or "not found" in turn.verified.final_text.lower()
        or turn.verified.status == "not_found"
    )
    assert not_found_handled, (
        f"Out-of-corpus biology query was not handled gracefully — "
        f"system appears to have generated an answer about mitochondria from an IR/RAG corpus. "
        f"is_not_found={turn.not_found_decision.is_not_found}, "
        f"status={turn.verified.status!r}, "
        f"answer: {turn.verified.final_text[:300]!r}"
    )


def test_i_create_ckb_idempotent(tmp_path):
    """create_ckb() is idempotent: calling twice on the same ckb_id must not raise.

    Uses an isolated temp dir (not e2e_env) so the shared CKB state is not disturbed.
    Per spec: "Idempotent: safe to call multiple times on the same ckb_id.
    (upsert_ckb handles existing rows; create_all_tables uses IF NOT EXISTS.)"

    The second call resets build_status to 'building' — this is the documented behaviour
    of upsert_ckb (caller must follow create_ckb with ingest() to reach 'ready' again).
    The idempotency guarantee is: no crash, deterministic path, row still present.
    """
    import dataclasses as _dc
    iso_config = _dc.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "idem_test"

    # First call — must succeed
    db_path_first = create_ckb(ckb_id, "Idempotency Test CKB", iso_config)
    assert db_path_first == tmp_path / ckb_id / "data.db"

    # Second call on same ckb_id — must not raise
    db_path_second = create_ckb(ckb_id, "Idempotency Test CKB (second call)", iso_config)

    # Path must be deterministic (same on both calls)
    assert db_path_second == db_path_first

    # CKB row must still exist with a valid build_status
    from rag.db.connection import get_db
    conn = get_db(db_path_second)
    row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id=?", (ckb_id,)
    ).fetchone()
    conn.close()
    assert row is not None, "CKB row missing after second create_ckb() call"
    assert row["build_status"] in ("building", "ready", "failed"), (
        f"Unexpected build_status after second create_ckb(): '{row['build_status']}'"
    )


def test_j_add_later_doc7_content_queryable(e2e_env):
    """After add-later ingest, doc7 content (query understanding) is retrievable.

    This tests that the add-later ingest actually indexed the new content
    into BM25 and Qdrant — not just recorded it in SQLite.
    doc7 contains unique vocabulary: 'query expansion', 'disambiguation',
    'intent detection' that does not appear in the initial 5 docs.
    """
    session = _fresh_session(e2e_env)
    ckb_id, ckb_config, rag_config, _ = e2e_env

    turn = query(
        "What techniques are used for query expansion and disambiguation in information retrieval?",
        session,
        ckb_config,
        rag_config,
    )

    # doc7 contains exactly this vocabulary — answer should be found
    assert turn.not_found_decision.is_not_found is False, (
        f"Query about doc7 content returned not_found=True. "
        f"Signals fired: {turn.not_found_decision.fired_signals}. "
        f"Check that add-later ingest correctly rebuilt BM25 and Qdrant indexes."
    )
    assert turn.answer.final_text != ""
    assert turn.verified.status in ("pass", "revised")
    assert session.turn_count == 1

    # Verify the answer was grounded in retrieved chunks (not hallucinated)
    assert len(turn.evidence.evidence) >= 1
    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn.verified.final_text)
    assert citation_match is not None, (
        f"No citation found in answer about doc7 content. "
        f"Answer: {turn.verified.final_text[:300]!r}"
    )
