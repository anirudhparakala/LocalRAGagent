"""CP-HRD2 tests: session deserialization round-trip.

Per spec_patch_hardening.md §CP-HRD2 §3.
"""

import json
import sqlite3

import pytest

from rag.db.schema import create_all_tables
from rag.db.ops_session import (
    save_session,
    load_session,
    deserialize_session,
    load_and_deserialize_session,
)
from rag.models.schemas import (
    SessionState,
    TopicEntry,
    EntityEntry,
    LastTurnAnchors,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA foreign_keys=ON")
    create_all_tables(c)
    return c


def _minimal_session(session_id: str = "sess_001") -> SessionState:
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
        created_at="2026-01-01T00:00:00",
        last_updated_at="2026-01-01T00:00:00",
    )


# ---------------------------------------------------------------------------
# Test 1: Round-trip — fresh session (flat fields only)
# ---------------------------------------------------------------------------

def test_roundtrip_fresh_session(conn):
    session = _minimal_session("sess_fresh")
    save_session(conn, session)

    row = load_session(conn, "sess_fresh")
    result = deserialize_session(row)

    assert result is not None
    assert result.session_id == "sess_fresh"
    assert result.ckb_ids == ["ckb_a"]
    assert result.answer_mode == "short"
    assert result.turn_count == 0
    assert result.created_at == "2026-01-01T00:00:00"


# ---------------------------------------------------------------------------
# Test 2: Round-trip — populated session with nested objects
# ---------------------------------------------------------------------------

def test_roundtrip_populated_session(conn):
    session = SessionState(
        session_id="sess_pop",
        ckb_ids=["ckb_a", "ckb_b"],
        answer_mode="long",
        topic_stack=[
            TopicEntry(turn_number=1, topic_phrase="query one", entity_mentions=["Entity A"]),
            TopicEntry(turn_number=2, topic_phrase="query two", entity_mentions=["Entity B", "Entity C"]),
        ],
        entity_registry=[
            EntityEntry(canonical="Entity A", aliases=["A", "a"], first_seen_turn=1, last_seen_turn=1),
            EntityEntry(canonical="Entity B", aliases=[], first_seen_turn=2, last_seen_turn=2),
            EntityEntry(canonical="Entity C", aliases=["C alias"], first_seen_turn=2, last_seen_turn=2),
        ],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=["chk_001", "chk_002"],
            last_cited_doc_ids=["doc_001"],
            last_outline={"units": [{"citation_ids": ["D1.C1"]}]},
        ),
        turn_count=2,
        created_at="2026-01-01T10:00:00",
        last_updated_at="2026-01-01T10:05:00",
    )
    save_session(conn, session)

    result = deserialize_session(load_session(conn, "sess_pop"))

    assert result is not None
    assert len(result.topic_stack) == 2
    assert result.topic_stack[0].topic_phrase == "query one"
    assert result.topic_stack[1].entity_mentions == ["Entity B", "Entity C"]
    assert len(result.entity_registry) == 3
    assert result.entity_registry[0].aliases == ["A", "a"]
    assert result.last_turn_anchors.last_cited_chunk_ids == ["chk_001", "chk_002"]
    assert result.last_turn_anchors.last_outline == {"units": [{"citation_ids": ["D1.C1"]}]}
    assert result.turn_count == 2


# ---------------------------------------------------------------------------
# Test 3: None on missing session
# ---------------------------------------------------------------------------

def test_none_on_missing_session(conn):
    result = load_and_deserialize_session(conn, "nonexistent_id")
    assert result is None


# ---------------------------------------------------------------------------
# Test 4: None on corrupt JSON
# ---------------------------------------------------------------------------

def test_none_on_corrupt_json(conn):
    conn.execute(
        "INSERT INTO session (session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("sess_corrupt", "2026-01-01", "2026-01-01", '["ckb_a"]', "short", "not-json"),
    )
    conn.commit()
    result = deserialize_session(load_session(conn, "sess_corrupt"))
    assert result is None


# ---------------------------------------------------------------------------
# Test 5: None on partial data (empty JSON object, missing required keys)
# ---------------------------------------------------------------------------

def test_none_on_partial_data(conn):
    conn.execute(
        "INSERT INTO session (session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        ("sess_empty", "2026-01-01", "2026-01-01", '["ckb_a"]', "short", "{}"),
    )
    conn.commit()
    result = deserialize_session(load_session(conn, "sess_empty"))
    assert result is None


# ---------------------------------------------------------------------------
# Test 6: load_and_deserialize_session convenience wrapper
# ---------------------------------------------------------------------------

def test_load_and_deserialize_convenience(conn):
    session = _minimal_session("sess_conv")
    save_session(conn, session)

    result = load_and_deserialize_session(conn, "sess_conv")
    assert result is not None
    assert result.session_id == "sess_conv"
