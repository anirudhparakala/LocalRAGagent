"""Session + turn_trace CRUD operations.

Per CP-19, docs/plan.md.
"""

import dataclasses
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Optional

from ..models.schemas import SessionState, TopicEntry, EntityEntry, LastTurnAnchors


def save_session(conn: sqlite3.Connection, session: SessionState) -> None:
    """Upsert session row (INSERT OR REPLACE). Serializes full SessionState to state_json."""
    state_json = json.dumps(dataclasses.asdict(session))
    conn.execute(
        """
        INSERT OR REPLACE INTO session
            (session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            session.session_id,
            session.created_at,
            session.last_updated_at,
            json.dumps(session.ckb_ids),
            session.answer_mode,
            state_json,
        ),
    )
    conn.commit()


def load_session(conn: sqlite3.Connection, session_id: str) -> Optional[dict]:
    """Load session row as raw dict (state_json unparsed). Returns None if not found."""
    row = conn.execute(
        "SELECT session_id, created_at, updated_at, selected_ckb_ids_json, answer_mode, state_json"
        " FROM session WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    return {
        "session_id": row[0],
        "created_at": row[1],
        "updated_at": row[2],
        "selected_ckb_ids_json": row[3],
        "answer_mode": row[4],
        "state_json": row[5],
    }


def save_turn_trace(conn: sqlite3.Connection, row: dict) -> None:
    """INSERT into turn_trace. row keys match all 17 DDL columns exactly."""
    conn.execute(
        """
        INSERT INTO turn_trace (
            trace_id, session_id, turn_number, created_at,
            raw_query, standalone_query, intent_label,
            plan_json, candidates_top_m_json, reranked_top_k_json,
            context_included_ids_json, context_dropped_ids_json,
            final_answer_text, citations_used_json,
            verification_status, verification_issues_json, timings_json
        ) VALUES (
            :trace_id, :session_id, :turn_number, :created_at,
            :raw_query, :standalone_query, :intent_label,
            :plan_json, :candidates_top_m_json, :reranked_top_k_json,
            :context_included_ids_json, :context_dropped_ids_json,
            :final_answer_text, :citations_used_json,
            :verification_status, :verification_issues_json, :timings_json
        )
        """,
        row,
    )
    conn.commit()


def deserialize_session(row: Optional[dict]) -> Optional[SessionState]:
    """Reconstruct SessionState from a load_session() row dict.

    Parses state_json and rebuilds all nested dataclasses.
    Returns None if row is None or state_json is missing/corrupt.

    Args:
        row: dict returned by load_session(). May be None (session not found).

    Returns:
        SessionState if deserialization succeeds, None otherwise.
    """
    if row is None:
        return None
    try:
        data = json.loads(row["state_json"])
    except (KeyError, json.JSONDecodeError):
        return None

    try:
        return SessionState(
            session_id=data["session_id"],
            ckb_ids=data["ckb_ids"],
            answer_mode=data["answer_mode"],
            topic_stack=[TopicEntry(**t) for t in data.get("topic_stack", [])],
            entity_registry=[EntityEntry(**e) for e in data.get("entity_registry", [])],
            last_turn_anchors=LastTurnAnchors(**data.get("last_turn_anchors", {})),
            turn_count=data.get("turn_count", 0),
            created_at=data.get("created_at", ""),
            last_updated_at=data.get("last_updated_at", ""),
        )
    except (KeyError, TypeError):
        return None


def load_and_deserialize_session(
    conn: sqlite3.Connection,
    session_id: str,
) -> Optional[SessionState]:
    """Load and deserialize a session in one call.

    Returns SessionState if found and valid, None otherwise.
    """
    return deserialize_session(load_session(conn, session_id))


def delete_session(conn: sqlite3.Connection, session_id: str) -> bool:
    """DELETE session and its turn_trace rows. Returns True if deleted, False if not found."""
    conn.execute("DELETE FROM turn_trace WHERE session_id = ?", (session_id,))
    cursor = conn.execute("DELETE FROM session WHERE session_id = ?", (session_id,))
    conn.commit()
    return cursor.rowcount > 0


def prune_old_traces(conn: sqlite3.Connection, retention_days: int) -> int:
    """DELETE turn_trace rows where created_at < (now - retention_days). Returns deleted count."""
    cutoff = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=retention_days)).isoformat()
    cursor = conn.execute(
        "DELETE FROM turn_trace WHERE created_at < ?",
        (cutoff,),
    )
    conn.commit()
    return cursor.rowcount


def cleanup_expired_sessions(conn: sqlite3.Connection, timeout_minutes: int) -> int:
    """DELETE session rows where updated_at < (now - timeout_minutes). Returns deleted count."""
    cutoff = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=timeout_minutes)).isoformat()
    cursor = conn.execute(
        "DELETE FROM session WHERE updated_at < ?",
        (cutoff,),
    )
    conn.commit()
    return cursor.rowcount
