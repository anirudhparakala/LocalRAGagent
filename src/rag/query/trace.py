"""Turn trace persistence for Phase 2 Step 9.

Per CP-19, docs/plan.md.
"""

import dataclasses
import json
import sqlite3
import uuid
from datetime import datetime, timezone

from ..db.ops_session import save_turn_trace
from ..models.turn import TurnResult


def persist_turn_trace(
    conn: sqlite3.Connection,
    session_id: str,
    turn_number: int,
    raw_text: str,
    turn_result: TurnResult,
) -> str:
    """Insert a turn_trace row. Returns the generated trace_id (uuid4)."""
    trace_id = str(uuid.uuid4())

    # Top-20 candidates by rrf_score descending
    top20 = sorted(
        turn_result.candidates.candidates,
        key=lambda c: c.rrf_score,
        reverse=True,
    )[:20]

    row = {
        "trace_id": trace_id,
        "session_id": session_id,
        "turn_number": turn_number,
        "created_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
        "raw_query": raw_text,
        "standalone_query": turn_result.qur.standalone_query,
        "intent_label": turn_result.qur.intent_label,
        "plan_json": json.dumps(dataclasses.asdict(turn_result.plan)),
        "candidates_top_m_json": json.dumps(
            [{"chunk_id": c.chunk_id, "rrf_score": c.rrf_score} for c in top20]
        ),
        "reranked_top_k_json": json.dumps(
            [
                {
                    "chunk_id": e.chunk_id,
                    "rerank_score": e.rerank_score,
                    "rerank_rank": e.rerank_rank,
                }
                for e in turn_result.evidence.evidence
            ]
        ),
        "context_included_ids_json": json.dumps(
            [e.chunk_id for e in turn_result.bundle.citation_index]
        ),
        "context_dropped_ids_json": json.dumps(turn_result.bundle.trace.dropped_chunk_ids),
        "final_answer_text": turn_result.verified.final_text,
        "citations_used_json": json.dumps(
            [
                {
                    "citation_id": e.citation_id,
                    "chunk_id": e.chunk_id,
                    "doc_id": e.doc_id,
                }
                for e in turn_result.bundle.citation_index
            ]
        ),
        "verification_status": turn_result.verified.status,
        "verification_issues_json": json.dumps(
            [dataclasses.asdict(i) for i in turn_result.verified.issues]
        ),
        "timings_json": json.dumps(turn_result.step_timings_ms),
    }

    save_turn_trace(conn, row)
    return trace_id
