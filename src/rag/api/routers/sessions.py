"""Sessions + query endpoints (CP-API-05)."""

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from ...db.connection import get_db
from ...db.ops_session import (
    load_and_deserialize_session,
    save_session,
    delete_session,
)
from ...query.session import create_session, SessionCreationError
from ... import main as rag_main
from ..models import CreateSessionRequest, QueryRequest, QueryResponse, SessionInfo

router = APIRouter()

_NOT_FOUND_MARKER = "Not found in selected sources"
_RETRY_SCORE_THRESHOLD = 4.0


def _should_retry(turn) -> bool:
    """Return True when the model stochastically emitted NOT_FOUND despite strong evidence.

    Only fires when:
    - The pre-generation gate did NOT flag not-found (evidence was deemed present)
    - The model still output the exact not-found phrase
    - The top rerank score is >= 4.0 (clear stochastic failure, not a genuine miss)
    """
    if turn.not_found_decision.is_not_found:
        return False
    final_text = turn.verified.final_text.strip()
    if final_text not in {_NOT_FOUND_MARKER + ".", _NOT_FOUND_MARKER}:
        return False
    top_score = (
        turn.evidence.evidence[0].rerank_score
        if turn.evidence and turn.evidence.evidence
        else -999.0
    )
    return top_score >= _RETRY_SCORE_THRESHOLD


def _session_info(session) -> SessionInfo:
    return SessionInfo(
        session_id=session.session_id,
        ckb_ids=session.ckb_ids,
        answer_mode=session.answer_mode,
        turn_count=session.turn_count,
        created_at=session.created_at,
        last_updated_at=session.last_updated_at,
    )


@router.post("/sessions", response_model=SessionInfo, status_code=201)
def create_session_endpoint(body: CreateSessionRequest, request: Request):
    ckb_config = request.app.state.ckb_config
    rag_config = request.app.state.rag_config
    base_dir = ckb_config.ckb_base_dir

    # Validate all ckb_ids exist
    for cid in body.ckb_ids:
        if not (base_dir / cid / "data.db").exists():
            raise HTTPException(status_code=404, detail=f"CKB {cid!r} not found")

    try:
        session = create_session(body.ckb_ids, body.answer_mode, ckb_config.runtime, rag_config)  # runtime dict + RAGConfig object per session.py line 177
    except SessionCreationError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    db_path = base_dir / body.ckb_ids[0] / "data.db"
    conn = get_db(db_path)
    try:
        save_session(conn, session)
    finally:
        conn.close()

    with request.app.state.session_index_lock:
        request.app.state.session_index[session.session_id] = body.ckb_ids

    return _session_info(session)


@router.get("/sessions/{session_id}", response_model=SessionInfo)
def get_session_endpoint(session_id: str, request: Request):
    ckb_config = request.app.state.ckb_config

    with request.app.state.session_index_lock:
        ckb_ids = request.app.state.session_index.get(session_id)
    if ckb_ids is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")

    db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
    conn = get_db(db_path)
    try:
        session = load_and_deserialize_session(conn, session_id)
    finally:
        conn.close()

    if session is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
    return _session_info(session)


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session_endpoint(session_id: str, request: Request):
    ckb_config = request.app.state.ckb_config

    with request.app.state.session_index_lock:
        ckb_ids = request.app.state.session_index.get(session_id)
    if ckb_ids is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")

    db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
    conn = get_db(db_path)
    try:
        delete_session(conn, session_id)
    finally:
        conn.close()

    with request.app.state.session_index_lock:
        request.app.state.session_index.pop(session_id, None)


@router.post("/sessions/{session_id}/query")
async def query_endpoint(session_id: str, body: QueryRequest, request: Request):
    ckb_config = request.app.state.ckb_config
    rag_config = request.app.state.rag_config

    with request.app.state.session_index_lock:
        ckb_ids = request.app.state.session_index.get(session_id)
    if ckb_ids is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")

    db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
    text = body.text

    if not body.stream:
        # --- Non-streaming path ---
        conn = get_db(db_path)
        try:
            session = load_and_deserialize_session(conn, session_id)
            if session is None:
                raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")
            bm25_stores = {cid: request.app.state.bm25_cache.get(cid) for cid in ckb_ids}
            turn = rag_main.query(text, session, ckb_config, rag_config, bm25_stores=bm25_stores)
            save_session(conn, session)
        finally:
            conn.close()

        return QueryResponse(
            answer=turn.verified.final_text,
            citations=[dataclasses.asdict(c) for c in turn.bundle.citation_index],
            not_found=turn.not_found_decision.is_not_found,
            turn_number=session.turn_count,
            timings_ms=turn.step_timings_ms,
            retry=_should_retry(turn),
        )

    # --- SSE streaming path ---
    # Load session (close conn immediately after)
    conn = get_db(db_path)
    session = load_and_deserialize_session(conn, session_id)
    conn.close()
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    error: list = []
    turn_result: list = []

    def cb(token: str) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, token)

    async def run_query() -> None:
        try:
            result = await loop.run_in_executor(
                None,
                lambda: rag_main.query(text, session, ckb_config, rag_config, token_callback=cb, bm25_stores={cid: request.app.state.bm25_cache.get(cid) for cid in ckb_ids}),
            )
            turn_result.append(result)
        except Exception as exc:
            error.append(exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    _bg_task = asyncio.create_task(run_query())

    async def event_generator():
        while True:
            token = await queue.get()
            if token is None:
                break
            yield {"event": "token", "data": json.dumps({"text": token})}

        if error:
            yield {"event": "error", "data": json.dumps({"detail": str(error[0])})}
            return

        t = turn_result[0]
        gen_conn = get_db(db_path)
        try:
            save_session(gen_conn, session)
        finally:
            gen_conn.close()

        payload = {
            "answer": t.verified.final_text,
            "citations": [dataclasses.asdict(c) for c in t.bundle.citation_index],
            "not_found": t.not_found_decision.is_not_found,
            "turn_number": session.turn_count,
            "timings_ms": t.step_timings_ms,
            "retry": _should_retry(t),
        }
        yield {"event": "done", "data": json.dumps(payload)}

    return EventSourceResponse(event_generator())


@router.get("/sessions/{session_id}/turns")
def list_turns(session_id: str, request: Request):
    ckb_config = request.app.state.ckb_config

    with request.app.state.session_index_lock:
        ckb_ids = request.app.state.session_index.get(session_id)
    if ckb_ids is None:
        raise HTTPException(status_code=404, detail=f"Session {session_id!r} not found")

    db_path = ckb_config.ckb_base_dir / ckb_ids[0] / "data.db"
    conn = get_db(db_path)
    try:
        rows = conn.execute("""
            SELECT turn_number, raw_query, final_answer_text, created_at
            FROM turn_trace
            WHERE session_id = ?
            ORDER BY turn_number ASC
        """, (session_id,)).fetchall()
    finally:
        conn.close()

    return [
        {"turn_number": r[0], "query": r[1], "answer": r[2], "created_at": r[3]}
        for r in rows
    ]
