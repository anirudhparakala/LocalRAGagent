"""Full Phase 2 single-turn query pipeline.

Per CP-18, docs/plan.md.
Wires Steps 2→3→4→5→not_found→6→7→8 sequentially and returns TurnResult.
"""

import dataclasses
import sqlite3
import time
import logging
from typing import Callable, Dict, List, Optional

from ..config import CKBConfig, RAGConfig
from ..index.bm25_store import BM25Store
from ..index.qdrant_store import QdrantStore
from ..models.schemas import (
    AnswerOutlineMap,
    ContextBundle,
    NotFoundDecision,
    VerifiedAnswerResult,
)
from ..models.turn import TurnResult
from ..db.ops_session import save_session
from .generator import generate_answer
from .not_found import evaluate_not_found, prefetch_chunk_texts
from .packager import package_context
from .planner import build_retrieval_plan
from .reranker import rerank
from .retriever import retrieve_candidates
from .session import update_session
from .trace import persist_turn_trace
from .understanding import understand_query
from .verifier import verify_answer

log = logging.getLogger(__name__)


def answer_query(
    raw_text: str,
    session,  # SessionState
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    bm25_stores: Dict[str, BM25Store],
    qdrant_stores: List[QdrantStore],
    conns: Dict[str, sqlite3.Connection],
    token_callback: Optional[Callable[[str], None]] = None,
) -> TurnResult:
    """Execute the full single-turn Phase 2 pipeline.

    Steps 2→3→4→5→not_found→6→7→8 sequentially.
    Callers own initialisation of bm25_stores, qdrant_stores, and conns.

    Args:
        raw_text: Raw user query string.
        session: SessionState (create_session() result).
        ckb_config: CKBConfig dataclass.
        rag_config: RAGConfig dataclass.
        bm25_stores: Dict keyed by ckb_id → BM25Store.
        qdrant_stores: List of QdrantStore instances, one per CKB.
        conns: Dict keyed by ckb_id → sqlite3.Connection.
        token_callback: Optional streaming token callback for generator.

    Returns:
        TurnResult with all step outputs and step_timings_ms.
    """
    step_timings: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Step 2 — Query Understanding
    # ------------------------------------------------------------------
    t0 = time.time()
    qur = understand_query(raw_text, session)
    step_timings["understand"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 3 — Retrieval Plan
    # ------------------------------------------------------------------
    t0 = time.time()
    plan = build_retrieval_plan(qur, session, rag_config)
    step_timings["plan"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 4 — Candidate Retrieval
    # NOTE: pass ckb_config.runtime (dict); retrieve_candidates uses dict .get() access
    # ------------------------------------------------------------------
    t0 = time.time()
    candidates = retrieve_candidates(
        plan, bm25_stores, qdrant_stores, conns, ckb_config.runtime
    )
    step_timings["retrieve"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 5 — Reranking (graph expansion called internally when enabled)
    # ------------------------------------------------------------------
    t0 = time.time()
    evidence = rerank(plan, candidates, conns)
    step_timings["rerank"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Not-found gate (between Steps 5 and 6)
    # ------------------------------------------------------------------
    t0 = time.time()
    chunk_ids = [e.chunk_id for e in evidence.evidence]
    chunk_texts = prefetch_chunk_texts(conns, chunk_ids)
    not_found_decision = evaluate_not_found(
        evidence,
        qur,
        rag_config.early_exits_and_not_found_policy,
        chunk_texts,
        candidate_count=len(candidates.candidates),
    )
    step_timings["notfound"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 6 — Context Packaging
    # ------------------------------------------------------------------
    t0 = time.time()
    bundle = package_context(evidence, plan, conns, rag_config)
    step_timings["package"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 7 — Generation
    # ------------------------------------------------------------------
    t0 = time.time()
    answer, _ = generate_answer(bundle, session, rag_config, not_found_decision, token_callback)
    step_timings["generate"] = int((time.time() - t0) * 1000)

    # ------------------------------------------------------------------
    # Step 8 — Verification (skipped when is_not_found=True)
    # ------------------------------------------------------------------
    if not_found_decision.is_not_found:
        verified = VerifiedAnswerResult(
            final_text=answer.final_text,
            outline_map=answer.outline_map,
            status="not_found",
            issues=[],
            revision_count=0,
        )
        step_timings["verify"] = 0
    else:
        t0 = time.time()
        verified = verify_answer(answer, bundle, session, rag_config)
        step_timings["verify"] = int((time.time() - t0) * 1000)

    has_degraded = any(e.quality_tier == "degraded" for e in evidence.evidence)
    verified = dataclasses.replace(verified, has_degraded_evidence=has_degraded)

    turn_result = TurnResult(
        qur=qur,
        plan=plan,
        candidates=candidates,
        evidence=evidence,
        not_found_decision=not_found_decision,
        bundle=bundle,
        answer=answer,
        verified=verified,
        step_timings_ms=step_timings,
    )

    # ------------------------------------------------------------------
    # Step 9 — Session update + turn trace persistence
    # Failures here must NOT crash the pipeline; TurnResult is returned regardless.
    # ------------------------------------------------------------------
    try:
        update_session(session, turn_result, raw_text)        # mutates session in place
        primary_conn = conns[session.ckb_ids[0]]
        save_session(primary_conn, session)
        persist_turn_trace(primary_conn, session.session_id, session.turn_count, raw_text, turn_result)
    except Exception:
        log.warning("Step 9 persistence failed; returning TurnResult anyway", exc_info=True)

    return turn_result
