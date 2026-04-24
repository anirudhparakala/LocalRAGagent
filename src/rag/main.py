"""Top-level programmatic API facade for the RAG system.

Per CP-21 specification.

Exposes three public functions:
    create_ckb()  — initialise a CKB directory and SQLite schema
    ingest()      — ingest URLs into a CKB
    query()       — execute one conversational query turn

All three are thin wrappers that delegate to existing modules and add no
business logic of their own.  Callers own the SessionState lifecycle across
multi-turn conversations.
"""

import logging
from pathlib import Path
from typing import Callable, List, Optional

from .config import CKBConfig, RAGConfig
from .db.connection import get_db
from .db.schema import create_all_tables
from .db.ops_ingest_run import upsert_ckb
from .index.bm25_store import BM25Store
from .index.qdrant_store import QdrantStore
from .ingest.orchestrator import run_ingest, IngestResult
from .models.schemas import SessionState
from .models.turn import TurnResult
from .query.pipeline import answer_query

log = logging.getLogger(__name__)


def create_ckb(
    ckb_id: str,
    ckb_name: str,
    config: CKBConfig,
) -> Path:
    """Create CKB directory structure and initialise schema.

    Idempotent — safe to call multiple times on the same ckb_id; does not reset a ready CKB.
    (upsert_ckb handles existing rows; create_all_tables uses IF NOT EXISTS.)
    Does NOT start an ingest run — call ingest() separately.

    Steps:
      1. db_path = config.ckb_base_dir / ckb_id / "data.db"
      2. db_path.parent.mkdir(parents=True, exist_ok=True)
      3. conn = get_db(db_path)
      4. create_all_tables(conn)
      5. upsert_ckb(conn, ckb_id, ckb_name)
      6. conn.close()
      7. return db_path

    Args:
        ckb_id:   CKB identifier.
        ckb_name: Human-readable name for this CKB.
        config:   CKBConfig controlling the storage root.

    Returns:
        Path to the SQLite database file.

    Raises:
        OSError: if the directory cannot be created.
    """
    db_path = config.ckb_base_dir / ckb_id / "data.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_db(db_path)
    try:
        create_all_tables(conn)
        upsert_ckb(conn, ckb_id, ckb_name)
    finally:
        conn.close()
    log.debug("CKB %s initialised at %s", ckb_id, db_path)
    return db_path


def ingest(
    ckb_id: str,
    urls: List[str],
    config: CKBConfig,
    ckb_name: Optional[str] = None,
) -> IngestResult:
    """Ingest a list of URLs into a CKB.

    Thin wrapper around orchestrator.run_ingest(). Delegates entirely;
    returns the IngestResult unchanged. Re-ingest (changed content) and
    add-later (new URLs mixed with existing ones) are both handled
    transparently inside the orchestrator's lookup-before-insert logic.

    Args:
        ckb_id:    CKB identifier.
        urls:      List of URLs to ingest. May overlap with previously ingested URLs.
        config:    CKBConfig object.
        ckb_name:  Optional human-readable name; defaults to ckb_id when None.

    Returns:
        IngestResult — status, source counts, total_chunks, sources_skipped.
    """
    return run_ingest(ckb_id, urls, config, ckb_name)


def query(
    raw_text: str,
    session: SessionState,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    token_callback: Optional[Callable[[str], None]] = None,
    bm25_store: Optional[BM25Store] = None,
) -> TurnResult:
    """Execute one query turn against the CKB.

    Session lifecycle (multi-turn): the caller creates a SessionState once
    via `create_session()` (from `rag.query.session`) and passes the same
    object on every turn. The session is mutated in place inside
    answer_query() Step 9 (updates topic_stack, entity_registry,
    last_turn_anchors, turn_count). Pass the same session object to the
    next call for the next turn.

    Per-call resource management: a fresh SQLite connection, BM25Store, and
    QdrantStore are opened on every call and closed before returning. This
    is safe for single-threaded use and avoids stale handles across turns.

    Steps:
      1. ckb_id = session.ckb_ids[0]
      2. db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
      3. conn = get_db(db_path)
      4. bm25_store.load() — soft degrade to dense-only on failure
      5. qdrant_store.ensure_collection() — hard failure if Qdrant unavailable
      6. answer_query() — always close qdrant_store + conn in finally block
      7. return TurnResult

    Args:
        raw_text:        Raw user query string.
        session:         SessionState (create_session() result). Mutated in place.
        ckb_config:      CKBConfig (controls DB path, BM25 path, Qdrant path).
        rag_config:      RAGConfig (retrieval + generation parameters).
        token_callback:  Optional streaming token callback forwarded to generator.

    Returns:
        TurnResult with all step outputs and step_timings_ms.

    Raises:
        Any exception from QdrantStore.ensure_collection() (hard failure per §7.2).
        All other exceptions from answer_query() propagate unchanged.
    """
    ckb_id = session.ckb_ids[0]
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)

    try:
        if bm25_store is None:
            bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
            try:
                bm25_store.load()
            except Exception:
                log.warning("BM25 index load failed for %s — dense-only retrieval", ckb_id)
                bm25_store = None

        qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        qdrant_store.ensure_collection()
        # Hard failure if Qdrant unavailable — exception propagates to caller.

        try:
            result = answer_query(
                raw_text,
                session,
                ckb_config,
                rag_config,
                {ckb_id: bm25_store},
                qdrant_store,
                conn,
                token_callback,
            )
        finally:
            qdrant_store.close()
    finally:
        conn.close()

    return result
