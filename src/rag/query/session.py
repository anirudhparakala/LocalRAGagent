"""Session state management and service availability checks.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 1.
Per CP-19: update_session added.
"""

import dataclasses
import logging
import sqlite3
import threading
import time
import uuid
import httpx
from pathlib import Path
from datetime import datetime, timezone
from typing import List, TYPE_CHECKING

from ..db.connection import get_db

from ..models.schemas import EntityEntry, LastTurnAnchors, SessionState, TopicEntry
from ..config import _resolve_ckb_base

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..models.turn import TurnResult


_MAX_TOPIC_STACK = 5
_MAX_ENTITY_REGISTRY = 200


def _model_name_matches(config_name: str, available_names: list) -> bool:
    """Check if config_name matches any entry in available_names.

    Matching rules (applied in order, first match wins):
    1. Exact string match
    2. Strip ':latest' suffix from available name, then exact match
    3. config_name is a prefix of an available name up to the next ':'
       (e.g. "qwen2.5:7b-instruct" matches "qwen2.5:7b-instruct:q4_k_m")
    """
    for name in available_names:
        if name == config_name:
            return True
        # Strip :latest suffix
        stripped = name[:-7] if name.endswith(":latest") else name
        if stripped == config_name:
            return True
        # Prefix match on base tag (everything before the second colon)
        if name.startswith(config_name + ":"):
            return True
    return False


def update_session(session: SessionState, turn_result: "TurnResult", raw_text: str) -> None:
    """Update SessionState in place from a completed TurnResult.

    Mutation order (per spec):
    1. topic_stack — append new TopicEntry, evict oldest if > 5
    2. entity_registry — update existing or add new EntityEntry
    3. last_turn_anchors.last_cited_chunk_ids
    4. last_turn_anchors.last_cited_doc_ids
    5. last_turn_anchors.last_outline
    6. turn_count += 1  (done last so reads above use the old count + 1)
    7. last_updated_at
    """
    new_turn_number = session.turn_count + 1

    # 1. topic_stack
    topic_phrase = turn_result.qur.standalone_query
    entity_mentions = [e.canonical for e in turn_result.qur.entities]
    session.topic_stack.append(
        TopicEntry(
            turn_number=new_turn_number,
            topic_phrase=topic_phrase,
            entity_mentions=entity_mentions,
        )
    )
    while len(session.topic_stack) > _MAX_TOPIC_STACK:
        session.topic_stack.pop(0)

    # 2. entity_registry
    for em in turn_result.qur.entities:
        em_canonical_lower = em.canonical.lower()
        found = False
        for reg_entry in session.entity_registry:
            if reg_entry.canonical.lower() == em_canonical_lower:
                reg_entry.last_seen_turn = new_turn_number
                # Accumulate cross-turn alternative spans (not the first-occurrence span)
                if em.span not in reg_entry.aliases:
                    reg_entry.aliases.append(em.span)
                found = True
                break
        if not found and len(session.entity_registry) < _MAX_ENTITY_REGISTRY:
            session.entity_registry.append(
                EntityEntry(
                    canonical=em.canonical,
                    aliases=[],  # first-occurrence span intentionally not added
                    first_seen_turn=new_turn_number,
                    last_seen_turn=new_turn_number,
                )
            )
        # else: at limit — skip (no eviction, no data loss on existing entries)

    # 3. last_cited_chunk_ids
    session.last_turn_anchors.last_cited_chunk_ids = [
        e.chunk_id for e in turn_result.bundle.citation_index
    ]

    # 4. last_cited_doc_ids (insertion-order dedup)
    session.last_turn_anchors.last_cited_doc_ids = list(
        dict.fromkeys(e.doc_id for e in turn_result.bundle.citation_index)
    )

    # 5. last_outline — serialize AnswerOutlineMap to plain dict
    session.last_turn_anchors.last_outline = dataclasses.asdict(turn_result.answer.outline_map)

    # 6. turn_count (done last — all reads above used turn_count + 1 explicitly)
    session.turn_count += 1

    # 7. last_updated_at
    session.last_updated_at = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


class SessionCreationError(Exception):
    """Raised when session creation fails due to service unavailability."""
    pass


def _sample_qdrant_chunk_ids(store, n: int) -> List[str]:
    """Scroll up to n points from the Qdrant collection, return chunk_id from payload."""
    try:
        points, _ = store.client.scroll(store.collection_name, limit=n, with_payload=True)
        return [p.payload.get("chunk_id", "") for p in points if p.payload.get("chunk_id")]
    except Exception:
        return []


def _count_matching_chunk_ids(conn: sqlite3.Connection, chunk_ids: List[str]) -> int:
    """Return count of chunk_ids that exist in SQLite chunk table."""
    if not chunk_ids:
        return 0
    placeholders = ",".join("?" * len(chunk_ids))
    row = conn.execute(
        f"SELECT COUNT(*) FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchone()
    return row[0] if row else 0


def create_session(
    ckb_ids: List[str],
    answer_mode: str,
    ckb_config: dict,
    rag_config: dict,
) -> SessionState:
    """Create a new session with service availability checks.

    Per CP-07 config routing table: needs both ckb_config and rag_config.

    Service availability checks (hard failures):
    - Qdrant: collection exists for each CKB (from ckb_config.embedding)
    - Ollama generation model: model exists (from rag_config.models.generation)
    - BM25: index file exists for each CKB (from ckb_config.bm25)

    Args:
        ckb_ids: List of CKB IDs to query
        answer_mode: "short" or "long"
        ckb_config: CKBConfig.runtime dict
        rag_config: RAGConfig dict (retrieval_profiles_v1)

    Returns:
        Initialized SessionState

    Raises:
        SessionCreationError: If any required service is unavailable
    """
    # 1. Check Qdrant health and collections
    from ..index.qdrant_store import QdrantStore, QdrantUpsertError

    ckb_base = _resolve_ckb_base(ckb_config)

    for ckb_id in ckb_ids:
        try:
            store = QdrantStore(ckb_id, ckb_config, base_dir=ckb_base)
            collection_info = store.client.get_collection(store.collection_name)
            if collection_info is None:
                raise SessionCreationError(
                    f"Qdrant collection {store.collection_name} not found for CKB {ckb_id}"
                )

            # Spot-check: sample up to 20 chunk_ids from Qdrant, verify they exist in SQLite.
            # Resolve the DB path with an existence check first so get_db never creates a file
            # (benchmark CKBs are named <ckb_id>/<ckb_id>.db rather than data.db).
            db_path = None
            for candidate in (ckb_base / ckb_id / "data.db", ckb_base / ckb_id / f"{ckb_id}.db"):
                if candidate.exists():
                    db_path = candidate
                    break
            if db_path is not None:
                db_conn = get_db(db_path)
                try:
                    sample = _sample_qdrant_chunk_ids(store, n=20)
                    if sample:
                        found = _count_matching_chunk_ids(db_conn, sample)
                        match_rate = found / len(sample)
                        if match_rate < 0.80:
                            raise SessionCreationError(
                                f"CKB {ckb_id!r}: Qdrant index is stale "
                                f"({match_rate:.0%} of sampled chunk IDs exist in SQLite). "
                                f"Re-ingest this CKB to resync."
                            )
                finally:
                    db_conn.close()

        except SessionCreationError:
            raise
        except QdrantUpsertError as e:
            raise SessionCreationError(f"Qdrant unavailable for {ckb_id}: {e}") from e
        except Exception as e:
            if "already accessed" in str(e).lower():
                continue
            raise SessionCreationError(f"Qdrant check failed for {ckb_id}: {e}") from e

    # 2. Check Ollama generation model availability
    # Access RAGConfig attributes (rag_config is RAGConfig dataclass, not dict)
    gen_model_id = rag_config.models.get("generation", {}).get("model_id")
    if not gen_model_id:
        raise SessionCreationError("No generation model_id in rag_config")

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get("http://localhost:11434/api/tags")
            response.raise_for_status()
            data = response.json()
            models = data.get("models", [])
            model_names = [m.get("name") for m in models]
            if not _model_name_matches(gen_model_id, model_names):
                raise SessionCreationError(
                    f"Ollama generation model {gen_model_id} not found. "
                    f"Available: {model_names}. Run: ollama pull {gen_model_id}"
                )
    except httpx.HTTPError as e:
        raise SessionCreationError(f"Ollama unavailable: {e}") from e

    # 2b. Warmup generation model (fire-and-forget in background thread).
    # Do NOT block session creation — warmup can take 30s+ on CPU-offloaded models.
    gen_cfg = rag_config.models.get("generation", {})
    if gen_cfg.get("warmup_on_session_start", False):
        host = gen_cfg.get("host", "http://localhost:11434")
        payload = {
            "model": gen_model_id,
            "prompt": "hello",
            "stream": False,
            "options": {"num_predict": 1},
        }

        def _warmup():
            try:
                t0 = time.time()
                with httpx.Client(timeout=httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=5.0)) as client:
                    client.post(f"{host}/api/generate", json=payload)
                log.info("Generation model warmed up in %dms", int((time.time() - t0) * 1000))
            except Exception as e:
                log.warning("Warmup failed (background): %s", e)

        threading.Thread(target=_warmup, daemon=True).start()

    # 3. Check BM25 index files exist
    for ckb_id in ckb_ids:
        bm25_index_path = ckb_base / ckb_id / "indexes" / "bm25" / "bm25_index.bin"
        if not bm25_index_path.exists():
            raise SessionCreationError(
                f"BM25 index not found for CKB {ckb_id} at {bm25_index_path}"
            )

    # All checks passed - create session
    session_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    return SessionState(
        session_id=session_id,
        ckb_ids=ckb_ids,
        answer_mode=answer_mode,
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=0,
        created_at=now,
        last_updated_at=now,
    )
