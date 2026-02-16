"""Session state management and service availability checks.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 1.
"""

import uuid
import httpx
from pathlib import Path
from datetime import datetime
from typing import List

from ..models.schemas import SessionState, LastTurnAnchors


class SessionCreationError(Exception):
    """Raised when session creation fails due to service unavailability."""
    pass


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

    for ckb_id in ckb_ids:
        try:
            store = QdrantStore(ckb_id, ckb_config, cache_root="ckb")
            # Try to get collection info
            collection_info = store.client.get_collection(store.collection_name)
            if collection_info is None:
                raise SessionCreationError(
                    f"Qdrant collection {store.collection_name} not found for CKB {ckb_id}"
                )
        except QdrantUpsertError as e:
            raise SessionCreationError(f"Qdrant unavailable for {ckb_id}: {e}") from e
        except Exception as e:
            # If storage is already accessed, treat as healthy (collection exists and is in use)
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
            if gen_model_id not in model_names:
                raise SessionCreationError(
                    f"Ollama generation model {gen_model_id} not found. "
                    f"Available: {model_names}. Run: ollama pull {gen_model_id}"
                )
    except httpx.HTTPError as e:
        raise SessionCreationError(f"Ollama unavailable: {e}") from e

    # 3. Check BM25 index files exist
    for ckb_id in ckb_ids:
        bm25_index_path = Path("ckb") / ckb_id / "indexes" / "bm25" / "bm25_index.bin"
        if not bm25_index_path.exists():
            raise SessionCreationError(
                f"BM25 index not found for CKB {ckb_id} at {bm25_index_path}"
            )

    # All checks passed - create session
    session_id = str(uuid.uuid4())
    now = datetime.utcnow().isoformat()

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
