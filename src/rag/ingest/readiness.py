"""CKB readiness check.

Per CP-14 / PHASE1_CKB_BUILD_SPEC.md §22.
"""

import logging
import sqlite3
from pathlib import Path

from ..config import CKBConfig

logger = logging.getLogger(__name__)


def check_readiness(
    conn: sqlite3.Connection,
    ckb_id: str,
    config: CKBConfig,
    cache_root: str = "ckb",
) -> bool:
    """Check if a CKB is ready for querying.

    Five checks — ALL must pass for True. Logs which check(s) fail at INFO level.

    Checks (§22):
    1. ≥1 viable doc indexed (active=1, quality_tier != 'FAILED')
    2. chunk_count ≥ config.runtime["readiness"]["min_chunks"]
    3. Qdrant artifacts directory exists
    4. BM25 index binary exists
    5. Manifest file written (any manifest_*.json)

    Args:
        conn: SQLite connection
        ckb_id: CKB identifier
        config: CKB configuration object
        cache_root: Base directory for storage (default: "ckb")

    Returns:
        True if all five checks pass, False otherwise (non-raising).
    """
    all_passed = True

    try:
        # Check 1: ≥1 viable doc indexed
        cursor = conn.execute(
            "SELECT COUNT(*) FROM doc WHERE ckb_id=? AND active=1 AND quality_tier != 'FAILED'",
            (ckb_id,)
        )
        viable_doc_count = cursor.fetchone()[0]
        if viable_doc_count < 1:
            logger.info(
                "Readiness check FAILED [viable_docs]: CKB %s has %d viable docs (need ≥1)",
                ckb_id, viable_doc_count
            )
            all_passed = False

        # Check 2: chunk_count ≥ min_chunks
        min_chunks = config.runtime.get("readiness", {}).get("min_chunks", 1)
        cursor = conn.execute(
            "SELECT COUNT(*) FROM chunk WHERE ckb_id=? AND active=1",
            (ckb_id,)
        )
        active_chunk_count = cursor.fetchone()[0]
        if active_chunk_count < min_chunks:
            logger.info(
                "Readiness check FAILED [chunk_count]: CKB %s has %d active chunks (need ≥%d)",
                ckb_id, active_chunk_count, min_chunks
            )
            all_passed = False

        # Check 3: Qdrant artifacts directory exists
        qdrant_path = Path(cache_root, ckb_id, "qdrant")
        if not qdrant_path.exists():
            logger.info(
                "Readiness check FAILED [qdrant_artifacts]: %s does not exist",
                qdrant_path
            )
            all_passed = False

        # Check 4: BM25 index binary exists
        bm25_path = Path(cache_root, ckb_id, "indexes", "bm25", "bm25_index.bin")
        if not bm25_path.exists():
            logger.info(
                "Readiness check FAILED [bm25_artifacts]: %s does not exist",
                bm25_path
            )
            all_passed = False

        # Check 5: Manifest file written
        manifest_dir = Path(cache_root, ckb_id, "manifest")
        if not any(manifest_dir.glob("manifest_*.json")):
            logger.info(
                "Readiness check FAILED [manifest]: no manifest_*.json in %s",
                manifest_dir
            )
            all_passed = False

    except Exception as e:
        logger.error("Readiness check raised an exception for CKB %s: %s", ckb_id, e)
        return False

    if all_passed:
        logger.info("Readiness check PASSED for CKB %s", ckb_id)

    return all_passed
