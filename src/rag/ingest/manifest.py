"""Manifest generation for Phase 1 ingest.

Per CP-13 / PHASE1_CKB_BUILD_SPEC.md §3.4.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def write_manifest(
    conn: sqlite3.Connection,
    ckb_id: str,
    ingest_run_id: str,
    config,
    stats: dict,
) -> Path:
    """Write manifest JSON for a completed ingest run.

    Queries the chunk table for aggregate counts, then writes the full
    manifest JSON (§3.4 required fields + bm25/embedding metadata) to
    ckb/{ckb_id}/manifest/manifest_{ingest_run_id}.json.

    Args:
        conn: SQLite connection (for chunk aggregate queries)
        ckb_id: CKB identifier
        ingest_run_id: Ingest run identifier
        config: CKBConfig with runtime settings
        stats: Orchestrator-provided stats dict with keys:
               total_sources, ok_count, degraded_count, failed_count,
               duplicate_count, total_time_ms, bm25_time_ms

    Returns:
        Path to the written manifest file
    """
    # Compute DB-derived chunk aggregate counts
    total_chunks_indexed = conn.execute(
        "SELECT COUNT(*) FROM chunk "
        "WHERE ckb_id=? AND active=1 "
        "AND duplicate_of_chunk_id IS NULL "
        "AND (boilerplate_flag IS NULL OR boilerplate_flag=0)",
        (ckb_id,),
    ).fetchone()[0]

    total_chunks_skipped_dedup = conn.execute(
        "SELECT COUNT(*) FROM chunk "
        "WHERE ckb_id=? AND duplicate_of_chunk_id IS NOT NULL",
        (ckb_id,),
    ).fetchone()[0]

    total_chunks_skipped_boilerplate = conn.execute(
        "SELECT COUNT(*) FROM chunk "
        "WHERE ckb_id=? AND boilerplate_flag=1",
        (ckb_id,),
    ).fetchone()[0]

    manifest_stats = dict(stats)
    manifest_stats["total_chunks_indexed"] = total_chunks_indexed
    manifest_stats["total_chunks_skipped_dedup"] = total_chunks_skipped_dedup
    manifest_stats["total_chunks_skipped_boilerplate"] = total_chunks_skipped_boilerplate

    # Derive Qdrant collection name using same sanitization as QdrantStore
    model_id = config.runtime["embedding"]["model_id"]
    dim = config.runtime["embedding"]["dim"]
    safe_model_id = model_id.replace("/", "_").replace(":", "_")
    collection_name = f"chunks_{safe_model_id}_{dim}_v1"

    # BM25 paths (CWD-relative per ADR-0004 D3)
    bm25_index_path = f"ckb/{ckb_id}/indexes/bm25/bm25_index.bin"
    bm25_docmap_path = f"ckb/{ckb_id}/indexes/bm25/bm25_docmap.json"

    manifest = {
        "manifest_version": "1.0",
        "ckb_id": ckb_id,
        "ingest_run_id": ingest_run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_version": config.config_version,
        "resolved_config": config.runtime,
        "embedding": {
            "model_id": model_id,
            "dim": dim,
        },
        "qdrant": {
            "collection_name": collection_name,
        },
        "bm25": {
            "algorithm": config.runtime["bm25"]["algorithm"],
            "k1": config.runtime["bm25"]["k1"],
            "b": config.runtime["bm25"]["b"],
            "index_path": bm25_index_path,
            "docmap_path": bm25_docmap_path,
        },
        "stats": manifest_stats,
    }

    manifest_dir = config.ckb_base_dir / ckb_id / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"manifest_{ingest_run_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    return manifest_path
