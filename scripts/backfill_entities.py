"""Backfill entity / chunk_entity tables for existing CKBs (CP-S02).

Usage:
    python scripts/backfill_entities.py --ckb stress_legal eval_privacy_law
    python scripts/backfill_entities.py --all
    python scripts/backfill_entities.py --ckb stress_legal --force --limit-chunks 200

Per CKB, all writes happen in ONE transaction (crash = rollback = clean state).
Windows multiprocessing: the entry point is guarded by __main__ (spaCy workers
are spawned).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

# Test-CKB exclusion rule (same as CP-S01 audit)
_TEST_PREFIXES = ("ckb_cp", "ckb_p1q_")
_TEST_EXACT = ("ckb_test",)

# Texts per extract_entities() call; large enough to amortize spaCy worker spawn.
_EXTRACT_GROUP = 4096


def is_test_ckb(ckb_id: str) -> bool:
    """True for test CKBs excluded from --all."""
    return ckb_id.startswith(_TEST_PREFIXES) or ckb_id in _TEST_EXACT


def _local_resolve_db_path(ckb_base: Path, ckb_id: str) -> Path:
    """First existing of ckb/<id>/<id>.db, ckb/<id>/data.db; else FileNotFoundError."""
    base = Path(ckb_base) / ckb_id
    for candidate in (base / f"{ckb_id}.db", base / "data.db"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No database found for CKB '{ckb_id}' under {base}")


try:  # prefer the CP-S01 helper when available
    from audit_index_sync import resolve_ckb_db_path as _resolve_db_path
except ImportError:
    _resolve_db_path = _local_resolve_db_path


def list_real_ckbs(ckb_base: Path) -> List[str]:
    """Sorted ids of non-test CKB directories that have a database."""
    ids = []
    for d in sorted(Path(ckb_base).iterdir()):
        if d.is_dir() and not is_test_ckb(d.name):
            try:
                _resolve_db_path(ckb_base, d.name)
            except FileNotFoundError:
                continue
            ids.append(d.name)
    return ids


def backfill_ckb(
    ckb_base: Path,
    ckb_id: str,
    force: bool = False,
    limit_chunks: Optional[int] = None,
    entity_cfg: Optional[Dict] = None,
) -> Dict:
    """Backfill one CKB. Returns a stats dict.

    Keys: ckb_id, skipped (bool), chunks, entities, chunk_entity_rows, elapsed_s.
    """
    from rag.db.connection import get_db
    from rag.db.ops_entity import (
        count_chunk_entity_rows,
        count_entities,
        delete_ckb_entities,
        has_chunk_entities,
        insert_chunk_entities,
        iter_chunks_for_extraction,
        recompute_df,
    )
    from rag.db.schema import ensure_entity_tables
    from rag.ingest.edge_extractors.entity_extractor import (
        extract_entities,
        load_entity_config,
    )

    cfg = entity_cfg if entity_cfg is not None else load_entity_config()
    db_path = _resolve_db_path(ckb_base, ckb_id)
    start = time.time()
    conn = get_db(db_path)
    try:
        ensure_entity_tables(conn)  # commits; must run before the write transaction

        if has_chunk_entities(conn, ckb_id) and not force:
            print(f"[{ckb_id}] already has entity rows; skipping (use --force to rebuild)")
            return {"ckb_id": ckb_id, "skipped": True, "chunks": 0, "entities": 0,
                    "chunk_entity_rows": 0, "elapsed_s": 0.0}

        chunks_processed = 0
        try:
            conn.execute("BEGIN")
            if force:
                delete_ckb_entities(conn, ckb_id)

            group_ids: List[str] = []
            group_texts: List[str] = []

            def flush() -> None:
                if not group_texts:
                    return
                per_chunk = extract_entities(
                    group_texts,
                    batch_size=cfg["batch_size"],
                    n_process=cfg["n_process"],
                    max_chars=cfg["max_chars"],
                    labels=cfg["labels"],
                    stoplist=cfg["stoplist"],
                    model_name=cfg["model"],
                )
                insert_chunk_entities(conn, ckb_id, list(zip(group_ids, per_chunk)))
                group_ids.clear()
                group_texts.clear()

            for chunk_id, text in iter_chunks_for_extraction(conn, ckb_id, limit_chunks):
                group_ids.append(chunk_id)
                group_texts.append(text)
                chunks_processed += 1
                if len(group_texts) >= _EXTRACT_GROUP:
                    flush()
                    print(f"[{ckb_id}] {chunks_processed} chunks processed", flush=True)
            flush()

            recompute_df(conn, ckb_id)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise

        elapsed = time.time() - start
        stats = {
            "ckb_id": ckb_id,
            "skipped": False,
            "chunks": chunks_processed,
            "entities": count_entities(conn, ckb_id),
            "chunk_entity_rows": count_chunk_entity_rows(conn, ckb_id),
            "elapsed_s": round(elapsed, 1),
        }
        print(
            f"[{ckb_id}] chunks={stats['chunks']} entities={stats['entities']} "
            f"chunk_entity_rows={stats['chunk_entity_rows']} elapsed={stats['elapsed_s']}s"
        )
        return stats
    finally:
        conn.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill entity tables for CKBs.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ckb", nargs="+", metavar="ID", help="CKB ids to backfill")
    group.add_argument("--all", action="store_true", help="All real (non-test) CKBs")
    parser.add_argument("--force", action="store_true",
                        help="Delete and rebuild existing entity rows")
    parser.add_argument("--limit-chunks", type=int, default=None, metavar="N",
                        help="Process at most N chunks per CKB (smoke run)")
    args = parser.parse_args(argv)

    from rag.config import load_ckb_config

    ckb_base = load_ckb_config().ckb_base_dir
    ckb_ids = list_real_ckbs(ckb_base) if args.all else args.ckb

    for ckb_id in ckb_ids:
        backfill_ckb(ckb_base, ckb_id, force=args.force, limit_chunks=args.limit_chunks)
    return 0


if __name__ == "__main__":
    sys.exit(main())
