"""Remove stale Qdrant points that are not in a CKB's expected (embeddable) set.

A point is stale when its id is not ``generate_qdrant_point_id(chunk_id)`` of any
embeddable chunk in SQLite (same definition as ``audit_index_sync.py``). This
script deletes ONLY stale points: it never inserts and never deletes an expected
point. Local Qdrant takes an exclusive lock, so stop the backend first.

Usage:
    python scripts/fix_qdrant_sync.py <ckb_id> --dry-run
    python scripts/fix_qdrant_sync.py <ckb_id>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import audit_index_sync as audit  # noqa: E402

DELETE_BATCH = 200


def fix_ckb(
    ckb_base: Path,
    ckb_id: str,
    skip_duplicates: bool,
    exclude_boilerplate: bool,
    dry_run: bool = False,
    out: Callable[[str], None] = print,
) -> dict:
    """Delete (or, with ``dry_run``, list) stale points for one CKB.

    Returns ``{"expected", "qdrant_before", "stale", "deleted", "qdrant_after",
    "missing"}`` (``qdrant_after`` equals ``qdrant_before`` on a dry run).

    Raises:
        FileNotFoundError: no SQLite DB for the CKB.
    """
    db_path = audit.resolve_ckb_db_path(ckb_base, ckb_id)
    qdrant_path = audit.resolve_qdrant_path(ckb_base, ckb_id)
    out(f"CKB: {ckb_id}")
    out(f"SQLite DB: {db_path}")
    out(f"Qdrant path: {qdrant_path}")

    expected = audit.compute_embeddable_point_ids(db_path, skip_duplicates, exclude_boilerplate)
    out(f"Expected (embeddable) points: {len(expected)}")

    result = {
        "expected": len(expected),
        "qdrant_before": 0,
        "stale": 0,
        "deleted": 0,
        "qdrant_after": 0,
        "missing": len(expected),
    }
    if not qdrant_path.is_dir():
        out("No Qdrant storage found - nothing to fix.")
        return result

    client = audit.open_qdrant_client(qdrant_path)
    try:
        collection = audit.pick_collection(client)
        if collection is None:
            out("No Qdrant collections found - nothing to fix.")
            return result
        out(f"Qdrant collection: {collection}")

        present = audit.read_qdrant_point_ids(client, collection)
        stale, missing = audit.diff_points(expected, present)
        result.update(qdrant_before=len(present), stale=len(stale),
                      qdrant_after=len(present), missing=len(missing))
        out(f"Qdrant points: {len(present)}")
        out(f"Stale points: {len(stale)}")
        out(f"Missing points (not touched by this script): {len(missing)}")

        if not stale:
            out("No stale points - nothing to delete.")
            return result

        if dry_run:
            out("DRY RUN - would delete these point ids (no changes made):")
            for pid in stale:
                out(f"  {pid}")
            return result

        from qdrant_client.models import PointIdsList

        deleted = 0
        for i in range(0, len(stale), DELETE_BATCH):
            batch_ids: List[str] = stale[i:i + DELETE_BATCH]
            client.delete(collection, points_selector=PointIdsList(points=batch_ids))
            deleted += len(batch_ids)
            out(f"  Deleted {deleted}/{len(stale)} stale points...")

        after = audit.read_qdrant_point_ids(client, collection)
        result.update(deleted=deleted, qdrant_after=len(after),
                      missing=len(expected - after))
        out("After fix:")
        out(f"  Qdrant points: {len(after)}")
        out(f"  Expected points: {len(expected)}")
        out(f"  Stale remaining: {len(after - expected)}")
        return result
    finally:
        try:
            client.close()
        except Exception:
            pass


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Delete stale Qdrant points for one CKB.")
    ap.add_argument("ckb_id", help="CKB id, e.g. bench_beir_treccovid_v1")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the point ids that would be deleted; change nothing")
    ap.add_argument("--config", type=Path, default=None,
                    help="ckb_config.yaml (default: config/ckb_config.yaml)")
    ap.add_argument("--ckb-base", type=Path, default=None, help="override ckb_base_dir")
    args = ap.parse_args(argv)

    ckb_base, skip_dups, excl_boiler = audit.load_index_settings(args.config)
    if args.ckb_base is not None:
        ckb_base = Path(args.ckb_base).resolve()
    try:
        fix_ckb(ckb_base, args.ckb_id, skip_dups, excl_boiler, dry_run=args.dry_run)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
