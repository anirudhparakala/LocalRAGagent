"""Audit SQLite <-> Qdrant index consistency for every CKB (CP-S01).

For each CKB this computes how many chunks SQLite holds, how many of them the
embedder is *supposed* to index (the "embeddable set"), how many points Qdrant
actually holds, and which points are stale (in Qdrant, not expected) or missing
(expected, not in Qdrant).

Read-only: SQLite is opened with ``mode=ro`` and Qdrant is only scrolled.
Local (embedded) Qdrant takes an exclusive file lock, so stop the backend and
any other process holding the CKB before running this.

Usage:
    python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json
    python scripts/audit_index_sync.py --ckb bench_beir_treccovid_v1 eval_govt_finance

Exit code: 0 when the audit completes (per-CKB problems are reported in the
JSON under ``error``), 2 on an I/O error (bad base dir, unwritable --out).

The top-level functions below are imported by ``fix_qdrant_sync.py`` and tests.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.config import load_ckb_config  # noqa: E402
from src.rag.models.ids import generate_qdrant_point_id  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "ckb_config.yaml"
SCROLL_BATCH = 2000

# Integer fields summed into the report totals (spec CP-S01).
INT_FIELDS = (
    "sqlite_total",
    "active",
    "inactive",
    "empty_text",
    "duplicate",
    "boilerplate",
    "embeddable",
    "qdrant_points",
    "stale_points",
    "missing_points",
)


# ---------------------------------------------------------------------------
# Config / paths
# ---------------------------------------------------------------------------

def load_index_settings(config_path: Optional[Path] = None) -> Tuple[Path, bool, bool]:
    """Return ``(ckb_base_dir, skip_embed_duplicates, exclude_boilerplate)``.

    ``ckb_base_dir`` is resolved by the project's own config loader
    (``CKB_BASE_DIR`` env var, then ``runtime.ckb_base_dir``, then ``cwd/ckb``).
    The two flags come from ``runtime.dedup.skip_embed_duplicates`` and
    ``runtime.boilerplate.exclude_from_index`` (both default True, matching
    ``config/ckb_config.yaml``).
    """
    cfg = load_ckb_config(Path(config_path) if config_path else DEFAULT_CONFIG_PATH)
    runtime = cfg.runtime or {}
    skip_dups = bool((runtime.get("dedup") or {}).get("skip_embed_duplicates", True))
    excl_boiler = bool((runtime.get("boilerplate") or {}).get("exclude_from_index", True))
    return cfg.ckb_base_dir, skip_dups, excl_boiler


def resolve_ckb_db_path(ckb_base: Path, ckb_id: str) -> Path:
    """Return the first existing of ``<base>/<id>/<id>.db`` and ``<base>/<id>/data.db``.

    Raises:
        FileNotFoundError: if neither exists.
    """
    ckb_base = Path(ckb_base)
    candidates = [ckb_base / ckb_id / f"{ckb_id}.db", ckb_base / ckb_id / "data.db"]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"No SQLite DB for CKB {ckb_id!r}; looked for: "
        + ", ".join(str(c) for c in candidates)
    )


def resolve_qdrant_path(ckb_base: Path, ckb_id: str) -> Path:
    """Local Qdrant storage dir for a CKB (same layout as ``QdrantStore``)."""
    return Path(ckb_base) / ckb_id / "qdrant"


def is_test_ckb(ckb_id: str) -> bool:
    """True for test-artifact CKBs excluded from totals."""
    return ckb_id.startswith("ckb_cp") or ckb_id.startswith("ckb_p1q_") or ckb_id == "ckb_test"


# ---------------------------------------------------------------------------
# SQLite (read-only)
# ---------------------------------------------------------------------------

def open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite DB strictly read-only (``file:...?mode=ro`` URI)."""
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


# SQLite trim() strips only spaces by default; the embedder uses Python str.strip(),
# which also strips tab/newline/VT/FF/CR. Strip the same ASCII whitespace set here.
_EMPTY_TEXT = (
    "trim(coalesce(text_norm, ''), "
    "' ' || char(9) || char(10) || char(11) || char(12) || char(13)) = ''"
)
_DUP_COND = "(? = 1 AND duplicate_of_chunk_id IS NOT NULL)"
_BOILER_COND = "(? = 1 AND coalesce(boilerplate_flag, 0) = 1)"


def compute_sqlite_counts(
    db_path: Path, skip_duplicates: bool, exclude_boilerplate: bool
) -> Dict[str, int]:
    """Chunk counts for one CKB DB.

    ``empty_text``, ``duplicate`` and ``boilerplate`` count ACTIVE chunks and are
    mutually exclusive with precedence empty_text > duplicate > boilerplate, so
    ``embeddable == active - empty_text - duplicate - boilerplate``.
    ``duplicate`` / ``boilerplate`` count only chunks the config actually
    excludes from embedding (they are 0 when the corresponding flag is false).
    """
    sd, eb = int(skip_duplicates), int(exclude_boilerplate)
    conn = open_sqlite_readonly(db_path)
    try:
        row = conn.execute(
            f"""
            SELECT
              COUNT(*),
              COALESCE(SUM(CASE WHEN active = 1 THEN 1 ELSE 0 END), 0),
              COALESCE(SUM(CASE WHEN active = 1 AND {_EMPTY_TEXT} THEN 1 ELSE 0 END), 0),
              COALESCE(SUM(CASE WHEN active = 1 AND NOT ({_EMPTY_TEXT})
                                 AND {_DUP_COND} THEN 1 ELSE 0 END), 0),
              COALESCE(SUM(CASE WHEN active = 1 AND NOT ({_EMPTY_TEXT})
                                 AND NOT {_DUP_COND} AND {_BOILER_COND} THEN 1 ELSE 0 END), 0)
            FROM chunk
            """,
            (sd, sd, eb),
        ).fetchone()
    finally:
        conn.close()
    total, active, empty, dup, boiler = (int(v) for v in row)
    return {
        "sqlite_total": total,
        "active": active,
        "inactive": total - active,
        "empty_text": empty,
        "duplicate": dup,
        "boilerplate": boiler,
        "embeddable": active - empty - dup - boiler,
    }


def compute_embeddable_point_ids(
    db_path: Path, skip_duplicates: bool, exclude_boilerplate: bool
) -> Set[str]:
    """Expected Qdrant point ids (``str(uuid5)``) of the embeddable chunks."""
    sd, eb = int(skip_duplicates), int(exclude_boilerplate)
    conn = open_sqlite_readonly(db_path)
    try:
        cur = conn.execute(
            f"""
            SELECT chunk_id FROM chunk
            WHERE active = 1
              AND NOT ({_EMPTY_TEXT})
              AND NOT {_DUP_COND}
              AND NOT {_BOILER_COND}
            """,
            (sd, eb),
        )
        return {str(generate_qdrant_point_id(r[0])) for r in cur}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Qdrant (read-only helpers)
# ---------------------------------------------------------------------------

def open_qdrant_client(qdrant_path: Path):
    """Open the local embedded Qdrant at ``qdrant_path`` (exclusive lock).

    Caller must ``close()`` it. Do not call for a path that does not exist
    (opening would create it); check ``qdrant_path.is_dir()`` first.
    """
    from qdrant_client import QdrantClient

    return QdrantClient(path=str(qdrant_path))


def pick_collection(client) -> Optional[str]:
    """Collection to audit: the first collection by name (existing scripts use
    ``collections[0]``; sorting makes that deterministic). None if there is none.
    """
    names = sorted(c.name for c in client.get_collections().collections)
    return names[0] if names else None


def read_qdrant_point_ids(client, collection: str) -> Set[str]:
    """All point ids in ``collection`` as strings, via scroll (no payload/vectors)."""
    ids: Set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            limit=SCROLL_BATCH,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for p in points:
            ids.add(str(p.id))
        if offset is None or not points:
            break
    return ids


def diff_points(expected: Set[str], present: Set[str]) -> Tuple[List[str], List[str]]:
    """Return ``(stale, missing)`` as sorted lists.

    stale   = in Qdrant but not expected; missing = expected but not in Qdrant.
    """
    return sorted(present - expected), sorted(expected - present)


# ---------------------------------------------------------------------------
# Per-CKB audit
# ---------------------------------------------------------------------------

def audit_ckb(
    ckb_base: Path, ckb_id: str, skip_duplicates: bool, exclude_boilerplate: bool
) -> dict:
    """Audit one CKB. Never raises for per-CKB problems; returns an ``error`` entry.

    Opens Qdrant once and closes it before returning.
    """
    try:
        db_path = resolve_ckb_db_path(ckb_base, ckb_id)
        counts = compute_sqlite_counts(db_path, skip_duplicates, exclude_boilerplate)
        expected = compute_embeddable_point_ids(db_path, skip_duplicates, exclude_boilerplate)
    except (FileNotFoundError, sqlite3.Error) as exc:
        return {"ckb_id": ckb_id, "error": f"sqlite: {type(exc).__name__}: {exc}"}

    entry: dict = {"ckb_id": ckb_id, **counts}

    qdrant_path = resolve_qdrant_path(ckb_base, ckb_id)
    present: Set[str] = set()
    if qdrant_path.is_dir():
        client = None
        try:
            client = open_qdrant_client(qdrant_path)
            collection = pick_collection(client)
            if collection is not None:
                present = read_qdrant_point_ids(client, collection)
        except Exception as exc:  # AlreadyLocked, corrupt storage, ...
            return {
                "ckb_id": ckb_id,
                **counts,
                "qdrant_points": None,
                "stale_points": None,
                "missing_points": None,
                "consistent": None,
                "error": f"qdrant: {type(exc).__name__}: {exc}",
            }
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
    # else: no Qdrant storage at all -> zero points (never create it from an audit)

    stale, missing = diff_points(expected, present)
    entry["qdrant_points"] = len(present)
    entry["stale_points"] = len(stale)
    entry["missing_points"] = len(missing)
    entry["consistent"] = not stale and not missing
    return entry


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def discover_ckb_ids(ckb_base: Path) -> List[str]:
    """Sorted ids of all sub-directories of ``ckb_base``."""
    return sorted(p.name for p in Path(ckb_base).iterdir() if p.is_dir())


def compute_totals(entries: Iterable[dict]) -> Tuple[Dict[str, int], List[str]]:
    """Sum integer fields over non-test, non-error entries.

    Returns ``(totals, excluded_test_ckbs)``; ``excluded_test_ckbs`` is the
    sorted list of test-CKB ids among ``entries``.
    """
    totals = {f: 0 for f in INT_FIELDS}
    excluded: List[str] = []
    for e in entries:
        if is_test_ckb(e["ckb_id"]):
            excluded.append(e["ckb_id"])
            continue
        if "error" in e:
            continue
        for f in INT_FIELDS:
            totals[f] += int(e[f])
    return totals, sorted(excluded)


def get_git_commit(cwd: Path = REPO_ROOT) -> str:
    """``git rev-parse HEAD`` or ``"unknown"``."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build_report(
    ckb_base: Path,
    ckb_ids: Iterable[str],
    skip_duplicates: bool,
    exclude_boilerplate: bool,
    progress=None,
) -> dict:
    """Audit ``ckb_ids`` (deduplicated, sorted) and assemble the JSON report."""
    entries = []
    for ckb_id in sorted(set(ckb_ids)):
        if progress:
            progress(ckb_id)
        entries.append(audit_ckb(ckb_base, ckb_id, skip_duplicates, exclude_boilerplate))
    totals, excluded = compute_totals(entries)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": get_git_commit(),
        "totals": totals,
        "excluded_test_ckbs": excluded,
        "ckbs": entries,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Read-only SQLite vs Qdrant index audit.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--all", action="store_true", help="audit every CKB dir under ckb_base_dir")
    grp.add_argument("--ckb", nargs="+", metavar="CKB_ID", help="audit only these CKB ids")
    ap.add_argument("--out", type=Path, default=None, help="also write the JSON report here")
    ap.add_argument("--config", type=Path, default=None, help="ckb_config.yaml (default: config/ckb_config.yaml)")
    ap.add_argument("--ckb-base", type=Path, default=None, help="override ckb_base_dir")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        ckb_base, skip_dups, excl_boiler = load_index_settings(args.config)
        if args.ckb_base is not None:
            ckb_base = Path(args.ckb_base).resolve()
        ids = discover_ckb_ids(ckb_base) if args.all else args.ckb
        report = build_report(
            ckb_base,
            ids,
            skip_dups,
            excl_boiler,
            progress=lambda cid: print(f"auditing {cid} ...", file=sys.stderr),
        )
        text = json.dumps(report, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"I/O error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
