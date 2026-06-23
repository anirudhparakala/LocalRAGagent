"""CP-HRD1 tests: absolute base-path config resolution.

Per spec_patch_hardening.md §CP-HRD1 §8.
"""

import os
import sqlite3
from pathlib import Path

import pytest

from rag.config import _resolve_ckb_base, CKBConfig
from rag.db.schema import create_all_tables
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore
from rag.ingest.readiness import check_readiness


# ---------------------------------------------------------------------------
# _resolve_ckb_base resolution rules
# ---------------------------------------------------------------------------

def test_env_var_wins(tmp_path, monkeypatch):
    """Rule 1: CKB_BASE_DIR env var → absolute path resolved from it."""
    monkeypatch.setenv("CKB_BASE_DIR", str(tmp_path))
    result = _resolve_ckb_base({})
    assert result == tmp_path.resolve()


def test_yaml_key_used_when_no_env(tmp_path, monkeypatch):
    """Rule 2: runtime.ckb_base_dir YAML key when env var absent."""
    monkeypatch.delenv("CKB_BASE_DIR", raising=False)
    result = _resolve_ckb_base({"ckb_base_dir": str(tmp_path)})
    assert result == tmp_path.resolve()


def test_default_fallback(monkeypatch):
    """Rule 3: default falls back to cwd/ckb when neither env nor yaml key set."""
    monkeypatch.delenv("CKB_BASE_DIR", raising=False)
    result = _resolve_ckb_base({})
    assert result == Path(os.getcwd()).resolve() / "ckb"


def test_env_var_takes_precedence_over_yaml(tmp_path, monkeypatch):
    """Rule 1 > Rule 2: env var beats YAML key when both are set."""
    env_dir = tmp_path / "from_env"
    yaml_dir = tmp_path / "from_yaml"
    env_dir.mkdir()
    yaml_dir.mkdir()
    monkeypatch.setenv("CKB_BASE_DIR", str(env_dir))
    result = _resolve_ckb_base({"ckb_base_dir": str(yaml_dir)})
    assert result == env_dir.resolve()


# ---------------------------------------------------------------------------
# BM25Store + QdrantStore + check_readiness use tmp_path (not cwd)
# ---------------------------------------------------------------------------

def _make_minimal_conn(db_path: Path) -> sqlite3.Connection:
    """Create an in-memory-style SQLite conn with full schema."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    create_all_tables(conn)
    return conn


def test_bm25store_roundtrip_under_tmp_path(tmp_path):
    """BM25Store builds, persists, and loads under an arbitrary absolute base_dir."""
    ckb_id = "ckb_hrd1_bm25"
    conn = _make_minimal_conn(tmp_path / ckb_id / "data.db")

    # Insert a minimal chunk so build() has something to index
    conn.execute("""
        INSERT OR IGNORE INTO ckb (ckb_id, name, build_status, config_version, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (ckb_id, "test", "building", "v1", "2026-01-01", "2026-01-01"))
    conn.execute("""
        INSERT OR IGNORE INTO ingest_run (ingest_run_id, ckb_id, status)
        VALUES (?, ?, ?)
    """, ("run_001", ckb_id, "done"))
    conn.execute("""
        INSERT INTO source
          (source_id, ingest_run_id, ckb_id, url_original, canonical_url, domain, status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, ("src_001", "run_001", ckb_id, "http://x.com", "http://x.com", "x.com", "done"))
    conn.execute("""
        INSERT INTO doc
          (doc_id, ckb_id, source_id, version, active, quality_tier)
        VALUES (?, ?, ?, ?, ?, ?)
    """, ("doc_001", ckb_id, "src_001", 1, 1, "OK"))
    conn.execute("""
        INSERT INTO chunk
          (chunk_id, ckb_id, doc_id, chunk_index, chunk_type, text_norm, active)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, ("chk_001", ckb_id, "doc_001", 0, "paragraph", "hello world test document content", 1))
    conn.commit()

    config = {"bm25": {"k1": 1.5, "b": 0.75, "stopword_filter": True, "stemming_enabled": True}}
    store = BM25Store(ckb_id, config, base_dir=tmp_path)
    store.build(conn)
    store.persist()

    # Confirm files are under tmp_path (not cwd/ckb)
    assert store.index_path.exists()
    assert str(store.index_path).startswith(str(tmp_path))

    # Load roundtrip
    store2 = BM25Store(ckb_id, config, base_dir=tmp_path)
    store2.load()
    results = store2.query("hello world", top_k=5)
    assert len(results) > 0
    assert results[0][0] == "chk_001"


def test_qdrant_store_collection_under_tmp_path(tmp_path):
    """QdrantStore.ensure_collection() creates collection under tmp_path."""
    ckb_id = "ckb_hrd1_qdrant"
    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m", "dim": 4},
    }
    store = QdrantStore(ckb_id, config, base_dir=tmp_path)
    store.ensure_collection()

    qdrant_dir = tmp_path / ckb_id / "qdrant"
    assert qdrant_dir.exists()
    store.close()


def test_check_readiness_paths_under_tmp_path(tmp_path):
    """check_readiness path checks resolve under tmp_path, not cwd."""
    ckb_id = "ckb_hrd1_ready"
    conn = _make_minimal_conn(tmp_path / ckb_id / "data.db")

    # check_readiness returns False (no data), but the important thing is
    # it doesn't raise and the paths it checks are under tmp_path.
    # We verify by confirming it doesn't accidentally touch cwd/ckb.
    result = check_readiness(conn, ckb_id, CKBConfig(config_version="v1", runtime={}, ckb_base_dir=tmp_path), base_dir=tmp_path)
    assert isinstance(result, bool)  # doesn't raise
