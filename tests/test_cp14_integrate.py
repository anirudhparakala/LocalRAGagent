"""CP-14 integration test: Full Phase 1 pipeline.

Groups:
    A — readiness.py   : check_readiness() — all 5 checks, edge cases (no Ollama)
    B — ops_metrics.py : graph_time_ms from timings, bm25_time_ms always 0 (no Ollama)
    C — Full E2E       : run_ingest() with real Ollama + Qdrant + network

Groups A and B are fully offline (no Ollama, Qdrant, or network).
Group C is skipped automatically when Ollama is not available.

Commands:
    pytest tests/test_cp14_integrate.py -v -s
"""

import json
import os
import shutil
import sqlite3
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from rag.config import load_ckb_config
from rag.db.connection import get_db
from rag.db.ops_metrics import insert_metrics_source
from rag.db.schema import create_all_tables
from rag.ingest.orchestrator import run_ingest
from rag.ingest.readiness import check_readiness
from rag.ingest.report import generate_ingest_report


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _load_config():
    config = load_ckb_config()
    # Enable API fetcher so Wikipedia/arXiv URLs use the official REST API instead of
    # basic_fetch (which is blocked on many CI/developer machines for Wikipedia HTML).
    config.runtime.setdefault('api_fetcher', {})['enabled'] = True
    return config


def _make_conn(tmp_path: Path, name: str = "test.db"):
    """Create a fresh SQLite connection with all tables in tmp_path."""
    conn = get_db(tmp_path / name)
    create_all_tables(conn)
    return conn


def _seed_db(
    conn,
    ckb_id: str,
    run_id: str = "run_001",
    src_id: str = "src_001",
    doc_id: str = "doc_001",
    quality_tier: str = "OK",
) -> None:
    """Insert minimal FK-compliant rows (ckb → ingest_run → source → doc).

    All FK parent rows are inserted before children. Uses INSERT OR IGNORE so
    callers can call this multiple times without unique-constraint errors.
    """
    conn.execute(
        "INSERT OR IGNORE INTO ckb (ckb_id, name, build_status) VALUES (?, ?, ?)",
        (ckb_id, ckb_id, "building"),
    )
    conn.execute(
        "INSERT OR IGNORE INTO ingest_run (ingest_run_id, ckb_id, status) VALUES (?, ?, ?)",
        (run_id, ckb_id, "running"),
    )
    conn.execute(
        "INSERT OR IGNORE INTO source "
        "(source_id, ckb_id, ingest_run_id, url_original, canonical_url, domain, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            src_id, ckb_id, run_id,
            "https://example.com", "https://example.com", "example.com", "done",
        ),
    )
    conn.execute(
        "INSERT OR IGNORE INTO doc "
        "(doc_id, source_id, ckb_id, version, active, quality_tier) VALUES (?, ?, ?, 1, 1, ?)",
        (doc_id, src_id, ckb_id, quality_tier),
    )
    conn.commit()


def _seed_chunk(
    conn,
    ckb_id: str,
    doc_id: str = "doc_001",
    chunk_id: str = "chk_001",
    active: int = 1,
) -> None:
    """Insert one minimal chunk row (respects FK: doc must exist first)."""
    conn.execute(
        "INSERT OR IGNORE INTO chunk "
        "(chunk_id, doc_id, ckb_id, chunk_index, chunk_type, text_norm, active) "
        "VALUES (?, ?, ?, 0, 'paragraph', 'hello world', ?)",
        (chunk_id, doc_id, ckb_id, active),
    )
    conn.commit()


def _make_artifacts(root: Path, ckb_id: str, run_id: str = "run_001") -> None:
    """Create all three filesystem artifacts that readiness checks require."""
    (root / ckb_id / "qdrant").mkdir(parents=True, exist_ok=True)
    bm25_dir = root / ckb_id / "indexes" / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    (bm25_dir / "bm25_index.bin").write_bytes(b"placeholder")
    manifest_dir = root / ckb_id / "manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / f"manifest_{run_id}.json").write_text("{}")


# ===========================================================================
# Group A — check_readiness() unit tests
# ===========================================================================


class TestCheckReadiness:
    """Unit tests for check_readiness() — covers every check individually.

    No Ollama, Qdrant, or network required.
    """

    def test_all_five_checks_pass_returns_true(self, tmp_path):
        """Happy path: all 5 checks satisfied → True."""
        config = _load_config()
        ckb_id = "ckb_rdy_pass"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is True

    # ---- Check 1: ≥1 viable doc ----

    def test_check1_failed_quality_tier_not_viable(self, tmp_path):
        """FAILED quality_tier docs are excluded — check 1 fires → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_failedtier"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id, quality_tier="FAILED")
        _seed_chunk(conn, ckb_id)
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check1_no_doc_rows_at_all(self, tmp_path):
        """Zero doc rows → no viable docs → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_nodoc"
        conn = _make_conn(tmp_path)
        conn.execute(
            "INSERT OR IGNORE INTO ckb (ckb_id, name, build_status) VALUES (?, ?, ?)",
            (ckb_id, ckb_id, "building"),
        )
        conn.commit()
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check1_degraded_tier_counts_as_viable(self, tmp_path):
        """DEGRADED docs count as viable (only FAILED is excluded) → True."""
        config = _load_config()
        ckb_id = "ckb_rdy_degraded"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id, quality_tier="DEGRADED")
        _seed_chunk(conn, ckb_id)
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is True

    def test_check1_inactive_doc_not_counted(self, tmp_path):
        """active=0 doc is not counted as viable → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_inactivedoc"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        # Override the active flag to 0
        conn.execute("UPDATE doc SET active=0 WHERE ckb_id=?", (ckb_id,))
        conn.commit()
        _seed_chunk(conn, ckb_id)
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    # ---- Check 2: chunk_count ≥ min_chunks ----

    def test_check2_chunk_count_below_min_chunks(self, tmp_path):
        """chunk_count < min_chunks threshold → False."""
        config = _load_config()
        config.runtime.setdefault("readiness", {})["min_chunks"] = 9999
        ckb_id = "ckb_rdy_nochunk"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)   # 1 active chunk < 9999
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check2_inactive_chunks_not_counted(self, tmp_path):
        """Chunks with active=0 excluded from chunk_count → fails check 2."""
        config = _load_config()
        ckb_id = "ckb_rdy_inactivechunk"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id, active=0)   # active=0 should not count
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check2_missing_readiness_key_defaults_min_chunks_to_1(self, tmp_path):
        """Missing 'readiness' config key → min_chunks defaults to 1 → passes with 1 chunk."""
        config = _load_config()
        config.runtime.pop("readiness", None)
        ckb_id = "ckb_rdy_defaultmin"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        _make_artifacts(tmp_path, ckb_id)

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is True

    # ---- Check 3: Qdrant artifacts dir exists ----

    def test_check3_qdrant_dir_missing(self, tmp_path):
        """Qdrant directory absent → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_noqdrant"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        bm25_dir = tmp_path / ckb_id / "indexes" / "bm25"
        bm25_dir.mkdir(parents=True)
        (bm25_dir / "bm25_index.bin").write_bytes(b"placeholder")
        manifest_dir = tmp_path / ckb_id / "manifest"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "manifest_run001.json").write_text("{}")
        # qdrant dir intentionally absent

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    # ---- Check 4: BM25 .bin file exists ----

    def test_check4_bm25_bin_missing_dir_exists(self, tmp_path):
        """BM25 directory exists but bm25_index.bin absent → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_nobm25"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        (tmp_path / ckb_id / "qdrant").mkdir(parents=True)
        (tmp_path / ckb_id / "indexes" / "bm25").mkdir(parents=True)   # dir present, .bin absent
        manifest_dir = tmp_path / ckb_id / "manifest"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "manifest_run001.json").write_text("{}")

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check4_bm25_dir_entirely_missing(self, tmp_path):
        """BM25 directory itself absent → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_nobm25dir"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        (tmp_path / ckb_id / "qdrant").mkdir(parents=True)
        manifest_dir = tmp_path / ckb_id / "manifest"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "manifest_run001.json").write_text("{}")
        # bm25 dir entirely absent

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    # ---- Check 5: manifest_*.json exists ----

    def test_check5_manifest_dir_missing(self, tmp_path):
        """Manifest directory does not exist → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_nomanifest"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        (tmp_path / ckb_id / "qdrant").mkdir(parents=True)
        bm25_dir = tmp_path / ckb_id / "indexes" / "bm25"
        bm25_dir.mkdir(parents=True)
        (bm25_dir / "bm25_index.bin").write_bytes(b"placeholder")
        # manifest dir absent

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check5_manifest_dir_empty(self, tmp_path):
        """Manifest dir exists but has zero files → False."""
        config = _load_config()
        ckb_id = "ckb_rdy_emptymanifest"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        (tmp_path / ckb_id / "qdrant").mkdir(parents=True)
        bm25_dir = tmp_path / ckb_id / "indexes" / "bm25"
        bm25_dir.mkdir(parents=True)
        (bm25_dir / "bm25_index.bin").write_bytes(b"placeholder")
        (tmp_path / ckb_id / "manifest").mkdir(parents=True)   # dir present, no .json inside

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_check5_manifest_dir_has_wrong_filename(self, tmp_path):
        """manifest_*.json glob is strict — non-matching filenames don't count."""
        config = _load_config()
        ckb_id = "ckb_rdy_wrongmanifest"
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id)
        _seed_chunk(conn, ckb_id)
        (tmp_path / ckb_id / "qdrant").mkdir(parents=True)
        bm25_dir = tmp_path / ckb_id / "indexes" / "bm25"
        bm25_dir.mkdir(parents=True)
        (bm25_dir / "bm25_index.bin").write_bytes(b"placeholder")
        manifest_dir = tmp_path / ckb_id / "manifest"
        manifest_dir.mkdir(parents=True)
        (manifest_dir / "README.txt").write_text("not a manifest")     # wrong name
        (manifest_dir / "summary.json").write_text("{}")               # wrong prefix

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    # ---- Composite / edge-case tests ----

    def test_all_five_checks_failing_simultaneously(self, tmp_path):
        """Multiple checks can fail at once — non-raising, returns False."""
        config = _load_config()
        ckb_id = "ckb_rdy_allfail"
        conn = _make_conn(tmp_path)
        conn.execute(
            "INSERT OR IGNORE INTO ckb (ckb_id, name, build_status) VALUES (?, ?, ?)",
            (ckb_id, ckb_id, "building"),
        )
        conn.commit()
        # No docs, no chunks, no artifacts at all

        assert check_readiness(conn, ckb_id, config, cache_root=str(tmp_path)) is False

    def test_db_exception_returns_false_not_raises(self):
        """Closed SQLite connection → exception → returns False, never propagates."""
        config = _load_config()
        conn = sqlite3.connect(":memory:")
        conn.close()

        result = check_readiness(conn, "ckb_exc", config, cache_root="/tmp/nonexistent_ckb_root")
        assert result is False

    def test_unknown_ckb_id_returns_false(self, tmp_path):
        """Querying for a ckb_id that has zero rows in all tables → False."""
        config = _load_config()
        conn = _make_conn(tmp_path)
        # Table exists but no rows for this ckb_id
        _make_artifacts(tmp_path, "ckb_ghost")

        assert check_readiness(conn, "ckb_ghost", config, cache_root=str(tmp_path)) is False


# ===========================================================================
# Group B — ops_metrics.py: graph_time_ms populated from timings (CP-14 fix)
# ===========================================================================


class TestOpsMetricsGraphTimingFix:
    """Verify graph_time_ms is read from timings dict; bm25_time_ms always 0 per-source."""

    def _db(self, tmp_path: Path):
        """Fresh DB with ckb + ingest_run + source rows ready for metrics insert."""
        conn = _make_conn(tmp_path)
        _seed_db(conn, ckb_id="ckb_met", run_id="run_met", src_id="src_met")
        return conn

    def _full_timings(self) -> dict:
        """Base timings dict representing a complete (no OCR, no graph) pipeline run."""
        return {
            "fetch_time_ms": 100, "parse_time_ms": 200, "normalize_time_ms": 10,
            "quality_time_ms": 5,  "chunk_time_ms": 15,  "validate_time_ms": 5,
            "dedup_time_ms": 3,    "boilerplate_time_ms": 2, "embed_time_ms": 800,
            "qdrant_time_ms": 50,  "total_time_ms": 1500,
        }

    def test_graph_time_ms_stored_from_timings(self, tmp_path):
        """graph_time_ms=42 in timings → exactly 42 stored in DB (not the old hard-coded 0)."""
        conn = self._db(tmp_path)
        timings = {**self._full_timings(), "graph_time_ms": 42}
        insert_metrics_source(conn, "src_met", "run_met", timings, 10, 5000, "OK", 0.85, None)

        row = conn.execute(
            "SELECT graph_time_ms FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row is not None
        assert row["graph_time_ms"] == 42, f"Expected 42, got {row['graph_time_ms']}"

    def test_graph_time_ms_zero_when_key_absent(self, tmp_path):
        """Key absent from timings (early-fail path) → 0 in DB, not NULL."""
        conn = self._db(tmp_path)
        timings = {"fetch_time_ms": 50, "total_time_ms": 55}   # no graph_time_ms
        insert_metrics_source(conn, "src_met", "run_met", timings, 0, 0, None, None, "fetch_timeout")

        row = conn.execute(
            "SELECT graph_time_ms FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row["graph_time_ms"] == 0

    def test_bm25_time_ms_always_zero_even_if_in_timings(self, tmp_path):
        """bm25_time_ms is always 0 per-source — BM25 is CKB-level, not per-source."""
        conn = self._db(tmp_path)
        timings = {**self._full_timings(), "bm25_time_ms": 999}   # caller sneaks it in
        insert_metrics_source(conn, "src_met", "run_met", timings, 5, 2000, "OK", 0.7, None)

        row = conn.execute(
            "SELECT bm25_time_ms FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row["bm25_time_ms"] == 0

    def test_ocr_time_ms_null_on_non_ocr_path(self, tmp_path):
        """ocr_time_ms missing from timings → NULL in DB (not 0), preserving the non-OCR signal."""
        conn = self._db(tmp_path)
        timings = self._full_timings()   # no ocr_time_ms key
        insert_metrics_source(conn, "src_met", "run_met", timings, 5, 3000, "OK", 0.8, None)

        row = conn.execute(
            "SELECT ocr_time_ms FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row["ocr_time_ms"] is None

    def test_all_columns_correctly_mapped_no_positional_bugs(self, tmp_path):
        """Full timings dict — verify every column written with the right value.

        This catches any column order / off-by-one bugs in the INSERT statement.
        """
        conn = self._db(tmp_path)
        timings = {**self._full_timings(), "ocr_time_ms": 400, "graph_time_ms": 75}
        insert_metrics_source(conn, "src_met", "run_met", timings, 15, 7500, "DEGRADED", 0.45, None)

        row = conn.execute(
            "SELECT fetch_time_ms, parse_time_ms, normalize_time_ms, quality_time_ms, "
            "chunk_time_ms, validate_time_ms, ocr_time_ms, dedup_time_ms, boilerplate_time_ms, "
            "embed_time_ms, qdrant_time_ms, bm25_time_ms, graph_time_ms, total_time_ms, "
            "chunk_count, extracted_chars, quality_tier, quality_score, failure_reason "
            "FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row is not None
        assert row["fetch_time_ms"] == 100
        assert row["parse_time_ms"] == 200
        assert row["ocr_time_ms"] == 400        # explicitly provided
        assert row["bm25_time_ms"] == 0         # always 0
        assert row["graph_time_ms"] == 75       # from timings dict
        assert row["total_time_ms"] == 1500
        assert row["chunk_count"] == 15
        assert row["extracted_chars"] == 7500
        assert row["quality_tier"] == "DEGRADED"
        assert abs(row["quality_score"] - 0.45) < 1e-6
        assert row["failure_reason"] is None

    def test_failure_path_writes_valid_row(self, tmp_path):
        """Sources that fail mid-pipeline still produce a valid metrics row."""
        conn = self._db(tmp_path)
        timings = {"fetch_time_ms": 80, "parse_time_ms": 0, "total_time_ms": 100}
        insert_metrics_source(conn, "src_met", "run_met", timings, 0, 0, "FAILED", 0.0, "viability_failed")

        row = conn.execute(
            "SELECT failure_reason, graph_time_ms, chunk_count, quality_tier "
            "FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row["failure_reason"] == "viability_failed"
        assert row["graph_time_ms"] == 0
        assert row["chunk_count"] == 0
        assert row["quality_tier"] == "FAILED"

    def test_high_graph_time_ms_stored_accurately(self, tmp_path):
        """Large graph_time_ms (e.g. 12345 ms) stored without truncation."""
        conn = self._db(tmp_path)
        timings = {**self._full_timings(), "graph_time_ms": 12345}
        insert_metrics_source(conn, "src_met", "run_met", timings, 3, 1000, "OK", 0.9, None)

        row = conn.execute(
            "SELECT graph_time_ms FROM metrics_source WHERE source_id='src_met'"
        ).fetchone()
        assert row["graph_time_ms"] == 12345


# ===========================================================================
# Group C — Full E2E integration (real Ollama + Qdrant + real HTTP)
# ===========================================================================

def _ollama_available() -> bool:
    """Check whether Ollama is running and reachable."""
    try:
        resp = httpx.get("http://localhost:11434/api/tags", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False


_E2E_URLS = [
    # HTML — Wikipedia articles (6, stable, expect OK or DEGRADED)
    "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
    "https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)",
    "https://en.wikipedia.org/wiki/BERT_(language_model)",
    "https://en.wikipedia.org/wiki/Cosine_similarity",
    "https://en.wikipedia.org/wiki/Natural_language_processing",
    "https://en.wikipedia.org/wiki/Information_retrieval",
    # HTML — arXiv abstracts (3, short structured HTML, expect OK or DEGRADED)
    "https://arxiv.org/abs/2005.11401",
    "https://arxiv.org/abs/1706.03762",
    "https://arxiv.org/abs/2302.13971",
    # HTML — Python standard library docs (3, technical prose + code, expect OK)
    "https://docs.python.org/3/library/sqlite3.html",
    "https://docs.python.org/3/library/json.html",
    "https://docs.python.org/3/library/pathlib.html",
    # PDF — arXiv full papers (3, multi-page academic PDFs, expect OK or DEGRADED)
    "https://arxiv.org/pdf/2005.11401.pdf",
    "https://arxiv.org/pdf/1706.03762.pdf",
    "https://arxiv.org/pdf/2302.13971.pdf",
    # Failure — HTTP 4xx (expect fetch_http_error)
    "https://httpbin.org/status/404",
    "https://httpbin.org/status/410",
    # Failure — HTTP 5xx (expect fetch_http_error)
    "https://httpbin.org/status/503",
]

# URLs with deterministic failure modes — used in test_known_failure_urls_correct_error_reason
_EXPECTED_FAILURES = {
    "https://httpbin.org/status/404": "fetch_http_error",
    "https://httpbin.org/status/410": "fetch_http_error",
    "https://httpbin.org/status/503": "fetch_http_error",
}

# URLs expected to produce content (not in the failure set and not PDF)
_EXPECTED_HTML_SUCCESS = [u for u in _E2E_URLS if u not in _EXPECTED_FAILURES and not u.endswith(".pdf")]
_EXPECTED_PDF = [u for u in _E2E_URLS if u.endswith(".pdf")]


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    """Run a single ingest for the whole E2E group (module scope = runs once).

    Skips the entire group if Ollama is unavailable. Uses tmp_path_factory so
    all relative Path("ckb/...") writes from pipeline code are redirected to a
    clean temp directory via os.chdir().

    Teardown deletes the CKB directory and restores CWD.
    """
    if not _ollama_available():
        pytest.skip("Ollama not available — skipping CP-14 E2E integration tests")

    ckb_id = f"ckb_cp14_{uuid4().hex[:8]}"
    config = _load_config()
    tmp = tmp_path_factory.mktemp("cp14_e2e")
    orig_dir = os.getcwd()

    os.chdir(tmp)
    conn = None
    try:
        result = run_ingest(ckb_id=ckb_id, urls=_E2E_URLS, config=config)
        db_path = tmp / "ckb" / ckb_id / "data.db"
        conn = get_db(db_path)

        # Capture per-source outcome once for all tests — avoids repeated DB queries
        source_rows = conn.execute(
            "SELECT s.url_original, s.status, s.error_reason, "
            "d.quality_tier, m.chunk_count, m.graph_time_ms "
            "FROM source s "
            "LEFT JOIN doc d ON s.source_id = d.source_id "
            "LEFT JOIN metrics_source m ON s.source_id = m.source_id "
            "WHERE s.ckb_id = ? ORDER BY s.url_original",
            (ckb_id,),
        ).fetchall()

        yield {
            "ckb_id": ckb_id,
            "config": config,
            "result": result,
            "conn": conn,
            "tmp": tmp,
            "source_rows": source_rows,   # list of Row: url_original,status,error_reason,quality_tier,chunk_count,graph_time_ms
        }
    finally:
        if conn is not None:
            conn.close()
        os.chdir(orig_dir)
        shutil.rmtree(tmp / "ckb" / ckb_id, ignore_errors=True)


@pytest.mark.timeout(2400)
class TestCP14FullE2E:
    """Full Phase 1 pipeline — real Ollama, real Qdrant (embedded), real HTTP.

    18 URLs across 5 categories: Wikipedia HTML, arXiv HTML, Python docs HTML,
    arXiv PDFs, and deterministic HTTP-error failure cases.

    All 6 spec acceptance assertions from plan.md §CP-14 plus additional
    production-quality invariant checks.
    """

    # ---- Observability: runs first (aaa prefix), always passes, prints full table ----

    def test_aaa_source_status_report(self, e2e):
        """Print per-source status table to stdout — run with -s to see it.

        This test always passes. Its only job is to give full visibility into
        what happened to each URL so failures in later tests can be diagnosed.
        """
        rows = e2e["source_rows"]
        r = e2e["result"]
        print(f"\n\n{'URL':<72} {'STATUS':<10} {'QUALITY':<10} {'CHUNKS':>6}  ERROR REASON")
        print("-" * 130)
        for row in rows:
            url = (row["url_original"] or "")
            # Truncate from the left so the domain is always visible
            url_display = url if len(url) <= 72 else "…" + url[-71:]
            print(
                f"{url_display:<72} "
                f"{(row['status'] or '-'):<10} "
                f"{(row['quality_tier'] or '-'):<10} "
                f"{(row['chunk_count'] or 0):>6}  "
                f"{row['error_reason'] or '-'}"
            )
        print("-" * 130)
        print(
            f"SUMMARY  ok={r.sources_ok}  degraded={r.sources_degraded}  "
            f"failed={r.sources_failed}  total_chunks={r.total_chunks}  "
            f"total_ms={r.total_time_ms}"
        )
        assert True   # always passes — observability only

    # ---- Spec acceptance assertions (plan.md §CP-14) ----

    def test_ckb_build_status_ready(self, e2e):
        """Spec: ckb.build_status must be 'ready' after successful ingest."""
        row = e2e["conn"].execute(
            "SELECT build_status FROM ckb WHERE ckb_id=?", (e2e["ckb_id"],)
        ).fetchone()
        assert row is not None, "CKB row not found in DB"
        assert row["build_status"] == "ready", f"Got '{row['build_status']}', expected 'ready'"

    def test_run_ingest_returns_completed(self, e2e):
        """Spec: run_ingest() result.status must be 'completed'."""
        assert e2e["result"].status == "completed", \
            f"result.status='{e2e['result'].status}'; ingest may have failed all 5 readiness checks"

    def test_manifest_file_written(self, e2e):
        """Spec: any manifest_*.json must exist under ckb/{ckb_id}/manifest/."""
        manifests = list(
            (e2e["tmp"] / "ckb" / e2e["ckb_id"] / "manifest").glob("manifest_*.json")
        )
        assert len(manifests) >= 1, "No manifest_*.json file found — write_manifest() may have failed"

    def test_graph_edges_in_sqlite(self, e2e):
        """Spec: ≥1 graph edge in the edge table — Stage 12.5 must have run."""
        count = e2e["conn"].execute(
            "SELECT COUNT(*) FROM edge WHERE from_chunk_id IN "
            "(SELECT chunk_id FROM chunk WHERE ckb_id=?)",
            (e2e["ckb_id"],),
        ).fetchone()[0]
        assert count >= 1, "No graph edges — Stage 12.5 graph wiring not reached"

    def test_metrics_rows_match_url_count(self, e2e):
        """Spec: exactly one metrics_source row per submitted URL."""
        n = len(_E2E_URLS)
        count = e2e["conn"].execute(
            "SELECT COUNT(*) FROM metrics_source WHERE ingest_run_id=?",
            (e2e["result"].ingest_run_id,),
        ).fetchone()[0]
        assert count == n, f"Expected {n} metrics rows (one per URL), got {count}"

    def test_ingest_report_counts(self, e2e):
        """Spec: report counts match the number of submitted URLs."""
        n = len(_E2E_URLS)
        report = generate_ingest_report(e2e["conn"], e2e["result"].ingest_run_id)
        assert report.summary["sources_submitted"] == n
        assert len(report.sources) == n

    def test_check_readiness_returns_true(self, e2e):
        """Spec: check_readiness() returns True for the completed CKB."""
        ok = check_readiness(
            e2e["conn"], e2e["ckb_id"], e2e["config"],
            cache_root=str(e2e["tmp"] / "ckb"),
        )
        assert ok is True, "check_readiness() returned False after successful ingest"

    # ---- Pipeline quality invariants ----

    def test_at_least_one_source_not_failed(self, e2e):
        """At least 1 URL must reach OK or DEGRADED — not all can fail."""
        r = e2e["result"]
        assert r.sources_ok + r.sources_degraded >= 1, (
            f"ALL sources failed: ok={r.sources_ok}, "
            f"degraded={r.sources_degraded}, failed={r.sources_failed} — "
            f"check test_aaa_source_status_report output"
        )

    def test_total_chunks_positive(self, e2e):
        """Total chunk count from run_ingest() result must be > 0."""
        assert e2e["result"].total_chunks > 0, "No chunks produced — pipeline broken"

    def test_active_chunks_positive_in_db(self, e2e):
        """Active chunk count in SQLite is independent confirmation of chunk production."""
        count = e2e["conn"].execute(
            "SELECT COUNT(*) FROM chunk WHERE ckb_id=? AND active=1",
            (e2e["ckb_id"],),
        ).fetchone()[0]
        assert count > 0

    def test_source_statuses_all_terminal(self, e2e):
        """All source rows must be in terminal state: 'done' or 'failed'."""
        rows = e2e["conn"].execute(
            "SELECT status FROM source WHERE ckb_id=?", (e2e["ckb_id"],)
        ).fetchall()
        for row in rows:
            assert row["status"] in {"done", "failed"}, \
                f"Source in non-terminal status: {row['status']}"

    def test_done_sources_each_have_active_doc(self, e2e):
        """Every source with status='done' must have exactly one active doc row."""
        done_srcs = e2e["conn"].execute(
            "SELECT source_id FROM source WHERE ckb_id=? AND status='done'",
            (e2e["ckb_id"],),
        ).fetchall()
        for row in done_srcs:
            doc = e2e["conn"].execute(
                "SELECT doc_id FROM doc WHERE source_id=? AND active=1",
                (row["source_id"],),
            ).fetchone()
            assert doc is not None, f"Done source {row['source_id']} has no active doc"

    def test_source_count_matches_url_count(self, e2e):
        """Exactly one source row per submitted URL."""
        n = len(_E2E_URLS)
        count = e2e["conn"].execute(
            "SELECT COUNT(*) FROM source WHERE ckb_id=?", (e2e["ckb_id"],)
        ).fetchone()[0]
        assert count == n, f"Expected {n} source rows, got {count}"

    # ---- Graph stage assertions ----

    def test_adjacent_edges_exist(self, e2e):
        """Adjacent edges must exist — Wikipedia pages produce many-chunk docs."""
        count = e2e["conn"].execute(
            "SELECT COUNT(*) FROM edge WHERE edge_type='adjacent' AND from_chunk_id IN "
            "(SELECT chunk_id FROM chunk WHERE ckb_id=?)",
            (e2e["ckb_id"],),
        ).fetchone()[0]
        assert count >= 1, "No 'adjacent' edges found — Stage 12.5 graph wiring broken"

    def test_edge_types_all_valid(self, e2e):
        """All edge_type values must be in the known set {adjacent, parent, references, defines, suggested}."""
        valid = {"adjacent", "parent", "references", "defines", "suggested"}
        rows = e2e["conn"].execute(
            "SELECT DISTINCT edge_type FROM edge WHERE from_chunk_id IN "
            "(SELECT chunk_id FROM chunk WHERE ckb_id=?)",
            (e2e["ckb_id"],),
        ).fetchall()
        for row in rows:
            assert row["edge_type"] in valid, f"Unknown edge_type: {row['edge_type']}"

    def test_edge_from_chunk_ids_reference_real_chunks(self, e2e):
        """Every edge.from_chunk_id must reference a chunk in the chunk table."""
        orphans = e2e["conn"].execute(
            "SELECT COUNT(*) FROM edge e "
            "WHERE e.from_chunk_id IN (SELECT chunk_id FROM chunk WHERE ckb_id=?) "
            "AND NOT EXISTS (SELECT 1 FROM chunk c WHERE c.chunk_id = e.from_chunk_id)",
            (e2e["ckb_id"],),
        ).fetchone()[0]
        assert orphans == 0, f"{orphans} edges reference non-existent from_chunk_id"

    # ---- Metrics CP-14 fix assertions ----

    def test_graph_time_ms_nonzero_for_done_sources(self, e2e):
        """Done sources must have graph_time_ms > 0 in metrics — Stage 12.5 ran."""
        rows = e2e["conn"].execute(
            "SELECT m.graph_time_ms FROM metrics_source m "
            "JOIN source s ON m.source_id = s.source_id "
            "WHERE m.ingest_run_id=? AND s.status='done'",
            (e2e["result"].ingest_run_id,),
        ).fetchall()
        assert len(rows) > 0, "No 'done' sources found — all URLs failed"
        assert any(r["graph_time_ms"] > 0 for r in rows), \
            "graph_time_ms is 0 for all done sources — Stage 12.5 timing not recorded"

    def test_bm25_time_ms_zero_all_per_source_rows(self, e2e):
        """bm25_time_ms must be 0 in every per-source metrics row (CKB-level only)."""
        rows = e2e["conn"].execute(
            "SELECT source_id, bm25_time_ms FROM metrics_source WHERE ingest_run_id=?",
            (e2e["result"].ingest_run_id,),
        ).fetchall()
        for row in rows:
            assert row["bm25_time_ms"] == 0, \
                f"Source {row['source_id']} has bm25_time_ms={row['bm25_time_ms']}, expected 0"

    def test_ingest_run_stats_json_contains_bm25_time_ms(self, e2e):
        """ingest_run.stats_json must have bm25_time_ms — the CKB-level BM25 timer."""
        row = e2e["conn"].execute(
            "SELECT stats_json FROM ingest_run WHERE ingest_run_id=?",
            (e2e["result"].ingest_run_id,),
        ).fetchone()
        assert row is not None
        stats = json.loads(row["stats_json"])
        assert "bm25_time_ms" in stats, "bm25_time_ms missing from ingest_run.stats_json"
        assert isinstance(stats["bm25_time_ms"], int)
        assert stats["bm25_time_ms"] >= 0

    # ---- Filesystem artifacts ----

    def test_bm25_artifacts_on_disk(self, e2e):
        """Both bm25_index.bin and bm25_docmap.json must exist."""
        bm25_dir = e2e["tmp"] / "ckb" / e2e["ckb_id"] / "indexes" / "bm25"
        assert (bm25_dir / "bm25_index.bin").exists(), "bm25_index.bin not written"
        assert (bm25_dir / "bm25_docmap.json").exists(), "bm25_docmap.json not written"

    def test_qdrant_dir_exists(self, e2e):
        """Qdrant local storage directory must be created by the ingest run."""
        assert (e2e["tmp"] / "ckb" / e2e["ckb_id"] / "qdrant").exists(), \
            "Qdrant directory not created"

    def test_manifest_json_valid_fields(self, e2e):
        """Manifest must be valid JSON with correct embedding model and dim."""
        manifest_dir = e2e["tmp"] / "ckb" / e2e["ckb_id"] / "manifest"
        manifest = json.loads(next(manifest_dir.glob("manifest_*.json")).read_text())
        required_keys = {
            "manifest_version", "ckb_id", "ingest_run_id", "created_at",
            "embedding", "qdrant", "bm25", "stats",
        }
        assert required_keys <= manifest.keys(), \
            f"Missing keys: {required_keys - manifest.keys()}"
        assert manifest["ckb_id"] == e2e["ckb_id"]
        assert manifest["embedding"]["model_id"] == "snowflake-arctic-embed2:568m"
        assert manifest["embedding"]["dim"] == 1024
        assert manifest["stats"]["total_sources"] == len(_E2E_URLS)

    def test_ingest_run_status_completed(self, e2e):
        """ingest_run.status must be 'completed' after successful run."""
        row = e2e["conn"].execute(
            "SELECT status FROM ingest_run WHERE ingest_run_id=?",
            (e2e["result"].ingest_run_id,),
        ).fetchone()
        assert row is not None
        assert row["status"] == "completed"

    # ---- Report field completeness ----

    def test_report_source_dicts_have_all_required_fields(self, e2e):
        """Every per-source dict in the report must carry all §19.2 fields."""
        report = generate_ingest_report(e2e["conn"], e2e["result"].ingest_run_id)
        required = {
            "url_original", "status", "fetch_method", "quality_tier",
            "quality_score", "chunk_count", "ocr_used",
            "duplicates_skipped_count", "boilerplate_excluded_count", "error_reason",
        }
        for src in report.sources:
            missing = required - src.keys()
            assert not missing, f"Report source missing fields: {missing}"

    def test_report_url_originals_match_submitted_urls(self, e2e):
        """Report source url_original values must exactly match the submitted URL set."""
        report = generate_ingest_report(e2e["conn"], e2e["result"].ingest_run_id)
        reported_urls = {src["url_original"] for src in report.sources}
        assert reported_urls == set(_E2E_URLS), (
            f"Missing from report: {set(_E2E_URLS) - reported_urls}\n"
            f"Unexpected in report: {reported_urls - set(_E2E_URLS)}"
        )

    # ---- Failure-mode correctness ----

    def test_known_failure_urls_correct_error_reason(self, e2e):
        """Deterministic failure URLs must produce a fetch-taxonomy error_reason.

        Accepts fetch_connection_error as an alternative to the exact expected reason
        because httpbin.org may be unreachable on the test host (e.g. blocked network).
        The assertion still catches broken routing (parse_error, pipeline_error, etc.).
        """
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        for url, expected_reason in _EXPECTED_FAILURES.items():
            assert url in by_url, f"URL not found in source table: {url}"
            actual = by_url[url]["error_reason"]
            assert actual in {expected_reason, "fetch_connection_error"}, (
                f"URL: {url}\n"
                f"  expected error_reason = {expected_reason!r} (or 'fetch_connection_error' if host unreachable)\n"
                f"  got     error_reason = {actual!r}"
            )

    def test_known_failure_urls_all_have_failed_status(self, e2e):
        """Every URL in _EXPECTED_FAILURES must end up with status='failed'."""
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        for url in _EXPECTED_FAILURES:
            status = by_url[url]["status"]
            assert status == "failed", (
                f"URL {url} expected status='failed', got '{status}'"
            )

    # ---- Per-category coverage ----

    def test_html_wikipedia_not_all_failed(self, e2e):
        """At least 1 Wikipedia article must succeed — HTML parsing is not completely broken."""
        wiki_urls = [u for u in _EXPECTED_HTML_SUCCESS if "wikipedia.org" in u]
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        successes = [u for u in wiki_urls if by_url.get(u, {})["status"] == "done"]
        failures = [u for u in wiki_urls if by_url.get(u, {})["status"] == "failed"]
        assert len(successes) >= 1, (
            f"ALL {len(wiki_urls)} Wikipedia pages failed.\n"
            f"Failure reasons: { {u: by_url[u]['error_reason'] for u in failures} }\n"
            f"Check test_aaa_source_status_report output with -s"
        )

    def test_html_docs_not_all_failed(self, e2e):
        """At least 1 Python docs page must succeed — stable HTML, should always parse."""
        docs_urls = [u for u in _EXPECTED_HTML_SUCCESS if "docs.python.org" in u]
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        successes = [u for u in docs_urls if by_url.get(u, {})["status"] == "done"]
        failures = [u for u in docs_urls if by_url.get(u, {})["status"] == "failed"]
        assert len(successes) >= 1, (
            f"ALL {len(docs_urls)} Python docs pages failed.\n"
            f"Failure reasons: { {u: by_url[u]['error_reason'] for u in failures} }"
        )

    def test_pdf_sources_attempted(self, e2e):
        """All PDF URLs must have been attempted (source row exists, any terminal status)."""
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        for url in _EXPECTED_PDF:
            assert url in by_url, f"PDF URL missing from source table: {url}"
            assert by_url[url]["status"] in {"done", "failed"}, \
                f"PDF URL {url} in non-terminal status: {by_url[url]['status']}"

    def test_failed_sources_have_no_chunks(self, e2e):
        """Sources with status='failed' must have chunk_count=0 in metrics."""
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        for url, row in by_url.items():
            if row["status"] == "failed":
                chunks = row["chunk_count"] or 0
                assert chunks == 0, (
                    f"Failed source {url} has chunk_count={chunks}, expected 0"
                )

    def test_done_sources_have_positive_chunk_count(self, e2e):
        """Sources with status='done' must have chunk_count > 0 in metrics."""
        by_url = {row["url_original"]: row for row in e2e["source_rows"]}
        for url, row in by_url.items():
            if row["status"] == "done":
                chunks = row["chunk_count"] or 0
                assert chunks > 0, (
                    f"Done source {url} has chunk_count=0 — chunking or metrics broken"
                )
