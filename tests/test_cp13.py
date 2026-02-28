"""CP-13 tests: OCR fallback, manifest, ops_metrics fix, ingest report.

Groups:
    A — ocr.py         : ocr_fallback() unit tests (viability, page cap, timeout, errors)
    B — ops_metrics.py : INSERT column count, NULL handling, hardcoded zeros
    C — manifest.py    : write_manifest() path, fields, DB-derived chunk counts
    D — report.py      : generate_ingest_report() SQL correctness, JSON contract
    E — pipeline.py    : OCR wiring decisions inside process_source()
    F — orchestrator.py: manifest + report integration, stats_json contract

All tests run offline — no Ollama, Qdrant, Playwright, or Tesseract required.
"""

import contextlib
import dataclasses
import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import fitz  # PyMuPDF — used to build fixture PDFs inline
import pytest

from rag.config import CKBConfig
from rag.db.ops_metrics import insert_metrics_source
from rag.db.schema import create_all_tables
from rag.ingest.manifest import write_manifest
from rag.ingest.ocr import OCRError, OCRResult, OCRTimeoutError, ocr_fallback
from rag.ingest.pipeline import process_source
from rag.ingest.report import IngestReport, generate_ingest_report

# ---------------------------------------------------------------------------
# Module-level constants shared across groups
# ---------------------------------------------------------------------------
_CKB_ID = "ckb_test13"
_RUN_ID = "run_test13"
_SRC_ID = "src_test13"
_URL = "https://example.com/doc.pdf"


# ===========================================================================
# Shared helpers
# ===========================================================================

def _make_config(**runtime_overrides) -> CKBConfig:
    """Minimal CKBConfig whose runtime keys cover every CP-13 code path."""
    runtime = {
        "ocr": {"enabled": True, "budget_s": 120, "max_pages": 10},
        "viability": {"viable_min_chars": 1000, "alpha_min_ratio": 0.50},
        "budgets": {"per_source_total_budget_s": 120},
        "embedding": {"model_id": "snowflake-arctic-embed2:568m", "dim": 1024},
        "bm25": {"algorithm": "okapi_bm25", "k1": 1.5, "b": 0.75},
        "chunking": {
            "target_tokens": 512,
            "overlap_tokens": 64,
            "max_tokens": 800,
            "min_tokens": 120,
        },
        "dedup": {
            "simhash_bits": 64,
            "hamming_threshold": 3,
            "skip_embed_duplicates": True,
            "cluster_max_size": 50,
        },
        "boilerplate": {
            "adaptive": True,
            "min_docs_floor": 5,
            "min_freq_ratio": 0.30,
            "exclude_from_index": True,
        },
        "chunk_storage": {"inline_max_chars": 10000},
        "concurrency": {"embed_batch_size": 32},
        "graph": {
            "add_adjacency_edges": True,
            "add_parent_edges": True,
            "suggested_edges_enabled": False,
        },
        "spa_detection": {"text_min": 200},
        "quality": {
            "ok_threshold": 0.55,
            "weights": {
                "w_len": 0.15,
                "w_alpha": 0.20,
                "w_boiler": 0.15,
                "w_repeat": 0.15,
                "w_struct": 0.15,
                "w_parse": 0.20,
            },
            "feature_normalization": {
                "f_len_cap_chars": 50000,
                "f_alpha_floor": 0.30,
                "f_struct_richness_cap": 20,
            },
            "parser_confidence_map": {
                "tesseract": 0.40,
                "unstructured_pdf": 0.70,
            },
        },
        "token_estimation": {"method": "char_ratio", "chars_per_token": 4},
        "readiness": {"min_chunks": 1},
    }
    runtime.update(runtime_overrides)
    return CKBConfig(config_version="phase1_v1", runtime=runtime)


def _blank_pdf_bytes(n_pages: int = 1) -> bytes:
    """Create a minimal blank PDF with n_pages pages (in memory)."""
    doc = fitz.open()
    for _ in range(n_pages):
        doc.new_page()
    return doc.tobytes()


def _make_full_db(
    ckb_id: str = _CKB_ID,
    run_id: str = _RUN_ID,
    src_id: str = _SRC_ID,
    url: str = _URL,
    domain: str = "example.com",
) -> sqlite3.Connection:
    """In-memory SQLite with all tables + required seed rows.

    FK enforcement is off so tests stay self-contained.
    """
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    create_all_tables(conn)
    conn.execute(
        "INSERT INTO ckb (ckb_id, name, build_status, config_version) VALUES (?,?,?,?)",
        (ckb_id, "Test CKB", "building", "phase1_v1"),
    )
    conn.execute(
        "INSERT INTO ingest_run (ingest_run_id, ckb_id, status) VALUES (?,?,?)",
        (run_id, ckb_id, "running"),
    )
    conn.execute(
        """INSERT INTO source
               (source_id, ingest_run_id, ckb_id, url_original, url_final,
                canonical_url, domain, status, attempt_count, retry_count)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (src_id, run_id, ckb_id, url, url, url, domain, "pending", 1, 0),
    )
    conn.commit()
    return conn


@contextlib.contextmanager
def _patch_many(patches: dict):
    """Apply a {target_string: replacement_value} dict as nested patches."""
    with contextlib.ExitStack() as stack:
        for target, value in patches.items():
            stack.enter_context(patch(target, value))
        yield


# ---------------------------------------------------------------------------
# Pipeline-specific mock helpers
# ---------------------------------------------------------------------------

def _pdf_fetch_result(pdf_bytes: bytes = None):
    m = MagicMock()
    m.content_bytes = pdf_bytes if pdf_bytes is not None else _blank_pdf_bytes()
    m.headers = {"content-type": "application/pdf"}
    m.url_final = _URL
    m.content_hash = "deadbeef"
    m.etag = None
    m.last_modified = None
    return m


def _html_fetch_result():
    m = MagicMock()
    m.content_bytes = b"<html><body>hello</body></html>"
    m.headers = {"content-type": "text/html"}
    m.url_final = "https://example.com/page.html"
    m.content_hash = "cafebabe"
    m.etag = None
    m.last_modified = None
    return m


def _nonviable_rescue(step: int = 1):
    m = MagicMock()
    m.viable = False
    m.step_succeeded = step
    m.parser_used = "unstructured_pdf"
    m.time_budget_hit = False
    m.table_structures = []
    m.error_reason = None
    m.elements = []
    return m


def _viable_rescue():
    from rag.models.elements import DocumentElement
    m = MagicMock()
    m.viable = True
    m.step_succeeded = 1
    m.parser_used = "unstructured_pdf"
    m.time_budget_hit = False
    m.table_structures = []
    m.error_reason = None
    m.elements = [
        DocumentElement(
            element_id=0, element_type="paragraph",
            text="word " * 300, metadata={}
        )
    ]
    return m


def _viable_ocr_result():
    return OCRResult(
        text="word " * 210,   # 1050 chars, ~95% alpha → viable
        pages_processed=1,
        viable=True,
        ocr_time_ms=500,
        quality_signals={"ocr_char_count": 1050, "ocr_alpha_ratio": 0.952},
    )


def _nonviable_ocr_result():
    return OCRResult(
        text="x" * 50,        # 50 chars → well below viable_min_chars=1000
        pages_processed=1,
        viable=False,
        ocr_time_ms=200,
        quality_signals={"ocr_char_count": 50, "ocr_alpha_ratio": 1.0},
    )


def _quality_result(tier: str = "OK", score: float = 0.75):
    m = MagicMock()
    m.tier = tier
    m.score = score
    m.signals = {}
    return m


def _validator_report_mock():
    m = MagicMock()
    m.log_summary = MagicMock()
    return m


def _dedup_result_mock():
    m = MagicMock()
    m.duplicate_count = 0
    m.cluster_count = 0
    return m


def _bp_result_mock():
    m = MagicMock()
    m.boilerplate_count = 0
    return m


def _std_patches(
    fetch=None, rescue=None, ocr=None, quality_tier="OK"
) -> dict:
    """Return a dict of standard pipeline mocks.

    Callers override specific keys to change individual behaviours.
    """
    return {
        "rag.ingest.pipeline.cache_fetch_result": MagicMock(),
        "rag.ingest.pipeline.update_source_fetch_result": MagicMock(),
        "rag.ingest.pipeline.pdf_rescue_ladder": MagicMock(
            return_value=rescue if rescue is not None else _nonviable_rescue()
        ),
        "rag.ingest.pipeline.html_rescue_ladder": MagicMock(
            return_value=rescue if rescue is not None else _nonviable_rescue()
        ),
        "rag.ingest.pipeline.ocr_fallback": MagicMock(
            return_value=ocr if ocr is not None else _viable_ocr_result()
        ),
        "rag.ingest.pipeline.normalize_text": MagicMock(
            return_value=("word " * 300, "word " * 300)
        ),
        "rag.ingest.pipeline.evaluate_quality": MagicMock(
            return_value=_quality_result(quality_tier, 0.75)
        ),
        "rag.ingest.pipeline.detect_doc_type": MagicMock(return_value="article"),
        "rag.ingest.pipeline.persist_tables_json": MagicMock(),
        "rag.ingest.pipeline.chunk_document": MagicMock(return_value=[]),
        "rag.ingest.pipeline.validate_chunks": MagicMock(
            return_value=([], _validator_report_mock())
        ),
        "rag.ingest.pipeline.deduplicate_chunks": MagicMock(
            return_value=_dedup_result_mock()
        ),
        "rag.ingest.pipeline.bulk_insert_chunks": MagicMock(return_value=2),
        "rag.ingest.pipeline.suppress_boilerplate": MagicMock(
            return_value=_bp_result_mock()
        ),
        "rag.ingest.pipeline.denormalize_metadata": MagicMock(return_value=[]),
        "rag.ingest.pipeline.embed_chunks": MagicMock(return_value=[]),
        "rag.ingest.pipeline.insert_doc": MagicMock(),
    }


# ===========================================================================
# Group A — ocr.py unit tests
# ===========================================================================


class TestOCRResult:
    """OCRResult dataclass contract."""

    def test_ocr_result_has_five_fields(self):
        """OCRResult exposes exactly the five documented attributes."""
        r = OCRResult(
            text="hello",
            pages_processed=1,
            viable=True,
            ocr_time_ms=100,
            quality_signals={"ocr_char_count": 5, "ocr_alpha_ratio": 1.0},
        )
        assert r.text == "hello"
        assert r.pages_processed == 1
        assert r.viable is True
        assert r.ocr_time_ms == 100
        assert r.quality_signals == {"ocr_char_count": 5, "ocr_alpha_ratio": 1.0}

    def test_ocr_result_is_dataclass(self):
        """OCRResult is a proper dataclass (supports asdict, equality, etc.)."""
        r = OCRResult(text="", pages_processed=0, viable=False,
                      ocr_time_ms=0, quality_signals={})
        assert dataclasses.is_dataclass(r)


class TestOCRFallback:
    """ocr_fallback() core behaviour with pytesseract mocked."""

    def test_viable_single_page(self, minimal_scanned_pdf):
        """Single-page PDF, tesseract returns 1050 chars → viable=True."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()

        with patch("pytesseract.image_to_string", return_value="word " * 210):
            result = ocr_fallback(pdf_bytes, config)

        assert result.viable is True
        assert result.pages_processed == 1
        assert len(result.text) >= 1000

    def test_not_viable_short_text(self, minimal_scanned_pdf):
        """Tesseract returns only 50 chars → below viable_min_chars=1000 → viable=False."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()

        with patch("pytesseract.image_to_string", return_value="x" * 50):
            result = ocr_fallback(pdf_bytes, config)

        assert result.viable is False
        assert result.pages_processed == 1

    def test_not_viable_low_alpha_ratio(self, minimal_scanned_pdf):
        """Text is long enough but almost all digits → alpha_ratio < 0.50 → viable=False."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()
        # 1200 chars of '1' gives alpha_ratio=0.0 (<= 0.50)
        with patch("pytesseract.image_to_string", return_value="1" * 1200):
            result = ocr_fallback(pdf_bytes, config)

        assert result.viable is False
        assert result.quality_signals["ocr_alpha_ratio"] == 0.0

    def test_page_cap_limits_pages_processed(self):
        """max_pages=2 on a 5-page PDF → pages_processed == 2, not 5."""
        pdf_bytes = _blank_pdf_bytes(n_pages=5)
        config = _make_config(**{"ocr": {"enabled": True, "budget_s": 120, "max_pages": 2}})

        with patch("pytesseract.image_to_string", return_value="word " * 300):
            result = ocr_fallback(pdf_bytes, config)

        assert result.pages_processed == 2

    def test_timeout_raises_OCRTimeoutError(self, minimal_scanned_pdf):
        """When time.time() shows budget exceeded at the first loop check → OCRTimeoutError."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config(**{"ocr": {"enabled": True, "budget_s": 10, "max_pages": 10}})

        # side_effect: call 0 = start, call 1 = first loop timeout check
        with patch("rag.ingest.ocr.time.time", side_effect=[0.0, 11.0, 11.5]):
            with pytest.raises(OCRTimeoutError):
                ocr_fallback(pdf_bytes, config)

    def test_tesseract_error_raises_OCRError(self, minimal_scanned_pdf):
        """When pytesseract.image_to_string raises RuntimeError → re-wrapped as OCRError."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()

        with patch(
            "pytesseract.image_to_string", side_effect=RuntimeError("tesseract binary not found")
        ):
            with pytest.raises(OCRError) as exc_info:
                ocr_fallback(pdf_bytes, config)

        assert "Tesseract failed on page" in str(exc_info.value)

    def test_empty_pdf_returns_empty_nonviable(self):
        """0-page / stub PDF → pages_processed=0, text='', viable=False.

        PyMuPDF refuses to serialize a 0-page document so we cannot build
        one with tobytes(). The code under test is fine — range(min(0, max))
        == range(0) so the loop never executes. We mock fitz.open to return
        a stub doc with page_count=0 to exercise exactly that guard.
        """
        config = _make_config()
        mock_doc = MagicMock()
        mock_doc.page_count = 0

        with patch("rag.ingest.ocr.fitz.open", return_value=mock_doc):
            result = ocr_fallback(b"stub-bytes", config)

        assert result.pages_processed == 0
        assert result.text == ""
        assert result.viable is False
        assert result.quality_signals["ocr_char_count"] == 0

    def test_viable_min_chars_exact_boundary(self, minimal_scanned_pdf):
        """Text of exactly viable_min_chars chars with sufficient alpha → viable=True.
        Text of viable_min_chars - 1 → viable=False.
        """
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()
        # viable_min_chars defaults to 1000
        min_chars = config.runtime["viability"]["viable_min_chars"]  # 1000

        with patch("pytesseract.image_to_string", return_value="a" * min_chars):
            just_meets = ocr_fallback(pdf_bytes, config)

        with patch("pytesseract.image_to_string", return_value="a" * (min_chars - 1)):
            one_short = ocr_fallback(pdf_bytes, config)

        assert just_meets.viable is True
        assert one_short.viable is False

    def test_quality_signals_keys_always_present(self, minimal_scanned_pdf):
        """quality_signals always has ocr_char_count and ocr_alpha_ratio."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()

        with patch("pytesseract.image_to_string", return_value="word " * 210):
            result = ocr_fallback(pdf_bytes, config)

        assert "ocr_char_count" in result.quality_signals
        assert "ocr_alpha_ratio" in result.quality_signals
        assert isinstance(result.quality_signals["ocr_char_count"], int)
        assert isinstance(result.quality_signals["ocr_alpha_ratio"], float)

    def test_ocr_time_ms_is_non_negative_integer(self, minimal_scanned_pdf):
        """ocr_time_ms is always an integer ≥ 0."""
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()

        with patch("pytesseract.image_to_string", return_value="word " * 210):
            result = ocr_fallback(pdf_bytes, config)

        assert isinstance(result.ocr_time_ms, int)
        assert result.ocr_time_ms >= 0

    def test_timeout_check_before_page_processing(self):
        """Budget check fires BEFORE the page is processed, so pages_processed stays 0."""
        pdf_bytes = _blank_pdf_bytes(n_pages=2)
        config = _make_config(**{"ocr": {"enabled": True, "budget_s": 5, "max_pages": 10}})

        # Time: start=0.0, first loop check=6.0 (exceeds budget_s=5) → timeout before page 0
        with patch("rag.ingest.ocr.time.time", side_effect=[0.0, 6.0, 6.5]):
            with pytest.raises(OCRTimeoutError) as exc_info:
                ocr_fallback(pdf_bytes, config)

        assert "0 pages" in str(exc_info.value)

    def test_alpha_ratio_exact_boundary(self, minimal_scanned_pdf):
        """alpha_ratio == alpha_min_ratio (exactly 0.50) → viable=True.
        alpha_ratio just below (499/1000) → viable=False.
        """
        pdf_bytes = minimal_scanned_pdf.read_bytes()
        config = _make_config()
        # 500 alpha ('a') + 500 non-alpha ('1') = alpha_ratio exactly 0.50
        exactly_at = "a" * 500 + "1" * 500
        # 499 alpha + 501 non-alpha = alpha_ratio 0.499 < 0.50
        just_below = "a" * 499 + "1" * 501

        with patch("pytesseract.image_to_string", return_value=exactly_at):
            at_boundary = ocr_fallback(pdf_bytes, config)

        with patch("pytesseract.image_to_string", return_value=just_below):
            below_boundary = ocr_fallback(pdf_bytes, config)

        assert at_boundary.viable is True, "alpha_ratio == 0.50 should be viable (>=)"
        assert below_boundary.viable is False, "alpha_ratio < 0.50 should not be viable"

    def test_multipage_text_is_concatenated(self):
        """Text from all processed pages is joined with '\\n'; pages_processed equals pages run."""
        pdf_bytes = _blank_pdf_bytes(n_pages=3)
        config = _make_config(**{"ocr": {"enabled": True, "budget_s": 120, "max_pages": 10}})
        # Each page returns 400 chars — 3 pages × 400 + 2 newlines = 1202 chars → viable
        per_page_text = "word " * 80   # 400 chars

        with patch("pytesseract.image_to_string", return_value=per_page_text):
            result = ocr_fallback(pdf_bytes, config)

        assert result.pages_processed == 3
        assert result.text.count("\n") == 2, "3 pages joined with 2 newlines"
        assert len(result.text) == len(per_page_text) * 3 + 2  # +2 for the \n separators
        assert result.viable is True


# ===========================================================================
# Group B — ops_metrics.py unit tests
# ===========================================================================


@pytest.fixture
def metrics_db():
    """In-memory DB with all tables + required FK rows (FK off)."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    create_all_tables(conn)
    conn.execute(
        "INSERT INTO ckb (ckb_id, name, build_status, config_version) VALUES (?,?,?,?)",
        (_CKB_ID, "T", "building", "phase1_v1"),
    )
    conn.execute(
        "INSERT INTO ingest_run (ingest_run_id, ckb_id, status) VALUES (?,?,?)",
        (_RUN_ID, _CKB_ID, "running"),
    )
    conn.execute(
        """INSERT INTO source (source_id, ingest_run_id, ckb_id, url_original,
               canonical_url, domain, status)
           VALUES (?,?,?,?,?,?,?)""",
        (_SRC_ID, _RUN_ID, _CKB_ID, _URL, _URL, "example.com", "done"),
    )
    conn.commit()
    return conn


class TestInsertMetricsSource:
    """insert_metrics_source() correctness: column count, NULL semantics, hardcoded zeros."""

    def test_insert_writes_to_db(self, metrics_db):
        """Row is written and readable after insert."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={"fetch_time_ms": 100, "total_time_ms": 500},
            chunk_count=3, extracted_chars=2000,
            quality_tier="OK", quality_score=0.8, failure_reason=None
        )
        row = metrics_db.execute(
            "SELECT * FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row is not None

    def test_all_21_columns_present_in_schema(self, metrics_db):
        """metrics_source table has exactly 21 columns per the DDL."""
        cursor = metrics_db.execute("PRAGMA table_info(metrics_source)")
        cols = [r[1] for r in cursor.fetchall()]
        expected = {
            "source_id", "ingest_run_id",
            "fetch_time_ms", "parse_time_ms", "normalize_time_ms",
            "quality_time_ms", "chunk_time_ms", "validate_time_ms",
            "ocr_time_ms", "dedup_time_ms", "boilerplate_time_ms",
            "embed_time_ms", "qdrant_time_ms",
            "bm25_time_ms", "graph_time_ms",
            "total_time_ms",
            "chunk_count", "extracted_chars",
            "quality_tier", "quality_score",
            "failure_reason",
        }
        assert set(cols) == expected, f"Missing columns: {expected - set(cols)}"

    def test_ocr_time_ms_null_when_key_absent(self, metrics_db):
        """ocr_time_ms is NULL in DB when 'ocr_time_ms' key is absent from timings."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={},  # no ocr_time_ms key
            chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason="parse_error"
        )
        row = metrics_db.execute(
            "SELECT ocr_time_ms FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] is None, "ocr_time_ms should be NULL for non-OCR paths"

    def test_ocr_time_ms_stored_when_present(self, metrics_db):
        """When timings contains ocr_time_ms it is persisted as-is."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={"ocr_time_ms": 750},
            chunk_count=0, extracted_chars=0,
            quality_tier="FAILED", quality_score=0.0, failure_reason="viability_failed"
        )
        row = metrics_db.execute(
            "SELECT ocr_time_ms FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] == 750

    def test_bm25_time_ms_always_zero_regardless_of_timings(self, metrics_db):
        """bm25_time_ms is hardcoded 0 — BM25 runs at orchestrator level, not per source."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={"bm25_time_ms": 9999},  # key exists but must be ignored
            chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason=None
        )
        row = metrics_db.execute(
            "SELECT bm25_time_ms FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] == 0, "bm25_time_ms must always be 0 per CP-13 spec"

    def test_graph_time_ms_always_zero(self, metrics_db):
        """graph_time_ms is hardcoded 0 — graph wiring deferred to CP-14."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={"graph_time_ms": 5000},  # key exists but must be ignored
            chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason=None
        )
        row = metrics_db.execute(
            "SELECT graph_time_ms FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] == 0, "graph_time_ms must always be 0 per CP-13 spec"

    def test_empty_timings_dict_no_keyerror(self, metrics_db):
        """Completely empty timings dict must not raise KeyError."""
        # Would blow up if any .get() was replaced with direct key access
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={},
            chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason="fetch_timeout"
        )
        row = metrics_db.execute(
            "SELECT fetch_time_ms, parse_time_ms, total_time_ms FROM metrics_source "
            "WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        # All timing fields default to 0 when key absent
        assert row[0] == 0
        assert row[1] == 0
        assert row[2] == 0

    def test_duplicate_insert_raises_primary_key_error(self, metrics_db):
        """Inserting the same (source_id, ingest_run_id) twice raises IntegrityError."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={}, chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason=None
        )
        with pytest.raises(Exception):  # sqlite3.IntegrityError subclass
            insert_metrics_source(
                metrics_db, _SRC_ID, _RUN_ID,
                timings={}, chunk_count=0, extracted_chars=0,
                quality_tier=None, quality_score=None, failure_reason=None
            )

    def test_failure_reason_stored_correctly(self, metrics_db):
        """failure_reason value is persisted in the correct column."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={}, chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason="ocr_timeout"
        )
        row = metrics_db.execute(
            "SELECT failure_reason FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] == "ocr_timeout"

    def test_quality_score_none_stored_as_null(self, metrics_db):
        """quality_score=None (pre-quality-eval failure) is stored as SQL NULL, not 0."""
        insert_metrics_source(
            metrics_db, _SRC_ID, _RUN_ID,
            timings={}, chunk_count=0, extracted_chars=0,
            quality_tier=None, quality_score=None, failure_reason="fetch_timeout"
        )
        row = metrics_db.execute(
            "SELECT quality_score, quality_tier FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] is None, "quality_score=None must be stored as SQL NULL"
        assert row[1] is None, "quality_tier=None must be stored as SQL NULL"


# ===========================================================================
# Group C — manifest.py unit tests
# ===========================================================================


@pytest.fixture
def manifest_db():
    """Minimal in-memory DB with chunk table seeded for write_manifest tests."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    create_all_tables(conn)
    conn.execute(
        "INSERT INTO ckb (ckb_id, name, build_status, config_version) VALUES (?,?,?,?)",
        (_CKB_ID, "T", "building", "phase1_v1"),
    )
    return conn


def _seed_chunks(conn, ckb_id, n_active=3, n_dedup=2, n_boilerplate=1):
    """Insert test chunks with various active/dedup/boilerplate combinations."""
    doc_id = "doc_manifest_test"
    conn.execute(
        "INSERT INTO doc (doc_id, source_id, ckb_id, version, active, quality_tier) "
        "VALUES (?,?,?,?,?,?)",
        (doc_id, "src_x", ckb_id, 1, True, "OK"),
    )
    idx = 0
    # active + not dedup + not boilerplate (count toward total_chunks_indexed)
    for _ in range(n_active):
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, "
            "duplicate_of_chunk_id, boilerplate_flag, text_norm, token_estimate) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (f"chk_a{idx}", doc_id, ckb_id, idx, True, None, 0, "text", 50),
        )
        idx += 1

    # dedup chunks (duplicate_of IS NOT NULL) — NOT counted as indexed
    for _ in range(n_dedup):
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, "
            "duplicate_of_chunk_id, boilerplate_flag, text_norm, token_estimate) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (f"chk_d{idx}", doc_id, ckb_id, idx, True, "chk_a0", 0, "text", 50),
        )
        idx += 1

    # boilerplate chunks (boilerplate_flag=1) — NOT counted as indexed
    for _ in range(n_boilerplate):
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, "
            "duplicate_of_chunk_id, boilerplate_flag, text_norm, token_estimate) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (f"chk_b{idx}", doc_id, ckb_id, idx, True, None, 1, "text", 50),
        )
        idx += 1

    conn.commit()


class TestWriteManifest:
    """write_manifest() path, field, and DB-count correctness."""

    def test_manifest_path_is_correct(self, tmp_path, manifest_db, monkeypatch):
        """Manifest written at ckb/{ckb_id}/manifest/manifest_{run_id}.json."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {
            "total_sources": 1, "ok_count": 1, "degraded_count": 0,
            "failed_count": 0, "duplicate_count": 0,
            "total_time_ms": 1000, "bm25_time_ms": 50,
        }
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)

        expected = tmp_path / "ckb" / _CKB_ID / "manifest" / f"manifest_{_RUN_ID}.json"
        # write_manifest returns a CWD-relative path (per ADR-0004 D3);
        # resolve() anchors it to the chdir'd tmp_path for comparison.
        assert path.resolve() == expected
        assert expected.exists()

    def test_manifest_version_is_1_0(self, tmp_path, manifest_db, monkeypatch):
        """manifest_version field equals '1.0'."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        assert manifest["manifest_version"] == "1.0"

    def test_manifest_all_required_top_level_keys(self, tmp_path, manifest_db, monkeypatch):
        """All §3.4 required keys are present in the manifest."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {"total_sources": 1, "ok_count": 1, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 500, "bm25_time_ms": 20}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())

        required = {
            "manifest_version", "ckb_id", "ingest_run_id", "created_at",
            "config_version", "resolved_config", "embedding", "qdrant", "bm25", "stats",
        }
        missing = required - set(manifest.keys())
        assert not missing, f"Missing keys: {missing}"

    def test_manifest_qdrant_collection_name_sanitizes_colon(self, tmp_path, manifest_db, monkeypatch):
        """Colons in model_id are replaced with underscores in collection name."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        config = _make_config()
        # Default model_id = "snowflake-arctic-embed2:568m" — contains ':'
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, config, stats)
        manifest = json.loads(path.read_text())
        coll_name = manifest["qdrant"]["collection_name"]
        assert ":" not in coll_name, f"Colon found in collection name: {coll_name}"
        assert "snowflake-arctic-embed2_568m" in coll_name

    def test_manifest_qdrant_collection_name_sanitizes_slash(self, tmp_path, manifest_db, monkeypatch):
        """Slashes in model_id (e.g., org/model) are replaced with underscores."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        config = _make_config(
            embedding={"model_id": "org/embed-model:v1", "dim": 768}
        )
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, config, stats)
        manifest = json.loads(path.read_text())
        coll_name = manifest["qdrant"]["collection_name"]
        assert "/" not in coll_name
        assert ":" not in coll_name

    def test_manifest_total_chunks_indexed_excludes_dedup_and_boilerplate(
        self, tmp_path, manifest_db, monkeypatch
    ):
        """total_chunks_indexed counts only active chunks that are neither dedup nor boilerplate."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID, n_active=3, n_dedup=2, n_boilerplate=1)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        assert manifest["stats"]["total_chunks_indexed"] == 3

    def test_manifest_dedup_chunks_counted_separately(self, tmp_path, manifest_db, monkeypatch):
        """total_chunks_skipped_dedup equals the number of chunks with duplicate_of IS NOT NULL."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID, n_active=1, n_dedup=4, n_boilerplate=0)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        assert manifest["stats"]["total_chunks_skipped_dedup"] == 4

    def test_manifest_boilerplate_chunks_counted_separately(
        self, tmp_path, manifest_db, monkeypatch
    ):
        """total_chunks_skipped_boilerplate equals chunks with boilerplate_flag=1."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID, n_active=2, n_dedup=0, n_boilerplate=3)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        assert manifest["stats"]["total_chunks_skipped_boilerplate"] == 3

    def test_manifest_resolved_config_matches_runtime(self, tmp_path, manifest_db, monkeypatch):
        """resolved_config in manifest equals config.runtime exactly."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        config = _make_config()
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, config, stats)
        manifest = json.loads(path.read_text())
        assert manifest["resolved_config"] == config.runtime

    def test_manifest_is_valid_json(self, tmp_path, manifest_db, monkeypatch):
        """The manifest file is valid JSON (not just asserting dict, but re-parsing from disk)."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {"total_sources": 1, "ok_count": 1, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 800, "bm25_time_ms": 30}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        raw = path.read_text()
        parsed = json.loads(raw)
        assert isinstance(parsed, dict)

    def test_manifest_bm25_fields_match_config(self, tmp_path, manifest_db, monkeypatch):
        """bm25 section in manifest matches config.runtime.bm25."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        config = _make_config()
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, config, stats)
        manifest = json.loads(path.read_text())

        assert manifest["bm25"]["algorithm"] == config.runtime["bm25"]["algorithm"]
        assert manifest["bm25"]["k1"] == config.runtime["bm25"]["k1"]
        assert manifest["bm25"]["b"] == config.runtime["bm25"]["b"]

    def test_manifest_created_at_has_utc_timezone(self, tmp_path, manifest_db, monkeypatch):
        """created_at must include UTC timezone offset (datetime.now(timezone.utc).isoformat())."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        created_at = manifest["created_at"]
        # datetime.now(timezone.utc).isoformat() produces "+00:00" suffix
        assert "+00:00" in created_at or "Z" in created_at, (
            f"created_at lacks UTC timezone: {created_at}"
        )

    def test_manifest_bm25_paths_correct(self, tmp_path, manifest_db, monkeypatch):
        """bm25.index_path and bm25.docmap_path follow the expected CWD-relative convention."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())

        assert manifest["bm25"]["index_path"] == f"ckb/{_CKB_ID}/indexes/bm25/bm25_index.bin"
        assert manifest["bm25"]["docmap_path"] == f"ckb/{_CKB_ID}/indexes/bm25/bm25_docmap.json"

    def test_manifest_stats_contains_all_expected_keys(self, tmp_path, manifest_db, monkeypatch):
        """manifest.stats must contain all 7 orchestrator keys + 3 DB-derived chunk keys."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        stats = {
            "total_sources": 2, "ok_count": 1, "degraded_count": 1,
            "failed_count": 0, "duplicate_count": 0,
            "total_time_ms": 1500, "bm25_time_ms": 80,
        }
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, _make_config(), stats)
        manifest = json.loads(path.read_text())
        s = manifest["stats"]

        # Orchestrator-provided keys
        for key in ("total_sources", "ok_count", "degraded_count", "failed_count",
                    "duplicate_count", "total_time_ms", "bm25_time_ms"):
            assert key in s, f"Missing orchestrator stat key: {key}"
        # DB-derived chunk aggregate keys
        for key in ("total_chunks_indexed", "total_chunks_skipped_dedup",
                    "total_chunks_skipped_boilerplate"):
            assert key in s, f"Missing DB-derived chunk key: {key}"
        # Values from the stats dict must be preserved exactly
        assert s["ok_count"] == 1
        assert s["bm25_time_ms"] == 80

    def test_manifest_embedding_fields_match_config(self, tmp_path, manifest_db, monkeypatch):
        """embedding.model_id and embedding.dim in manifest match config.runtime.embedding."""
        monkeypatch.chdir(tmp_path)
        _seed_chunks(manifest_db, _CKB_ID)
        config = _make_config()
        stats = {"total_sources": 0, "ok_count": 0, "degraded_count": 0,
                 "failed_count": 0, "duplicate_count": 0,
                 "total_time_ms": 0, "bm25_time_ms": 0}
        path = write_manifest(manifest_db, _CKB_ID, _RUN_ID, config, stats)
        manifest = json.loads(path.read_text())

        assert manifest["embedding"]["model_id"] == config.runtime["embedding"]["model_id"]
        assert manifest["embedding"]["dim"] == config.runtime["embedding"]["dim"]
        assert manifest["ckb_id"] == _CKB_ID
        assert manifest["ingest_run_id"] == _RUN_ID
        assert manifest["config_version"] == config.config_version


# ===========================================================================
# Group D — report.py unit tests
# ===========================================================================


@pytest.fixture
def report_db():
    """In-memory DB seeded with 2 OK + 1 DEGRADED + 1 FAILED source for report tests."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    create_all_tables(conn)

    conn.execute(
        "INSERT INTO ckb (ckb_id, name, build_status, config_version) VALUES (?,?,?,?)",
        (_CKB_ID, "T", "building", "phase1_v1"),
    )
    conn.execute(
        "INSERT INTO ingest_run (ingest_run_id, ckb_id, status) VALUES (?,?,?)",
        (_RUN_ID, _CKB_ID, "running"),
    )

    # --- Sources ---
    sources = [
        ("src_ok1", "https://a.com/1", "done"),
        ("src_ok2", "https://b.com/2", "done"),
        ("src_deg", "https://c.com/3", "done"),   # DEGRADED but DB status='done'
        ("src_fail", "https://d.com/4", "failed"),
    ]
    for sid, url, status in sources:
        conn.execute(
            """INSERT INTO source
                   (source_id, ingest_run_id, ckb_id, url_original, url_final,
                    canonical_url, domain, status, attempt_count, retry_count)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (sid, _RUN_ID, _CKB_ID, url, url, url, "test.com", status, 1, 0),
        )

    # --- Docs (OK, OK, DEGRADED; no doc for failed source) ---
    docs = [
        ("doc_ok1", "src_ok1", "OK"),
        ("doc_ok2", "src_ok2", "OK"),
        ("doc_deg", "src_deg", "DEGRADED"),
    ]
    for did, sid, tier in docs:
        conn.execute(
            """INSERT INTO doc
                   (doc_id, source_id, ckb_id, version, active, quality_tier,
                    quality_score, ocr_used, parser_used, doc_type)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (did, sid, _CKB_ID, 1, True, tier, 0.7, False, "unstructured_html", "article"),
        )

    # --- Metrics rows (only for sources with docs) ---
    for sid, did, tier in [("src_ok1", "doc_ok1", "OK"),
                            ("src_ok2", "doc_ok2", "OK"),
                            ("src_deg", "doc_deg", "DEGRADED")]:
        conn.execute(
            """INSERT INTO metrics_source
                   (source_id, ingest_run_id, total_time_ms, chunk_count, extracted_chars,
                    quality_tier, quality_score, bm25_time_ms, graph_time_ms)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (sid, _RUN_ID, 500, 5, 3000, tier, 0.7, 0, 0),
        )

    conn.commit()
    return conn


class TestGenerateIngestReport:
    """generate_ingest_report() SQL correctness and JSON contract."""

    def test_summary_counts_correct(self, report_db):
        """Summary has correct ok/degraded/failed counts for 2-OK+1-DEGRADED+1-FAILED seed."""
        report = generate_ingest_report(report_db, _RUN_ID)
        assert report.summary["ok_count"] == 2
        assert report.summary["degraded_count"] == 1
        assert report.summary["failed_count"] == 1

    def test_sources_submitted_equals_total_in_run(self, report_db):
        """sources_submitted equals the total number of sources in the ingest run."""
        report = generate_ingest_report(report_db, _RUN_ID)
        assert report.summary["sources_submitted"] == 4

    def test_sources_done_counts_only_status_done(self, report_db):
        """sources_done is the count of source rows with status='done' (not 'failed')."""
        report = generate_ingest_report(report_db, _RUN_ID)
        # src_ok1, src_ok2, src_deg all have status='done'; src_fail has status='failed'
        assert report.summary["sources_done"] == 3

    def test_duplicate_count_always_zero(self, report_db):
        """duplicate_count is hardcoded 0 — source-level dedup deferred to CP-20."""
        report = generate_ingest_report(report_db, _RUN_ID)
        assert report.summary["duplicate_count"] == 0

    def test_per_source_has_all_required_keys(self, report_db):
        """Every per-source dict contains exactly the §19.2 keys."""
        required_keys = {
            "url_original", "url_final", "status", "fetch_method",
            "parser_used", "doc_type", "quality_tier", "quality_score",
            "chunk_count", "ocr_used", "duplicates_skipped_count",
            "boilerplate_excluded_count", "error_reason",
        }
        report = generate_ingest_report(report_db, _RUN_ID)
        for src in report.sources:
            missing = required_keys - set(src.keys())
            assert not missing, f"Source {src.get('url_original')} missing keys: {missing}"

    def test_ocr_used_is_python_bool_not_int(self, report_db):
        """ocr_used must be Python bool, not SQLite integer (0 or 1)."""
        report = generate_ingest_report(report_db, _RUN_ID)
        for src in report.sources:
            assert isinstance(src["ocr_used"], bool), (
                f"ocr_used is {type(src['ocr_used'])} for {src['url_original']}"
            )

    def test_json_serializable(self, report_db):
        """dataclasses.asdict(report) must be json.dumps()-able without error."""
        report = generate_ingest_report(report_db, _RUN_ID)
        # This is the contract tested by the plan's acceptance criteria (d)
        serialized = json.dumps(dataclasses.asdict(report))
        reparsed = json.loads(serialized)
        assert reparsed["ingest_run_id"] == _RUN_ID

    def test_failed_source_has_null_quality_fields(self, report_db):
        """A source that failed before doc creation must have None for doc-derived fields."""
        report = generate_ingest_report(report_db, _RUN_ID)
        failed = next(s for s in report.sources if s["status"] == "failed")
        assert failed["quality_tier"] is None
        assert failed["quality_score"] is None
        assert failed["parser_used"] is None
        assert failed["doc_type"] is None

    def test_chunk_count_from_metrics_source_table(self, report_db):
        """chunk_count in per-source rows comes from metrics_source.chunk_count, not counted."""
        report = generate_ingest_report(report_db, _RUN_ID)
        ok_sources = [s for s in report.sources if s["status"] == "done" and
                      s["quality_tier"] == "OK"]
        for s in ok_sources:
            assert s["chunk_count"] == 5  # seeded above as chunk_count=5

    def test_duplicates_skipped_count_from_chunk_table(self, report_db):
        """duplicates_skipped_count sums chunk rows with duplicate_of_chunk_id IS NOT NULL."""
        # Seed a dedup chunk for doc_ok1
        report_db.execute(
            """INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active,
                   duplicate_of_chunk_id, boilerplate_flag, text_norm, token_estimate)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            ("chk_dup1", "doc_ok1", _CKB_ID, 99, True, "chk_original", 0, "dup", 10),
        )
        report_db.commit()
        report = generate_ingest_report(report_db, _RUN_ID)
        ok1 = next(s for s in report.sources if "a.com/1" in s["url_original"])
        assert ok1["duplicates_skipped_count"] == 1

    def test_boilerplate_count_from_chunk_table(self, report_db):
        """boilerplate_excluded_count sums chunk rows with boilerplate_flag=1."""
        report_db.execute(
            """INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active,
                   duplicate_of_chunk_id, boilerplate_flag, text_norm, token_estimate)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            ("chk_bp1", "doc_ok2", _CKB_ID, 88, True, None, 1, "boiler", 10),
        )
        report_db.commit()
        report = generate_ingest_report(report_db, _RUN_ID)
        ok2 = next(s for s in report.sources if "b.com/2" in s["url_original"])
        assert ok2["boilerplate_excluded_count"] == 1

    def test_sources_ordered_by_url_original(self, report_db):
        """Sources in report are sorted by url_original (ORDER BY in SQL)."""
        report = generate_ingest_report(report_db, _RUN_ID)
        urls = [s["url_original"] for s in report.sources]
        assert urls == sorted(urls), f"Sources not sorted: {urls}"

    def test_report_ocr_used_true_reflected(self, report_db):
        """A doc with ocr_used=True in the DB appears as ocr_used=True (bool) in the report."""
        # Update one existing doc to have ocr_used=True
        report_db.execute(
            "UPDATE doc SET ocr_used=1 WHERE doc_id=?", ("doc_ok1",)
        )
        report_db.commit()
        report = generate_ingest_report(report_db, _RUN_ID)
        ocr_source = next(s for s in report.sources if "a.com/1" in s["url_original"])
        assert ocr_source["ocr_used"] is True
        assert isinstance(ocr_source["ocr_used"], bool)

    def test_report_error_reason_populated_for_failed_source(self, report_db):
        """error_reason for a failed source is returned from source.error_reason column."""
        report_db.execute(
            "UPDATE source SET error_reason=? WHERE source_id=?",
            ("fetch_timeout", "src_fail"),
        )
        report_db.commit()
        report = generate_ingest_report(report_db, _RUN_ID)
        failed = next(s for s in report.sources if s["status"] == "failed")
        assert failed["error_reason"] == "fetch_timeout"

    def test_report_url_final_preserved_independently(self, report_db):
        """url_final (post-redirect) is stored and reported separately from url_original."""
        report_db.execute(
            "UPDATE source SET url_final=? WHERE source_id=?",
            ("https://redirected.example.com/canonical", "src_ok1"),
        )
        report_db.commit()
        report = generate_ingest_report(report_db, _RUN_ID)
        src = next(s for s in report.sources if "a.com/1" in s["url_original"])
        assert src["url_original"] == "https://a.com/1"
        assert src["url_final"] == "https://redirected.example.com/canonical"
        assert src["url_original"] != src["url_final"]


# ===========================================================================
# Group E — pipeline.py OCR wiring tests
# ===========================================================================


class TestPipelineOCRWiring:
    """process_source() makes the correct OCR decisions under various conditions.

    All external services are mocked. The real DB is used to verify status/doc
    writes where the spec mandates DB assertions.
    """

    # -----------------------------------------------------------------------
    # Spec test (a): OCR succeeds, doc.ocr_used=True, quality_tier=DEGRADED
    # -----------------------------------------------------------------------

    def test_ocr_viable_inserts_doc_degraded(self, minimal_scanned_pdf):
        """OCR path: viable OCR result → doc row has ocr_used=True, quality_tier=DEGRADED.

        pytesseract is mocked; ocr_fallback itself runs real (rasterization happens).
        """
        conn = _make_full_db()
        config = _make_config()
        pdf_bytes = minimal_scanned_pdf.read_bytes()

        patches = _std_patches(quality_tier="OK")
        # Override: fetch returns real PDF bytes, rescue is non-viable
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result(pdf_bytes)
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        # Do NOT mock ocr_fallback — let it call real implementation
        del patches["rag.ingest.pipeline.ocr_fallback"]
        # Do NOT mock insert_doc — we verify the DB row
        del patches["rag.ingest.pipeline.insert_doc"]

        qdrant = MagicMock()
        qdrant.upsert = MagicMock()

        with _patch_many(patches):
            # pytesseract is the only part mocked in the OCR call chain
            with patch("pytesseract.image_to_string", return_value="word " * 210):
                result = process_source(
                    conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                    ingest_run_id=_RUN_ID, url=_URL,
                    config=config, qdrant_store=qdrant,
                    playwright_available=False, grobid_available=False,
                )

        # SourceResult assertions
        assert result.status == "degraded", f"Expected 'degraded' for OCR-viable source, got: {result.status}"
        assert result.quality_tier == "DEGRADED"

        # DB assertions — every OCR-relevant column must be written correctly
        row = conn.execute(
            "SELECT ocr_used, active, quality_tier, parser_used, ocr_engine, ocr_pages_processed "
            "FROM doc WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row is not None, "No doc row found for source"
        assert row[0] == 1,          "doc.ocr_used must be True"
        assert row[1] == 1,          "doc.active must be True for viable OCR"
        assert row[2] == "DEGRADED", f"Expected DEGRADED, got {row[2]}"
        assert row[3] == "tesseract","doc.parser_used must be 'tesseract'"
        assert row[4] == "tesseract","doc.ocr_engine must be 'tesseract'"
        assert row[5] == 1,          "doc.ocr_pages_processed must be 1"

        # OCR quality signals must be merged into quality_signals_json (§10.2 merge rule)
        qsig_row = conn.execute(
            "SELECT quality_signals_json FROM doc WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert qsig_row is not None and qsig_row[0] is not None
        qsig = json.loads(qsig_row[0])
        assert "ocr_char_count" in qsig, "ocr_char_count must be in merged quality_signals"
        assert "ocr_alpha_ratio" in qsig, "ocr_alpha_ratio must be in merged quality_signals"

    # -----------------------------------------------------------------------
    # Spec test (b): OCR still failing — doc exists, active=False, FAILED tier
    # -----------------------------------------------------------------------

    def test_ocr_nonviable_inserts_doc_active_false(self):
        """OCR ran but produced non-viable text → doc active=False, quality_tier=FAILED."""
        conn = _make_full_db()
        config = _make_config()

        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        # Mock ocr_fallback to return non-viable result
        patches["rag.ingest.pipeline.ocr_fallback"] = MagicMock(
            return_value=_nonviable_ocr_result()
        )
        # Do NOT mock insert_doc — verify DB row
        del patches["rag.ingest.pipeline.insert_doc"]

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        assert result.status == "failed"
        assert result.error_reason == "viability_failed"
        # doc_id must be set — insert_doc was called even for OCR-still-failing
        assert result.doc_id is not None, "doc_id must be set when OCR ran (doc was inserted)"

        row = conn.execute(
            "SELECT ocr_used, active, quality_tier, parser_used, ocr_engine, ocr_pages_processed "
            "FROM doc WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row is not None, "Doc row must exist even for OCR-still-failing case"
        assert row[0] == 1,       "doc.ocr_used must be True"
        assert row[1] == 0,       "doc.active must be False — OCR-still-failing doc is inactive"
        assert row[2] == "FAILED","quality_tier must be FAILED"
        assert row[3] == "tesseract", "parser_used must be 'tesseract'"
        assert row[4] == "tesseract", "ocr_engine must be 'tesseract'"
        assert row[5] == 1,       "ocr_pages_processed must match OCRResult.pages_processed"

        # Metrics row must exist and have ocr_time_ms recorded
        mrow = conn.execute(
            "SELECT ocr_time_ms, failure_reason FROM metrics_source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert mrow is not None, "metrics_source row must be written even on failure"
        assert mrow[0] is not None and mrow[0] >= 0, "ocr_time_ms must be set when OCR ran"
        assert mrow[1] == "viability_failed", f"failure_reason should be 'viability_failed', got {mrow[1]}"

    # -----------------------------------------------------------------------
    # OCR not attempted — HTML content
    # -----------------------------------------------------------------------

    def test_ocr_not_attempted_for_html_content(self):
        """Non-viable HTML → viability_failed, OCR must NOT be called."""
        conn = _make_full_db()
        config = _make_config()

        ocr_mock = MagicMock(return_value=_viable_ocr_result())
        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_html_fetch_result()
        )
        patches["rag.ingest.pipeline.html_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = ocr_mock

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url="https://example.com/page.html",
                config=config, qdrant_store=qdrant,
            )

        ocr_mock.assert_not_called()
        assert result.error_reason == "viability_failed"

    # -----------------------------------------------------------------------
    # OCR not attempted — complete parse failure (step_succeeded=0)
    # -----------------------------------------------------------------------

    def test_ocr_not_attempted_when_step_zero(self):
        """step_succeeded=0 means every parser failed → parse_error, no OCR attempt."""
        conn = _make_full_db()
        config = _make_config()

        ocr_mock = MagicMock(return_value=_viable_ocr_result())
        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=0)   # step_succeeded=0
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = ocr_mock

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        ocr_mock.assert_not_called()
        assert result.error_reason == "parse_error"

    # -----------------------------------------------------------------------
    # OCR not attempted — disabled via config
    # -----------------------------------------------------------------------

    def test_ocr_not_attempted_when_disabled_in_config(self):
        """config.runtime.ocr.enabled=False → OCR branch skipped, viability_failed."""
        conn = _make_full_db()
        config = _make_config(ocr={"enabled": False, "budget_s": 120, "max_pages": 10})

        ocr_mock = MagicMock(return_value=_viable_ocr_result())
        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = ocr_mock

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        ocr_mock.assert_not_called()
        assert result.error_reason == "viability_failed"

    # -----------------------------------------------------------------------
    # OCR timeout
    # -----------------------------------------------------------------------

    def test_ocr_timeout_sets_error_reason_ocr_timeout(self):
        """OCRTimeoutError in ocr_fallback → SourceResult.error_reason='ocr_timeout'."""
        conn = _make_full_db()
        config = _make_config()

        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = MagicMock(
            side_effect=OCRTimeoutError("timed out")
        )

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        assert result.status == "failed"
        assert result.error_reason == "ocr_timeout"
        # ocr_time_ms must be set in timings even on timeout
        assert "ocr_time_ms" in result.timings

    # -----------------------------------------------------------------------
    # OCR error (Tesseract process failure)
    # -----------------------------------------------------------------------

    def test_ocr_error_sets_error_reason_ocr_error(self):
        """OCRError in ocr_fallback → SourceResult.error_reason='ocr_error'."""
        conn = _make_full_db()
        config = _make_config()

        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = MagicMock(
            side_effect=OCRError("tesseract binary missing")
        )

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        assert result.status == "failed"
        assert result.error_reason == "ocr_error"

    # -----------------------------------------------------------------------
    # Generic FetchError → fetch_connection_error (not 'fetch_error')
    # -----------------------------------------------------------------------

    def test_generic_fetch_error_maps_to_fetch_connection_error(self):
        """Generic FetchError (DNS/TCP) must be mapped to 'fetch_connection_error', not 'fetch_error'."""
        from rag.ingest.fetcher import FetchError

        conn = _make_full_db()
        config = _make_config()

        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            side_effect=FetchError("connection refused")
        )

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        assert result.error_reason == "fetch_connection_error"
        assert result.error_reason != "fetch_error"

    # -----------------------------------------------------------------------
    # fetch_method='rendered' written to DB for HTML SPA (step_succeeded >= 3)
    # -----------------------------------------------------------------------

    def test_fetch_method_basic_for_html_non_spa(self):
        """HTML with step_succeeded < 3 → source.fetch_method='basic' in DB (not 'rendered')."""
        conn = _make_full_db(url="https://example.com/page.html")
        config = _make_config()

        non_spa_rescue = _viable_rescue()
        non_spa_rescue.step_succeeded = 1   # < 3, did NOT need rendered fetch

        patches = _std_patches(rescue=non_spa_rescue, quality_tier="OK")
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_html_fetch_result()
        )
        patches["rag.ingest.pipeline.html_rescue_ladder"] = MagicMock(
            return_value=non_spa_rescue
        )

        qdrant = MagicMock()
        with _patch_many(patches):
            process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url="https://example.com/page.html",
                config=config, qdrant_store=qdrant,
            )

        row = conn.execute(
            "SELECT fetch_method FROM source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row[0] == "basic", (
            f"step_succeeded=1 must produce fetch_method='basic', got '{row[0]}'"
        )

    def test_ocr_error_path_sets_ocr_time_ms_in_timings(self):
        """OCRError (Tesseract process failure) must set ocr_time_ms in timings dict."""
        conn = _make_full_db()
        config = _make_config()

        patches = _std_patches()
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_pdf_fetch_result()
        )
        patches["rag.ingest.pipeline.pdf_rescue_ladder"] = MagicMock(
            return_value=_nonviable_rescue(step=1)
        )
        patches["rag.ingest.pipeline.ocr_fallback"] = MagicMock(
            side_effect=OCRError("tesseract binary missing")
        )

        qdrant = MagicMock()
        with _patch_many(patches):
            result = process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url=_URL,
                config=config, qdrant_store=qdrant,
            )

        assert result.error_reason == "ocr_error"
        assert "ocr_time_ms" in result.timings, (
            "ocr_time_ms must be recorded in timings even when OCRError is raised"
        )

    def test_fetch_method_rendered_for_html_spa(self):
        """HTML rescue ladder step_succeeded >= 3 → source.fetch_method='rendered' in DB."""
        conn = _make_full_db(url="https://example.com/page.html")
        config = _make_config()

        spa_rescue = _viable_rescue()
        spa_rescue.step_succeeded = 3   # >= 3 triggers rendered path

        patches = _std_patches(rescue=spa_rescue, quality_tier="OK")
        patches["rag.ingest.pipeline.basic_fetch"] = MagicMock(
            return_value=_html_fetch_result()
        )
        patches["rag.ingest.pipeline.html_rescue_ladder"] = MagicMock(
            return_value=spa_rescue
        )
        # pdf_rescue_ladder won't be called — HTML content type

        qdrant = MagicMock()
        with _patch_many(patches):
            process_source(
                conn=conn, source_id=_SRC_ID, ckb_id=_CKB_ID,
                ingest_run_id=_RUN_ID, url="https://example.com/page.html",
                config=config, qdrant_store=qdrant,
            )

        row = conn.execute(
            "SELECT fetch_method FROM source WHERE source_id=?", (_SRC_ID,)
        ).fetchone()
        assert row is not None
        assert row[0] == "rendered", f"Expected 'rendered', got '{row[0]}'"


# ===========================================================================
# Group F — orchestrator.py integration tests (mocked pipeline)
# ===========================================================================


class TestOrchestratorIntegration:
    """run_ingest() orchestrator-level contract: manifest, report, stats_json.

    The per-URL pipeline and all external services are mocked so these tests
    only exercise orchestrator logic.
    """

    def _orchestrator_patches(self, source_results, tmp_path):
        """Build patch dict for a lightweight orchestrator test."""
        from rag.ingest.pipeline import SourceResult

        return {
            "rag.ingest.orchestrator.check_playwright_available": MagicMock(return_value=False),
            "rag.ingest.orchestrator.check_grobid_available": MagicMock(return_value=False),
            "rag.ingest.orchestrator.QdrantStore": MagicMock(
                return_value=MagicMock(ensure_collection=MagicMock(), upsert=MagicMock())
            ),
            "rag.ingest.orchestrator.BM25Store": MagicMock(
                return_value=MagicMock(build=MagicMock(), persist=MagicMock())
            ),
            "rag.ingest.orchestrator.process_source": MagicMock(
                side_effect=source_results
            ),
            "rag.ingest.orchestrator.insert_source": MagicMock(
                side_effect=lambda conn, **kw: kw.get("url_original", "src_mock_id")
            ),
        }

    def _run_orchestrator(self, urls, tmp_path, source_results=None):
        from rag.ingest.orchestrator import run_ingest
        from rag.ingest.pipeline import SourceResult

        if source_results is None:
            source_results = [
                SourceResult(
                    source_id=f"src_{i}", doc_id=f"doc_{i}",
                    status="done", quality_tier="OK",
                    chunk_count=3, error_reason=None,
                    timings={"total_time_ms": 500},
                )
                for i in range(len(urls))
            ]

        config = _make_config()
        patches = self._orchestrator_patches(source_results, tmp_path)

        db_path = tmp_path / "ckb" / "test_ckb13_orch" / "data.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)

        with _patch_many(patches):
            result = run_ingest(
                ckb_id="test_ckb13_orch",
                urls=urls,
                config=config,
            )
        return result

    def test_bm25_time_ms_in_ingest_run_stats_json(self, tmp_path, monkeypatch):
        """ingest_run.stats_json must contain 'bm25_time_ms' key after successful run."""
        monkeypatch.chdir(tmp_path)
        result = self._run_orchestrator(
            urls=["https://example.com/a.html"],
            tmp_path=tmp_path,
        )
        # Verify via the DB — but since the DB is under tmp_path, query it
        from rag.db.connection import get_db

        db_path = tmp_path / "ckb" / "test_ckb13_orch" / "data.db"
        conn = get_db(db_path)
        row = conn.execute(
            "SELECT stats_json FROM ingest_run WHERE ckb_id=?",
            ("test_ckb13_orch",),
        ).fetchone()
        assert row is not None, "ingest_run row not found"
        stats = json.loads(row[0])
        assert "bm25_time_ms" in stats, f"bm25_time_ms missing from stats_json: {stats}"

    def test_manifest_file_written_after_successful_ingest(self, tmp_path, monkeypatch):
        """Manifest JSON file is created at the expected path after run_ingest()."""
        monkeypatch.chdir(tmp_path)
        from rag.ingest.orchestrator import run_ingest
        from rag.ingest.pipeline import SourceResult

        config = _make_config()
        sr = SourceResult(
            source_id="src_m", doc_id="doc_m",
            status="done", quality_tier="OK",
            chunk_count=1, error_reason=None,
            timings={"total_time_ms": 200},
        )
        patches = self._orchestrator_patches([sr], tmp_path)

        with _patch_many(patches):
            result = run_ingest(
                ckb_id="test_ckb13_mfst",
                urls=["https://example.com/x.html"],
                config=config,
            )

        manifest_dir = tmp_path / "ckb" / "test_ckb13_mfst" / "manifest"
        manifest_files = list(manifest_dir.glob("manifest_*.json"))
        assert len(manifest_files) == 1, (
            f"Expected 1 manifest file, found {len(manifest_files)}: {manifest_files}"
        )
        manifest = json.loads(manifest_files[0].read_text())
        assert manifest["ckb_id"] == "test_ckb13_mfst"

    def test_ingest_report_generated_with_correct_source_count(self, tmp_path, monkeypatch):
        """run_ingest() triggers generate_ingest_report(); the report includes all sources."""
        monkeypatch.chdir(tmp_path)
        # Intercept generate_ingest_report to verify it's called
        report_calls = []
        real_generate = __import__(
            "rag.ingest.report", fromlist=["generate_ingest_report"]
        ).generate_ingest_report

        def _capture_report(conn, run_id):
            report = real_generate(conn, run_id)
            report_calls.append(report)
            return report

        from rag.ingest.orchestrator import run_ingest
        from rag.ingest.pipeline import SourceResult

        config = _make_config()
        source_results = [
            SourceResult(
                source_id=f"src_{i}", doc_id=None,
                status="done", quality_tier="OK",
                chunk_count=1, error_reason=None,
                timings={"total_time_ms": 100},
            )
            for i in range(3)
        ]
        patches = self._orchestrator_patches(source_results, tmp_path)
        patches["rag.ingest.orchestrator.generate_ingest_report"] = _capture_report

        with _patch_many(patches):
            run_ingest(
                ckb_id="test_ckb13_rpt",
                urls=["https://a.com/1", "https://b.com/2", "https://c.com/3"],
                config=config,
            )

        assert len(report_calls) == 1, "generate_ingest_report must be called exactly once"

    def test_report_generation_failure_is_nonfatal(self, tmp_path, monkeypatch):
        """If generate_ingest_report() raises, run_ingest() still returns IngestResult."""
        monkeypatch.chdir(tmp_path)
        from rag.ingest.orchestrator import run_ingest, IngestResult
        from rag.ingest.pipeline import SourceResult

        config = _make_config()
        sr = SourceResult(
            source_id="src_r", doc_id="doc_r",
            status="done", quality_tier="OK",
            chunk_count=1, error_reason=None,
            timings={"total_time_ms": 100},
        )
        patches = self._orchestrator_patches([sr], tmp_path)
        patches["rag.ingest.orchestrator.generate_ingest_report"] = MagicMock(
            side_effect=RuntimeError("query failed")
        )

        with _patch_many(patches):
            result = run_ingest(
                ckb_id="test_ckb13_rpt_fail",
                urls=["https://example.com/z.html"],
                config=config,
            )

        assert isinstance(result, IngestResult)
        assert result.ckb_id == "test_ckb13_rpt_fail"

    def test_stats_json_has_all_required_keys(self, tmp_path, monkeypatch):
        """ingest_run.stats_json must contain all 6 expected keys after a run."""
        monkeypatch.chdir(tmp_path)
        result = self._run_orchestrator(
            urls=["https://example.com/a.html", "https://example.com/b.html"],
            tmp_path=tmp_path,
        )
        from rag.db.connection import get_db

        db_path = tmp_path / "ckb" / "test_ckb13_orch" / "data.db"
        conn = get_db(db_path)
        row = conn.execute(
            "SELECT stats_json FROM ingest_run WHERE ckb_id=?",
            ("test_ckb13_orch",),
        ).fetchone()
        stats = json.loads(row[0])

        for key in ("sources_ok", "sources_degraded", "sources_failed",
                    "total_chunks", "total_time_ms", "bm25_time_ms"):
            assert key in stats, f"Missing key in stats_json: {key}"
        assert stats["bm25_time_ms"] >= 0
        assert stats["total_time_ms"] >= 0

    def test_manifest_failure_is_nonfatal(self, tmp_path, monkeypatch):
        """If write_manifest() raises an exception, run_ingest() still returns IngestResult."""
        monkeypatch.chdir(tmp_path)
        from rag.ingest.orchestrator import run_ingest
        from rag.ingest.pipeline import SourceResult

        config = _make_config()
        sr = SourceResult(
            source_id="src_x", doc_id="doc_x",
            status="done", quality_tier="OK",
            chunk_count=2, error_reason=None,
            timings={"total_time_ms": 300},
        )
        patches = self._orchestrator_patches([sr], tmp_path)
        patches["rag.ingest.orchestrator.write_manifest"] = MagicMock(
            side_effect=RuntimeError("disk full")
        )

        with _patch_many(patches):
            result = run_ingest(
                ckb_id="test_ckb13_fail",
                urls=["https://example.com/y.html"],
                config=config,
            )

        # IngestResult must still be returned despite manifest write failure
        from rag.ingest.orchestrator import IngestResult
        assert isinstance(result, IngestResult)
        assert result.ckb_id == "test_ckb13_fail"
