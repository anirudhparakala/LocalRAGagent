"""CP-06 integration test: Single-URL ingest end-to-end.

Tests the complete Phase 1 minimal viable CKB pipeline per plan.md CP-06:
- Orchestrator wiring (run_ingest)
- Pipeline execution (process_source)
- All stages: fetch → parse → normalize → quality → chunk → validate →
  denormalize → embed → Qdrant upsert → BM25 build
- Final assertions: CKB ready, indexes queryable, metrics persisted

This is the Phase 1 minimal viable checkpoint.
"""

import sqlite3
import json
import tempfile
import shutil
from pathlib import Path

import pytest
import httpx

from rag.config import load_ckb_config
from rag.db.connection import get_db
from rag.db.schema import create_all_tables
from rag.ingest.orchestrator import run_ingest
from rag.models.ids import generate_ckb_id
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore


# Helper to check if Ollama is running and has the required model
def is_ollama_ready() -> bool:
    """Check if Ollama is running with snowflake-arctic-embed:l."""
    try:
        response = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        if response.status_code != 200:
            return False
        data = response.json()
        models = [m.get("name", "") for m in data.get("models", [])]
        return any("snowflake-arctic-embed" in m for m in models)
    except Exception:
        return False


@pytest.mark.skipif(not is_ollama_ready(), reason="Ollama not running or model not pulled")
def test_cp06_single_url_ingest_end_to_end():
    """Integration test: Ingest single URL through complete pipeline.

    Acceptance criteria from plan.md CP-06:
    1. CKB build_status = "ready"
    2. ingest_run status = "completed"
    3. source status = "done" (or "degraded" if quality tier is DEGRADED)
    4. ≥1 doc with quality_tier in ("OK", "DEGRADED")
    5. ≥1 chunk in SQLite
    6. Qdrant point count > 0
    7. BM25 index loadable and queryable
    8. metrics_source row has non-zero fetch_time_ms and chunk_count
    """
    # Setup: Create temp directory for CKB storage
    temp_dir = tempfile.mkdtemp(prefix="cp06_test_")
    original_cwd = Path.cwd()

    try:
        # Change to temp directory so CKB artifacts are created there
        import os
        os.chdir(temp_dir)

        # Load config
        config = load_ckb_config()

        # Generate CKB ID
        ckb_id = generate_ckb_id("CP06_Integration_Test")

        # Use a stable, simple URL for testing
        # httpbin.org/html returns a simple HTML page with consistent content
        test_url = "https://httpbin.org/html"

        # Run the full ingest pipeline
        result = run_ingest(
            ckb_id=ckb_id,
            urls=[test_url],
            config=config,
            ckb_name="CP-06 Integration Test CKB"
        )

        # --- Acceptance Criterion 1: CKB build_status = "ready" ---
        db_path = Path("ckb") / ckb_id / "data.db"
        conn = get_db(db_path)
        cursor = conn.execute(
            "SELECT build_status FROM ckb WHERE ckb_id = ?",
            (ckb_id,)
        )
        row = cursor.fetchone()
        assert row is not None, "CKB row not found"
        assert row[0] == "ready", f"Expected build_status='ready', got '{row[0]}'"

        # --- Acceptance Criterion 2: ingest_run status = "completed" ---
        cursor = conn.execute(
            "SELECT status FROM ingest_run WHERE ingest_run_id = ?",
            (result.ingest_run_id,)
        )
        row = cursor.fetchone()
        assert row is not None, "ingest_run row not found"
        assert row[0] == "completed", f"Expected status='completed', got '{row[0]}'"

        # Verify IngestResult
        assert result.status in ("completed", "failed")
        # If failed, we should have meaningful error info
        if result.status == "failed":
            pytest.fail(f"Ingest failed: {result.sources_failed} sources failed")

        assert result.total_chunks > 0, "No chunks produced"

        # --- Acceptance Criterion 3: source status = "done" or "degraded" ---
        cursor = conn.execute(
            "SELECT source_id, status, error_reason FROM source WHERE ckb_id = ?",
            (ckb_id,)
        )
        source_row = cursor.fetchone()
        assert source_row is not None, "source row not found"
        source_id, status, error_reason = source_row

        # Status should be "done" for OK quality or terminal status
        assert status in ("done", "degraded", "failed"), f"Unexpected status: {status}"

        # If failed, fail the test with the error reason
        if status == "failed":
            pytest.fail(f"Source failed with reason: {error_reason}")

        # --- Acceptance Criterion 4: ≥1 doc with quality_tier in ("OK", "DEGRADED") ---
        cursor = conn.execute(
            "SELECT doc_id, quality_tier, quality_score FROM doc WHERE ckb_id = ?",
            (ckb_id,)
        )
        doc_row = cursor.fetchone()
        assert doc_row is not None, "No doc found"
        doc_id, quality_tier, quality_score = doc_row

        assert quality_tier in ("OK", "DEGRADED"), \
            f"Expected quality_tier in ('OK', 'DEGRADED'), got '{quality_tier}'"
        assert 0.0 <= quality_score <= 1.0, \
            f"Quality score out of range: {quality_score}"

        # --- Acceptance Criterion 5: ≥1 chunk in SQLite ---
        cursor = conn.execute(
            "SELECT COUNT(*) FROM chunk WHERE ckb_id = ?",
            (ckb_id,)
        )
        chunk_count = cursor.fetchone()[0]
        assert chunk_count > 0, "No chunks in database"

        # Verify chunk fields are populated
        cursor = conn.execute(
            """SELECT chunk_id, doc_id, chunk_type, text_norm, metadata_json
               FROM chunk WHERE ckb_id = ? LIMIT 1""",
            (ckb_id,)
        )
        chunk_row = cursor.fetchone()
        assert chunk_row is not None
        chunk_id, chunk_doc_id, chunk_type, text_norm, metadata_json = chunk_row

        assert chunk_id.startswith("chk_"), f"Invalid chunk_id format: {chunk_id}"
        assert chunk_doc_id == doc_id, "Chunk doc_id mismatch"
        assert chunk_type in [
            "paragraph", "list_item", "table", "table_header", "table_row", "table_caption", "code",
            "definition", "clause", "figure_caption", "image_caption",
            "blockquote", "footnote", "equation"
        ], f"Invalid chunk_type: {chunk_type}"
        assert text_norm and len(text_norm) > 0, "text_norm is empty"

        # Verify metadata_json has denormalized fields
        metadata = json.loads(metadata_json)
        assert "doc_quality_score" in metadata, "Missing doc_quality_score in metadata"
        assert "doc_quality_tier" in metadata, "Missing doc_quality_tier in metadata"
        assert "url_final" in metadata, "Missing url_final in metadata"

        # --- Acceptance Criterion 6: Qdrant point count > 0 ---
        qdrant_store = QdrantStore(ckb_id, config.runtime, base_dir=config.ckb_base_dir)
        qdrant_store.ensure_collection()

        # Get collection info to verify points exist
        collection_info = qdrant_store.client.get_collection(qdrant_store.collection_name)
        points_count = collection_info.points_count
        assert points_count > 0, f"Expected points_count > 0, got {points_count}"

        # Verify that points have correct payload structure
        # Get a sample point
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        search_result = qdrant_store.client.scroll(
            collection_name=qdrant_store.collection_name,
            limit=1,
            with_payload=True,
            with_vectors=False
        )

        if search_result[0]:  # If we have at least one point
            sample_point = search_result[0][0]
            payload = sample_point.payload

            # Verify 17 required payload fields
            required_fields = [
                "chunk_id", "ckb_id", "doc_id", "source_id", "doc_version",
                "chunk_index", "active", "url_final", "title", "doc_type",
                "language", "published_at", "heading_path", "chunk_type",
                "page", "quality_tier", "quality_score"
            ]
            for field in required_fields:
                assert field in payload, f"Missing payload field: {field}"

        # --- Acceptance Criterion 7: BM25 index loadable and queryable ---
        bm25_store = BM25Store(ckb_id, config.runtime, base_dir=config.ckb_base_dir)

        # Verify index files exist
        assert bm25_store.index_path.exists(), "BM25 index file not found"
        assert bm25_store.docmap_path.exists(), "BM25 docmap file not found"

        # Load the index
        bm25_store.load()
        assert bm25_store.bm25 is not None, "BM25 index failed to load"
        assert bm25_store.docmap is not None, "BM25 docmap failed to load"
        assert len(bm25_store.docmap) > 0, "BM25 docmap is empty"

        # Verify docmap is valid JSON list
        with open(bm25_store.docmap_path) as f:
            docmap_data = json.load(f)
        assert isinstance(docmap_data, list), "Docmap should be a list"
        assert len(docmap_data) > 0, "Docmap list is empty"
        assert all(isinstance(cid, str) and cid.startswith("chk_") for cid in docmap_data), \
            "Invalid chunk_id in docmap"

        # Test BM25 query
        query_results = bm25_store.query("test")
        assert isinstance(query_results, list), "BM25 query should return a list"
        # Results might be empty if "test" doesn't match, but format should be correct
        if query_results:
            chunk_id_result, score = query_results[0]
            assert isinstance(chunk_id_result, str), "BM25 result chunk_id should be string"
            assert isinstance(score, (int, float)), "BM25 score should be numeric"

        # --- Acceptance Criterion 8: metrics_source row with non-zero timings ---
        cursor = conn.execute(
            """SELECT fetch_time_ms, chunk_count, total_time_ms, quality_tier, quality_score
               FROM metrics_source WHERE source_id = ?""",
            (source_id,)
        )
        metrics_row = cursor.fetchone()
        assert metrics_row is not None, "metrics_source row not found"

        fetch_time_ms, metrics_chunk_count, total_time_ms, metrics_tier, metrics_score = metrics_row

        assert fetch_time_ms > 0, f"Expected fetch_time_ms > 0, got {fetch_time_ms}"
        assert metrics_chunk_count > 0, f"Expected chunk_count > 0, got {metrics_chunk_count}"
        assert total_time_ms > 0, f"Expected total_time_ms > 0, got {total_time_ms}"
        assert metrics_tier in ("OK", "DEGRADED"), f"Unexpected metrics quality_tier: {metrics_tier}"

        # Verify consistency between metrics and actual data
        assert metrics_chunk_count == chunk_count, \
            f"Metrics chunk_count ({metrics_chunk_count}) != actual chunk count ({chunk_count})"

        # --- Additional sanity checks ---

        # Verify IngestResult matches database state
        if quality_tier == "OK":
            assert result.sources_ok == 1, "IngestResult sources_ok mismatch"
            assert result.sources_degraded == 0, "IngestResult sources_degraded should be 0"
        else:
            assert result.sources_degraded == 1, "IngestResult sources_degraded mismatch"
            assert result.sources_ok == 0, "IngestResult sources_ok should be 0"

        assert result.sources_failed == 0, "IngestResult should have 0 failed sources"
        assert result.total_chunks == chunk_count, \
            f"IngestResult total_chunks ({result.total_chunks}) != DB chunk_count ({chunk_count})"

        print(f"\n✓ CP-06 Integration Test Passed!")
        print(f"  CKB: {ckb_id}")
        print(f"  Status: {result.status}")
        print(f"  Quality: {quality_tier} (score: {quality_score:.2f})")
        print(f"  Chunks: {chunk_count}")
        print(f"  Qdrant points: {points_count}")
        print(f"  BM25 docmap size: {len(docmap_data)}")
        print(f"  Total time: {result.total_time_ms}ms")

        conn.close()

    finally:
        # Cleanup: change back to original directory and remove temp dir
        os.chdir(original_cwd)
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_cp06_ingest_result_dataclass():
    """Test IngestResult dataclass structure."""
    from rag.ingest.orchestrator import IngestResult

    result = IngestResult(
        ckb_id="ckb_test",
        ingest_run_id="run_test",
        status="completed",
        sources_ok=5,
        sources_degraded=2,
        sources_failed=1,
        total_chunks=150,
        total_time_ms=45000
    )

    assert result.ckb_id == "ckb_test"
    assert result.ingest_run_id == "run_test"
    assert result.status == "completed"
    assert result.sources_ok == 5
    assert result.sources_degraded == 2
    assert result.sources_failed == 1
    assert result.total_chunks == 150
    assert result.total_time_ms == 45000


def test_cp06_source_result_dataclass():
    """Test SourceResult dataclass structure."""
    from rag.ingest.pipeline import SourceResult

    result = SourceResult(
        source_id="src_abc",
        doc_id="doc_abc_001",
        status="done",
        quality_tier="OK",
        chunk_count=25,
        error_reason=None,
        timings={
            "fetch_time_ms": 500,
            "parse_time_ms": 200,
            "chunk_time_ms": 150,
            "total_time_ms": 1200
        }
    )

    assert result.source_id == "src_abc"
    assert result.doc_id == "doc_abc_001"
    assert result.status == "done"
    assert result.quality_tier == "OK"
    assert result.chunk_count == 25
    assert result.error_reason is None
    assert result.timings["fetch_time_ms"] == 500


def test_cp06_generate_ingest_run_id():
    """Test ingest_run_id generation."""
    from rag.models.ids import generate_ingest_run_id

    run_id_1 = generate_ingest_run_id()
    run_id_2 = generate_ingest_run_id()

    # Should start with "run_"
    assert run_id_1.startswith("run_")
    assert run_id_2.startswith("run_")

    # Should be 16 chars total (run_ + 12 hex chars)
    assert len(run_id_1) == 16
    assert len(run_id_2) == 16

    # Should be non-deterministic (different each time)
    assert run_id_1 != run_id_2

    # Suffix should be hex
    suffix_1 = run_id_1[4:]
    suffix_2 = run_id_2[4:]
    assert all(c in "0123456789abcdef" for c in suffix_1)
    assert all(c in "0123456789abcdef" for c in suffix_2)
