"""Integration smoke test: CP-01 + CP-02 working together.

Proves that config loading, schema creation, ID generation, fetching,
canonicalization, caching, and database persistence all work end-to-end.
"""

import hashlib
import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

import pytest

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.db.connection import get_db
from rag.models.ids import (
    generate_ckb_id,
    generate_source_id,
    generate_doc_id,
    generate_chunk_id,
    generate_edge_id,
    generate_qdrant_point_id,
)
from rag.ingest.canonicalize import canonicalize_url, extract_domain
from rag.ingest.fetcher import basic_fetch
from rag.ingest.cache import cache_fetch_result
from rag.db.ops_source import (
    insert_source,
    update_source_status,
    update_source_fetch_result,
    get_source,
)


def test_cp01_cp02_integration_smoke():
    """Smoke test: Full pipeline from config to persisted fetch result.

    Flow:
    1. Load config (CP-01)
    2. Create database with schema (CP-01)
    3. Generate all ID types (CP-01)
    4. Create CKB and ingest_run rows
    5. Canonicalize URL (CP-02)
    6. Mock fetch URL (CP-02)
    7. Cache to filesystem (CP-02)
    8. Persist source row with status transitions (CP-02)
    9. Verify end state
    """
    # Step 1: Load config
    config = load_ckb_config()
    assert config.config_version == "phase1_v1"
    assert config.runtime is not None

    # Step 2: Create in-memory database with full schema
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)

    # Verify all 9 tables exist
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = [row[0] for row in cursor.fetchall()]
    expected_tables = [
        "chunk",
        "ckb",
        "doc",
        "edge",
        "ingest_run",
        "metrics_source",
        "session",
        "source",
        "turn_trace",
    ]
    assert tables == expected_tables

    # Step 3: Generate all ID types and verify formats
    ckb_id = generate_ckb_id("Integration Test CKB")
    assert ckb_id.startswith("ckb_")
    assert len(ckb_id) == 16  # ckb_ + 12 hex chars

    canonical_url = "https://example.com/integration-test"
    source_id = generate_source_id(canonical_url)
    assert source_id.startswith("src_")
    assert len(source_id) == 16

    doc_id = generate_doc_id(source_id, version=1)
    assert doc_id.startswith("doc_")

    chunk_id = generate_chunk_id(doc_id, chunk_index=0)
    assert chunk_id.startswith("chk_")

    edge_id = generate_edge_id(chunk_id, chunk_id, "adjacent", "structure")
    assert edge_id.startswith("edge_")

    qdrant_point_id = generate_qdrant_point_id(chunk_id)
    assert str(qdrant_point_id)  # UUID object

    # Step 4: Create parent CKB and ingest_run rows
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES (?, 'Integration Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """, (ckb_id,))

    ingest_run_id = "run_integration_001"
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, created_at, status)
        VALUES (?, ?, '2024-01-01T00:00:00', 'running')
    """, (ingest_run_id, ckb_id))
    conn.commit()

    # Step 5: Canonicalize URL
    original_url = "https://example.com/page?utm_source=test&utm_medium=email&id=123"
    canonical_url = canonicalize_url(original_url)

    # Verify tracking params stripped
    assert "utm_source" not in canonical_url
    assert "utm_medium" not in canonical_url
    assert "id=123" in canonical_url  # Legitimate param preserved

    domain = extract_domain(canonical_url)
    assert domain == "example.com"

    # Step 6: Insert source row (status=pending)
    source_id = insert_source(
        conn=conn,
        ckb_id=ckb_id,
        ingest_run_id=ingest_run_id,
        url_original=original_url,
        canonical_url=canonical_url,
        domain=domain,
        status="pending"
    )

    # Verify source inserted
    source_row = get_source(conn, source_id)
    assert source_row is not None
    assert source_row["status"] == "pending"
    assert source_row["canonical_url"] == canonical_url

    # Step 7: Update to fetching status
    update_source_status(conn, source_id, "fetching")
    source_row = get_source(conn, source_id)
    assert source_row["status"] == "fetching"

    # Step 8: Mock fetch
    mock_content = b"<html><body><h1>Integration Test</h1><p>This is a test document for CP-01 + CP-02 integration.</p></body></html>"
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.url = canonical_url
    mock_response.headers = {
        "content-type": "text/html; charset=utf-8",
        "etag": '"integration-test-etag"',
        "last-modified": "Mon, 01 Jan 2024 00:00:00 GMT"
    }
    mock_response.iter_bytes = lambda: [mock_content]

    with patch("httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response
        fetch_result = basic_fetch(canonical_url, config)

    # Verify fetch result
    assert fetch_result.status_code == 200
    assert fetch_result.content_bytes == mock_content
    assert fetch_result.url_final == canonical_url
    expected_hash = hashlib.sha256(mock_content).hexdigest()
    assert fetch_result.content_hash == expected_hash
    assert len(fetch_result.content_hash) == 64  # SHA256 hex

    # Step 9: Cache to filesystem
    with tempfile.TemporaryDirectory() as tmpdir:
        content_path, headers_path = cache_fetch_result(
            ckb_id=ckb_id,
            source_id=source_id,
            content_bytes=fetch_result.content_bytes,
            headers=fetch_result.headers,
            cache_root=tmpdir
        )

        # Verify cache structure
        assert content_path.exists()
        assert content_path.read_bytes() == mock_content
        assert headers_path.exists()

        expected_cache_dir = Path(tmpdir) / ckb_id / "raw" / source_id
        assert content_path.parent == expected_cache_dir

    # Step 10: Update source with fetch result (status=done)
    update_source_fetch_result(
        conn=conn,
        source_id=source_id,
        status="done",
        url_final=fetch_result.url_final,
        content_hash=fetch_result.content_hash,
        etag=fetch_result.etag,
        last_modified=fetch_result.last_modified
    )

    # Step 11: Verify final state
    final_row = get_source(conn, source_id)
    assert final_row["status"] == "done"
    assert final_row["url_original"] == original_url
    assert final_row["canonical_url"] == canonical_url
    assert final_row["url_final"] == canonical_url
    assert final_row["domain"] == "example.com"
    assert final_row["content_hash"] == expected_hash
    assert final_row["etag"] == '"integration-test-etag"'
    assert final_row["last_modified"] == "Mon, 01 Jan 2024 00:00:00 GMT"
    assert final_row["fetched_at"] is not None

    # Verify foreign key relationships intact
    assert final_row["ckb_id"] == ckb_id
    assert final_row["ingest_run_id"] == ingest_run_id

    # Clean up
    conn.close()

    # SUCCESS: Full CP-01 + CP-02 integration verified
    print("\n✅ CP-01 + CP-02 Integration Smoke Test PASSED")
    print(f"   - Config loaded: {config.config_version}")
    print(f"   - Database created with {len(tables)} tables")
    print(f"   - All ID generators working")
    print(f"   - URL canonicalized: {len(original_url)} → {len(canonical_url)} chars")
    print(f"   - Content fetched and hashed: {len(mock_content)} bytes")
    print(f"   - Source persisted with status transitions: pending → fetching → done")
