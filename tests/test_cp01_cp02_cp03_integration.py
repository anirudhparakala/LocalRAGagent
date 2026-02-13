"""Integration test: CP-01 + CP-02 + CP-03.

Smoke path: Config → DB → Fetch → Parse → Normalize → Quality → Persist
"""

import hashlib
import sqlite3
import tempfile
import unicodedata
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.models.ids import generate_ckb_id, generate_source_id, generate_doc_id
from rag.ingest.canonicalize import canonicalize_url, extract_domain
from rag.ingest.fetcher import basic_fetch
from rag.ingest.cache import cache_fetch_result
from rag.db.ops_source import insert_source, update_source_status, update_source_fetch_result, get_source
from rag.ingest.parse_html import parse_html
from rag.ingest.normalize import normalize_text
from rag.ingest.quality import evaluate_quality
from rag.ingest.doc_type import detect_doc_type
from rag.db.ops_doc import insert_doc, get_doc


@pytest.fixture
def fixture_html():
    """Load sample HTML fixture."""
    fixture_path = Path(__file__).parent / "fixtures" / "sample.html"
    return fixture_path.read_bytes()


def test_cp01_cp02_cp03_integration_smoke_path(fixture_html, tmp_path, monkeypatch):
    """Integration smoke test: URL → fetch → parse → normalize → quality → doc persist.

    Tests the full pipeline from CP-01 through CP-03:
    - CP-01: Config loading, DB setup, ID generation
    - CP-02: URL canonicalization, fetch, cache, source persistence
    - CP-03: HTML parsing, text normalization, quality eval, doc type, doc persistence
    """

    # ===== CP-01: Config + Database + IDs =====
    print("\n=== CP-01: Config + Database + IDs ===")

    # Load config
    config = load_ckb_config()
    assert config.config_version == "phase1_v1"
    print(f"✓ Config loaded: {config.config_version}")

    # Create in-memory database
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)
    print("✓ Database created with all 9 tables")

    # Generate IDs
    ckb_id = generate_ckb_id("Integration Test CKB")
    assert ckb_id.startswith("ckb_")
    print(f"✓ Generated ckb_id: {ckb_id}")

    # Insert CKB and ingest_run
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES (?, 'Integration Test', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """, (ckb_id,))

    ingest_run_id = "run_integration_001"
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, created_at, status)
        VALUES (?, ?, '2024-01-01T00:00:00', 'running')
    """, (ingest_run_id, ckb_id))
    conn.commit()
    print(f"✓ CKB and ingest_run created")

    # ===== CP-02: Fetch + Canonicalize + Cache + Source Persist =====
    print("\n=== CP-02: Fetch + Canonicalize + Cache + Source Persist ===")

    # Canonicalize URL
    original_url = "https://example.com/rag-article?utm_source=newsletter&id=42"
    canonical_url = canonicalize_url(original_url)
    domain = extract_domain(canonical_url)

    assert "utm_source" not in canonical_url
    assert "id=42" in canonical_url
    assert domain == "example.com"
    print(f"✓ URL canonicalized: {canonical_url}")

    # Generate source_id (deterministic from canonical URL)
    source_id = generate_source_id(canonical_url)
    assert source_id.startswith("src_")
    print(f"✓ Generated source_id: {source_id}")

    # Insert source (pending)
    insert_source(conn, ckb_id, ingest_run_id, original_url, canonical_url, domain, "pending")
    print("✓ Source inserted with status=pending")

    # Update to fetching
    update_source_status(conn, source_id, "fetching")

    # Mock fetch
    mock_content = fixture_html  # Use real fixture HTML
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.url = canonical_url
    mock_response.headers = {
        "content-type": "text/html; charset=utf-8",
        "etag": '"integration-test-etag"'
    }
    mock_response.iter_bytes = lambda: [mock_content]

    with patch("httpx.Client") as mock_client:
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response
        fetch_result = basic_fetch(canonical_url, config)

    assert fetch_result.status_code == 200
    assert fetch_result.content_bytes == mock_content
    content_hash = hashlib.sha256(mock_content).hexdigest()
    assert fetch_result.content_hash == content_hash
    print(f"✓ Fetched {len(mock_content)} bytes, hash={content_hash[:16]}...")

    # Cache to filesystem
    cache_root = tmp_path / "cache"
    content_path, headers_path = cache_fetch_result(
        ckb_id, source_id,
        fetch_result.content_bytes,
        fetch_result.headers,
        cache_root=str(cache_root)
    )

    assert content_path.exists()
    assert headers_path.exists()
    print(f"✓ Cached to {content_path.parent}")

    # Update source with fetch result
    update_source_fetch_result(
        conn, source_id, "done",
        fetch_result.url_final,
        fetch_result.content_hash,
        fetch_result.etag,
        fetch_result.last_modified
    )

    source_row = get_source(conn, source_id)
    assert source_row["status"] == "done"
    assert source_row["content_hash"] == content_hash
    print("✓ Source updated with status=done")

    # ===== CP-03: Parse + Normalize + Quality + Doc Type + Persist =====
    print("\n=== CP-03: Parse + Normalize + Quality + Doc Type + Persist ===")

    # Mock filesystem for normalize (parsed/ directory)
    monkeypatch.setattr("rag.ingest.normalize.Path", lambda x: tmp_path / x if x == "ckb" else Path(x))

    # Parse HTML
    elements = parse_html(fetch_result.content_bytes, config)
    assert len(elements) > 0
    print(f"✓ Parsed {len(elements)} elements")

    element_types = {elem.element_type for elem in elements}
    print(f"  Element types: {element_types}")

    # Generate doc_id
    doc_id = generate_doc_id(source_id, version=1)
    assert doc_id.startswith("doc_")
    print(f"✓ Generated doc_id: {doc_id}")

    # Normalize text
    text_raw, text_norm = normalize_text(elements, doc_id, config)
    assert len(text_raw) > 0
    assert len(text_norm) > 0
    assert text_norm == unicodedata.normalize('NFKC', text_norm)
    print(f"✓ Normalized text: {len(text_norm)} chars")

    # Verify files persisted
    parsed_dir = tmp_path / "ckb" / "parsed" / doc_id
    assert (parsed_dir / "text_raw.txt").exists()
    assert (parsed_dir / "text_norm.txt").exists()
    assert (parsed_dir / "elements.json").exists()
    print(f"✓ Persisted to {parsed_dir}")

    # Evaluate quality
    quality_result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)
    assert 0.0 <= quality_result.score <= 1.0
    assert quality_result.tier in ["OK", "DEGRADED", "FAILED"]
    print(f"✓ Quality: {quality_result.tier} (score={quality_result.score:.2f})")

    # Detect doc type
    doc_type = detect_doc_type(elements, text_norm)
    assert doc_type in ["paper", "article", "documentation", "legal", "other"]
    print(f"✓ Doc type: {doc_type}")

    # Insert doc row
    insert_doc(
        conn=conn,
        doc_id=doc_id,
        source_id=source_id,
        ckb_id=ckb_id,
        version=1,
        active=True,
        title=elements[0].text if elements else None,
        author=None,
        published_at=None,
        date_confidence=None,
        language="en",
        doc_type=doc_type,
        parser_used="unstructured",
        ocr_used=False,
        quality_tier=quality_result.tier,
        quality_score=quality_result.score,
        quality_signals=quality_result.signals
    )

    # Verify doc persisted
    doc_row = get_doc(conn, doc_id)
    assert doc_row is not None
    assert doc_row["source_id"] == source_id
    assert doc_row["quality_tier"] == quality_result.tier
    assert doc_row["quality_score"] == quality_result.score
    assert doc_row["doc_type"] == doc_type
    print(f"✓ Doc persisted: {doc_id}")

    # ===== Final Verification =====
    print("\n=== Final Verification ===")

    # Verify full chain in database
    cursor = conn.cursor()

    # Count tables
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [row[0] for row in cursor.fetchall()]
    assert len(tables) >= 9
    print(f"✓ Database has {len(tables)} tables")

    # Verify CKB
    cursor.execute("SELECT * FROM ckb WHERE ckb_id = ?", (ckb_id,))
    assert cursor.fetchone() is not None

    # Verify source chain
    cursor.execute("SELECT * FROM source WHERE source_id = ?", (source_id,))
    source = cursor.fetchone()
    assert source is not None

    # Verify doc chain
    cursor.execute("SELECT * FROM doc WHERE doc_id = ?", (doc_id,))
    doc = cursor.fetchone()
    assert doc is not None

    print("✓ Full chain verified: ckb → ingest_run → source → doc")

    # ===== Summary =====
    print("\n" + "="*60)
    print("CP-01 → CP-02 → CP-03 INTEGRATION TEST PASSED ✓")
    print("="*60)
    print(f"CKB ID:      {ckb_id}")
    print(f"Source ID:   {source_id}")
    print(f"Doc ID:      {doc_id}")
    print(f"URL:         {canonical_url}")
    print(f"Content:     {len(mock_content)} bytes")
    print(f"Elements:    {len(elements)}")
    print(f"Text:        {len(text_norm)} chars")
    print(f"Quality:     {quality_result.tier} ({quality_result.score:.2f})")
    print(f"Doc Type:    {doc_type}")
    print("="*60)

    conn.close()
