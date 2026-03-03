"""CP-01 through CP-04 Integration Test.

Tests the complete pipeline from URL ingestion through to persisted chunks:
- CP-01: Config loading, database schema, ID generation
- CP-02: URL canonicalization, fetch, caching, source persistence
- CP-03: HTML parsing, normalization, quality evaluation, doc persistence
- CP-04: Structure-aware chunking, validation, chunk persistence
"""

import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.models.ids import (
    generate_ckb_id,
    generate_source_id,
    generate_doc_id,
    generate_chunk_id
)
from rag.ingest.canonicalize import canonicalize_url, extract_domain
from rag.ingest.fetcher import basic_fetch
from rag.ingest.cache import cache_fetch_result
from rag.db.ops_source import insert_source, update_source_status, update_source_fetch_result, get_source
from rag.ingest.parse_html import parse_html
from rag.ingest.normalize import normalize_text
from rag.ingest.quality import evaluate_quality
from rag.ingest.doc_type import detect_doc_type
from rag.db.ops_doc import insert_doc, get_doc
from rag.ingest.chunker import chunk_document
from rag.ingest.chunk_validator import validate_chunks
from rag.db.ops_chunk import bulk_insert_chunks, get_chunks_by_doc
from rag.models.chunk import VALID_CHUNK_TYPES


@pytest.fixture
def config():
    """Load CKB config for integration test."""
    return load_ckb_config()


@pytest.fixture
def db_conn():
    """Create in-memory SQLite database with full schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)
    yield conn
    conn.close()


@pytest.fixture
def temp_cache_dir():
    """Create temporary directory for cache testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def fixture_html():
    """Load sample HTML fixture."""
    fixture_path = Path(__file__).parent / "fixtures" / "sample.html"
    return fixture_path.read_bytes()


class TestCP01ThroughCP04Integration:
    """Integration test covering CP-01 through CP-04."""

    def test_full_pipeline_url_to_chunks(
        self,
        config,
        db_conn,
        temp_cache_dir,
        fixture_html,
        tmp_path,
        monkeypatch
    ):
        """Test complete pipeline: URL → source → doc → chunks in database.

        Flow:
        1. [CP-01] Generate CKB ID, create CKB record, create ingest_run
        2. [CP-02] Canonicalize URL, generate source_id, fetch HTML (mocked), cache, persist source
        3. [CP-03] Parse HTML, normalize text, evaluate quality, detect doc_type, persist doc
        4. [CP-04] Chunk document, validate chunks, persist chunks
        5. Verify end-to-end: chunks retrievable from DB with proper IDs and metadata
        """
        # Mock filesystem paths for caching and normalization
        monkeypatch.setattr(
            "rag.ingest.normalize.Path",
            lambda x: tmp_path / x if x == "ckb" else Path(x)
        )

        print("\n=== CP-01 through CP-04 Integration Test ===\n")

        # ===================================================================
        # PHASE 1: CP-01 — Project scaffolding, config, schema, IDs
        # ===================================================================
        print("--- CP-01: Setup ---")

        # Verify config loaded
        assert config is not None
        assert hasattr(config, 'runtime')
        print(f"✓ Config loaded from YAML")

        # Create CKB record
        ckb_name = "Integration Test CKB"
        ckb_id = generate_ckb_id(ckb_name)
        assert ckb_id.startswith("ckb_")
        assert len(ckb_id) == 16  # ckb_ + 12 hex chars
        print(f"✓ Generated CKB ID: {ckb_id}")

        db_conn.execute("""
            INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
            VALUES (?, ?, datetime('now'), datetime('now'), 'building', 'phase1_v1')
        """, (ckb_id, ckb_name))
        db_conn.commit()

        # Create ingest_run
        ingest_run_id = "run_integration_001"
        db_conn.execute("""
            INSERT INTO ingest_run (ingest_run_id, ckb_id, created_at, status)
            VALUES (?, ?, datetime('now'), 'running')
        """, (ingest_run_id, ckb_id))
        db_conn.commit()
        print(f"✓ Created ingest_run: {ingest_run_id}")

        # ===================================================================
        # PHASE 2: CP-02 — Fetch, canonicalize, cache, persist source
        # ===================================================================
        print("\n--- CP-02: Fetch & Source Persistence ---")

        # Canonicalize URL
        original_url = "https://example.com/rag-paper?utm_source=newsletter&id=42"
        canonical_url = canonicalize_url(original_url)
        assert "utm_source" not in canonical_url
        assert "id=42" in canonical_url
        print(f"✓ Canonicalized URL: {canonical_url}")

        # Extract domain
        domain = extract_domain(canonical_url)
        assert domain == "example.com"

        # Generate source_id (deterministic from canonical URL)
        source_id = generate_source_id(canonical_url)
        assert source_id.startswith("src_")
        assert len(source_id) == 16
        print(f"✓ Generated source_id: {source_id}")

        # Insert source record (status=pending)
        insert_source(
            db_conn,
            ckb_id=ckb_id,
            ingest_run_id=ingest_run_id,
            url_original=original_url,
            canonical_url=canonical_url,
            domain=domain,
            status="pending"
        )

        # Update status to fetching
        update_source_status(db_conn, source_id, "fetching")
        print(f"✓ Source status: fetching")

        # Mock HTTP fetch
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.url = canonical_url
        mock_response.headers = {
            "content-type": "text/html; charset=utf-8",
            "etag": '"integration-test-etag"',
            "last-modified": "Mon, 15 Jan 2024 10:00:00 GMT"
        }
        mock_response.iter_bytes = lambda: [fixture_html]

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.get.return_value = mock_response
            fetch_result = basic_fetch(canonical_url, config)

        assert fetch_result.status_code == 200
        content_hash = hashlib.sha256(fixture_html).hexdigest()
        assert fetch_result.content_hash == content_hash
        assert len(fetch_result.content_hash) == 64
        print(f"✓ Fetched HTML: {len(fixture_html)} bytes")
        print(f"✓ Content hash: {content_hash[:16]}...")

        # Cache raw response
        content_path, headers_path = cache_fetch_result(
            ckb_id=ckb_id,
            source_id=source_id,
            content_bytes=fetch_result.content_bytes,
            headers=fetch_result.headers,
            cache_root=temp_cache_dir
        )
        assert content_path.exists()
        assert headers_path.exists()
        print(f"✓ Cached to: {content_path.parent}")

        # Update source with fetch result (status=done)
        update_source_fetch_result(
            db_conn,
            source_id=source_id,
            status="done",
            url_final=fetch_result.url_final,
            content_hash=fetch_result.content_hash,
            etag=fetch_result.etag,
            last_modified=fetch_result.last_modified
        )

        source_row = get_source(db_conn, source_id)
        assert source_row["status"] == "done"
        assert source_row["content_hash"] == content_hash
        print(f"✓ Source persisted with status=done")

        # ===================================================================
        # PHASE 3: CP-03 — Parse, normalize, quality, persist doc
        # ===================================================================
        print("\n--- CP-03: Parse, Normalize, Quality ---")

        # Parse HTML
        elements = parse_html(fixture_html, config)
        assert len(elements) > 0
        print(f"✓ Parsed {len(elements)} document elements")

        # Generate doc_id (deterministic from source_id + version)
        doc_id = generate_doc_id(source_id, version=1)
        assert doc_id.startswith("doc_")
        doc_id_pattern = re.compile(r'^doc_[a-f0-9]+_\d{3}$')
        assert doc_id_pattern.match(doc_id)
        print(f"✓ Generated doc_id: {doc_id}")

        # Normalize text
        text_raw, text_norm = normalize_text(elements, doc_id, config)
        assert len(text_raw) > 0
        assert len(text_norm) > 0
        # Verify NFKC normalization
        assert text_norm == unicodedata.normalize('NFKC', text_norm)
        print(f"✓ Normalized text: {len(text_norm)} chars (NFKC)")

        # Verify normalization artifacts persisted
        parsed_dir = tmp_path / "ckb" / "parsed" / doc_id
        assert parsed_dir.exists()
        assert (parsed_dir / "text_raw.txt").exists()
        assert (parsed_dir / "text_norm.txt").exists()
        assert (parsed_dir / "elements.json").exists()
        print(f"✓ Normalization artifacts persisted")

        # Evaluate quality
        quality_result = evaluate_quality(
            text_raw,
            text_norm,
            elements,
            parser_used="unstructured",
            config=config
        )
        assert 0.0 <= quality_result.score <= 1.0
        assert quality_result.tier in ["OK", "DEGRADED", "FAILED"]
        # Fixture HTML should be viable
        assert quality_result.tier in ["OK", "DEGRADED"]
        print(f"✓ Quality: {quality_result.tier} (score={quality_result.score:.2f})")

        # Detect doc type
        doc_type = detect_doc_type(elements, text_norm)
        assert doc_type in ["paper", "article", "documentation", "legal", "other"]
        print(f"✓ Doc type: {doc_type}")

        # Insert doc row
        insert_doc(
            conn=db_conn,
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

        doc_row = get_doc(db_conn, doc_id)
        assert doc_row is not None
        assert doc_row["doc_id"] == doc_id
        assert doc_row["source_id"] == source_id
        assert doc_row["ckb_id"] == ckb_id
        assert doc_row["quality_tier"] == quality_result.tier
        assert doc_row["quality_signals"] == quality_result.signals
        print(f"✓ Doc persisted to database")

        # ===================================================================
        # PHASE 4: CP-04 — Chunk, validate, persist chunks
        # ===================================================================
        print("\n--- CP-04: Chunk, Validate, Persist ---")

        # Chunk document
        chunks = chunk_document(
            elements=elements,
            doc_id=doc_id,
            ckb_id=ckb_id,
            config=config,
            doc_type=doc_type,
            url_final=canonical_url,
            title=elements[0].text if elements else None
        )
        assert len(chunks) > 0
        print(f"✓ Chunked into {len(chunks)} chunks")

        # Verify chunk IDs are properly formatted
        chunk_id_pattern = re.compile(r'^chk_[a-f0-9]+_\d+_\d{4}$')
        for chunk in chunks:
            assert chunk_id_pattern.match(chunk.chunk_id), \
                f"Invalid chunk_id: {chunk.chunk_id}"
            assert chunk.doc_id == doc_id
            assert chunk.ckb_id == ckb_id
            assert chunk.token_estimate > 0
            assert "citation_anchors" in chunk.metadata_json
            anchors = chunk.metadata_json["citation_anchors"]
            assert anchors["url_final"] == canonical_url
            assert isinstance(anchors["heading_path"], list)

        # Verify chunk indices are contiguous
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))
        print(f"✓ Chunk IDs and indices validated")

        # Validate chunks
        repaired_chunks, validator_report = validate_chunks(chunks, config)
        assert len(repaired_chunks) > 0
        assert validator_report.total_chunks > 0
        print(f"✓ Validator report:")
        print(f"  - Total chunks: {validator_report.total_chunks}")
        print(f"  - Checks passed: {validator_report.checks_passed}")
        print(f"  - Checks failed: {validator_report.checks_failed}")
        print(f"  - Repairs (merge): {validator_report.repairs_merge}")
        print(f"  - Repairs (split): {validator_report.repairs_split}")
        print(f"  - Repairs (relabel): {validator_report.repairs_relabel}")

        # Persist chunks to database
        inserted_count = bulk_insert_chunks(db_conn, repaired_chunks)
        assert inserted_count == len(repaired_chunks)
        print(f"✓ Persisted {inserted_count} chunks to database")

        # ===================================================================
        # PHASE 5: End-to-end verification
        # ===================================================================
        print("\n--- End-to-End Verification ---")

        # Retrieve chunks from database
        retrieved_chunks = get_chunks_by_doc(db_conn, doc_id)
        assert len(retrieved_chunks) == len(repaired_chunks)
        print(f"✓ Retrieved {len(retrieved_chunks)} chunks from database")

        # Verify first chunk
        first_chunk = retrieved_chunks[0]
        assert first_chunk["doc_id"] == doc_id
        assert first_chunk["ckb_id"] == ckb_id
        assert first_chunk["chunk_index"] == 0
        assert first_chunk["active"] == 1
        assert first_chunk["chunk_type"] in VALID_CHUNK_TYPES
        assert "text_norm" in first_chunk or "text_norm_path" in first_chunk

        # Deserialize and verify metadata
        metadata = first_chunk.get("metadata")
        if not metadata:
            metadata = json.loads(first_chunk["metadata_json"])
        assert "citation_anchors" in metadata
        citation_anchors = metadata["citation_anchors"]
        assert citation_anchors["url_final"] == canonical_url
        assert isinstance(citation_anchors["heading_path"], list)
        print(f"✓ First chunk metadata verified")

        # Verify chunk_id format via ID generation function
        expected_chunk_id = generate_chunk_id(doc_id, chunk_index=0)
        assert first_chunk["chunk_id"] == expected_chunk_id
        print(f"✓ Chunk ID matches expected format: {expected_chunk_id}")

        # Verify database foreign key relationships
        # chunk -> doc -> source -> ckb
        cursor = db_conn.cursor()
        cursor.execute("""
            SELECT c.chunk_id, d.doc_id, s.source_id, k.ckb_id
            FROM chunk c
            JOIN doc d ON c.doc_id = d.doc_id
            JOIN source s ON d.source_id = s.source_id
            JOIN ckb k ON s.ckb_id = k.ckb_id
            WHERE c.chunk_id = ?
        """, (expected_chunk_id,))
        fk_row = cursor.fetchone()
        assert fk_row is not None
        assert fk_row[0] == expected_chunk_id  # chunk_id
        assert fk_row[1] == doc_id              # doc_id
        assert fk_row[2] == source_id            # source_id
        assert fk_row[3] == ckb_id               # ckb_id
        print(f"✓ Foreign key relationships verified")

        # ===================================================================
        # Final summary
        # ===================================================================
        print("\n=== Integration Test Summary ===")
        print(f"CKB ID:        {ckb_id}")
        print(f"Ingest Run:    {ingest_run_id}")
        print(f"Source ID:     {source_id}")
        print(f"Doc ID:        {doc_id}")
        print(f"Chunks:        {len(retrieved_chunks)}")
        print(f"Quality:       {quality_result.tier} ({quality_result.score:.2f})")
        print(f"Doc Type:      {doc_type}")
        print(f"Content Hash:  {content_hash[:16]}...")
        print("\n✓ CP-01 through CP-04 integration test PASSED")
        print("  - Config loading, DB schema, ID generation")
        print("  - URL canonicalization, fetch, cache, source persistence")
        print("  - HTML parsing, normalization, quality evaluation, doc persistence")
        print("  - Structure-aware chunking, validation, chunk persistence")
        print("  - End-to-end foreign key relationships verified")
