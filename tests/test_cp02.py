"""CP-02 tests: Basic fetch + URL canonicalization + content hash."""

import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path

import pytest
import httpx
from unittest.mock import patch, Mock

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.ingest.canonicalize import canonicalize_url, extract_domain
from rag.ingest.fetcher import basic_fetch, FetchError, FetchBlockedSchemeError, FetchTooLargeError
from rag.ingest.cache import cache_fetch_result
from rag.db.ops_source import insert_source, update_source_status, update_source_fetch_result, get_source
from rag.models.ids import generate_source_id


@pytest.fixture
def config():
    """Load CKB config."""
    return load_ckb_config()


@pytest.fixture
def db_conn():
    """Create in-memory SQLite database with schema and test data."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)

    # Create test CKB and ingest_run records for foreign key constraints
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_test123', 'Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_1', 'Test CKB 1', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_2', 'Test CKB 2', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_test', 'Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_integration', 'Integration Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, started_at, status)
        VALUES ('run_001', 'ckb_test123', '2024-01-01T00:00:00', 'running')
    """)
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, started_at, status)
        VALUES ('run_1', 'ckb_1', '2024-01-01T00:00:00', 'running')
    """)
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, started_at, status)
        VALUES ('run_2', 'ckb_2', '2024-01-01T00:00:00', 'running')
    """)
    conn.commit()

    yield conn
    conn.close()


@pytest.fixture
def temp_cache_dir():
    """Create temporary directory for cache testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestURLCanonicalization:
    """Test URL canonicalization and domain extraction."""

    def test_strips_utm_params(self):
        """Should strip all common tracking parameters."""
        url = "https://example.com/page?utm_source=twitter&utm_medium=social&id=123"
        canonical = canonicalize_url(url)
        assert "utm_source" not in canonical
        assert "utm_medium" not in canonical
        assert "id=123" in canonical  # Legitimate param preserved

    def test_strips_fbclid_and_gclid(self):
        """Should strip Facebook and Google click IDs."""
        url = "https://example.com/page?fbclid=abc123&gclid=xyz789&page=2"
        canonical = canonicalize_url(url)
        assert "fbclid" not in canonical
        assert "gclid" not in canonical
        assert "page=2" in canonical

    def test_normalizes_scheme_and_host(self):
        """Should lowercase scheme and netloc."""
        url = "HTTP://Example.COM/Path?Query=Value"
        canonical = canonicalize_url(url)
        assert canonical.startswith("http://example.com/")
        assert "Path" in canonical  # Path case preserved
        assert "Query=Value" in canonical

    def test_preserves_fragment(self):
        """Should preserve URL fragment."""
        url = "https://example.com/page#section"
        canonical = canonicalize_url(url)
        assert "#section" in canonical

    def test_extract_domain(self):
        """Should extract domain from URL."""
        assert extract_domain("https://example.com/path") == "example.com"
        assert extract_domain("http://subdomain.example.com") == "subdomain.example.com"
        assert extract_domain("HTTPS://Example.COM") == "example.com"


class TestBasicFetch:
    """Test HTTP fetching with httpx."""

    def test_fetch_success(self, config):
        """Should successfully fetch and compute content hash."""
        # Mock httpx response
        mock_content = b"<html><body>Test content</body></html>"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.url = "https://example.com/page"
        mock_response.headers = {
            "content-type": "text/html",
            "etag": '"abc123"',
            "last-modified": "Wed, 21 Oct 2015 07:28:00 GMT"
        }
        mock_response.iter_bytes = lambda: [mock_content]

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.get.return_value = mock_response

            result = basic_fetch("https://example.com/page", config)

            assert result.status_code == 200
            assert result.content_bytes == mock_content
            assert result.url_final == "https://example.com/page"
            assert result.etag == '"abc123"'
            assert result.last_modified == "Wed, 21 Oct 2015 07:28:00 GMT"

            # Verify content hash is correct SHA256
            expected_hash = hashlib.sha256(mock_content).hexdigest()
            assert result.content_hash == expected_hash
            assert len(result.content_hash) == 64  # SHA256 hex length

    def test_fetch_blocked_scheme(self, config):
        """Should reject non-http/https schemes."""
        with pytest.raises(FetchBlockedSchemeError):
            basic_fetch("file:///etc/passwd", config)

        with pytest.raises(FetchBlockedSchemeError):
            basic_fetch("ftp://example.com/file", config)

    def test_fetch_too_large(self, config):
        """Should reject response exceeding size limit."""
        # Mock response with large Content-Length
        mock_response = Mock()
        mock_response.headers = {"content-length": str(100 * 1024 * 1024)}  # 100 MB

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.get.return_value = mock_response

            with pytest.raises(FetchTooLargeError):
                basic_fetch("https://example.com/largefile", config)

    def test_fetch_retry_on_timeout(self, config):
        """Should retry on timeout and eventually succeed."""
        mock_content = b"Success after retry"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.url = "https://example.com/page"
        mock_response.headers = {}
        mock_response.iter_bytes = lambda: [mock_content]

        call_count = 0

        def mock_get(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.TimeoutException("Timeout")
            return mock_response

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.get = mock_get

            # Mock time.sleep to speed up test
            with patch("time.sleep"):
                result = basic_fetch("https://example.com/page", config)

            assert result.status_code == 200
            assert call_count == 2  # First attempt failed, second succeeded


class TestCaching:
    """Test filesystem caching."""

    def test_cache_creates_directory_structure(self, temp_cache_dir):
        """Should create proper directory structure."""
        content = b"Test content"
        headers = {"content-type": "text/html"}

        content_path, headers_path = cache_fetch_result(
            ckb_id="ckb_test123",
            source_id="src_abc456",
            content_bytes=content,
            headers=headers,
            cache_root=temp_cache_dir
        )

        # Verify directory structure
        expected_dir = Path(temp_cache_dir) / "ckb_test123" / "raw" / "src_abc456"
        assert expected_dir.exists()
        assert content_path == expected_dir / "basic_response.bin"
        assert headers_path == expected_dir / "headers.json"

    def test_cache_writes_content(self, temp_cache_dir):
        """Should write raw bytes correctly."""
        content = b"<html>Test</html>"
        headers = {"content-type": "text/html"}

        content_path, _ = cache_fetch_result(
            ckb_id="ckb_test",
            source_id="src_test",
            content_bytes=content,
            headers=headers,
            cache_root=temp_cache_dir
        )

        assert content_path.read_bytes() == content

    def test_cache_writes_headers_json(self, temp_cache_dir):
        """Should write headers as JSON."""
        content = b"Test"
        headers = {
            "content-type": "text/html",
            "etag": '"xyz"',
            "cache-control": "max-age=3600"
        }

        _, headers_path = cache_fetch_result(
            ckb_id="ckb_test",
            source_id="src_test",
            content_bytes=content,
            headers=headers,
            cache_root=temp_cache_dir
        )

        loaded_headers = json.loads(headers_path.read_text())
        assert loaded_headers == headers


class TestSourceDatabaseOps:
    """Test source table operations."""

    def test_insert_source(self, db_conn):
        """Should insert source with generated ID."""
        source_id = insert_source(
            conn=db_conn,
            ckb_id="ckb_test123",
            ingest_run_id="run_001",
            url_original="https://example.com/page?utm_source=test",
            canonical_url="https://example.com/page",
            domain="example.com",
            status="pending"
        )

        # Verify source_id format
        assert source_id.startswith("src_")
        assert len(source_id) == 16  # src_ + 12 hex chars

        # Verify row was inserted
        row = get_source(db_conn, source_id)
        assert row is not None
        assert row["ckb_id"] == "ckb_test123"
        assert row["canonical_url"] == "https://example.com/page"
        assert row["domain"] == "example.com"
        assert row["status"] == "pending"

    def test_deterministic_source_id(self, db_conn):
        """Should generate same source_id for same canonical URL."""
        canonical_url = "https://example.com/page"

        id1 = insert_source(
            db_conn, "ckb_1", "run_1",
            "https://example.com/page?utm_source=a",
            canonical_url, "example.com"
        )

        # Clear DB and insert again
        db_conn.execute("DELETE FROM source")

        id2 = insert_source(
            db_conn, "ckb_2", "run_2",
            "https://example.com/page?utm_source=b",
            canonical_url, "example.com"
        )

        assert id1 == id2  # Deterministic ID

    def test_update_source_status(self, db_conn):
        """Should update status field."""
        source_id = insert_source(
            db_conn, "ckb_test", "run_1",
            "https://example.com", "https://example.com",
            "example.com", "pending"
        )

        update_source_status(db_conn, source_id, "fetching")
        row = get_source(db_conn, source_id)
        assert row["status"] == "fetching"

        update_source_status(db_conn, source_id, "failed", "timeout")
        row = get_source(db_conn, source_id)
        assert row["status"] == "failed"
        assert row["error_reason"] == "timeout"

    def test_update_source_fetch_result(self, db_conn):
        """Should update with fetch metadata."""
        source_id = insert_source(
            db_conn, "ckb_test", "run_1",
            "https://example.com/original",
            "https://example.com/page",
            "example.com", "fetching"
        )

        update_source_fetch_result(
            conn=db_conn,
            source_id=source_id,
            status="done",
            url_final="https://example.com/redirected",
            content_hash="abc123def456" * 5,  # Mock 64-char hash
            etag='"etag-value"',
            last_modified="Wed, 21 Oct 2015 07:28:00 GMT"
        )

        row = get_source(db_conn, source_id)
        assert row["status"] == "done"
        assert row["url_final"] == "https://example.com/redirected"
        assert row["content_hash"] == "abc123def456" * 5
        assert row["etag"] == '"etag-value"'
        assert row["last_modified"] == "Wed, 21 Oct 2015 07:28:00 GMT"
        assert row["fetched_at"] is not None  # Timestamp set


class TestEndToEndCP02:
    """End-to-end integration test for CP-02."""

    def test_full_fetch_pipeline(self, config, db_conn, temp_cache_dir):
        """Test complete flow: canonicalize → fetch → cache → persist."""
        # Setup
        original_url = "https://example.com/page?utm_source=newsletter&id=42"
        ckb_id = "ckb_integration"
        ingest_run_id = "run_001"

        # Step 1: Canonicalize URL
        canonical_url = canonicalize_url(original_url)
        assert "utm_source" not in canonical_url
        assert "id=42" in canonical_url

        domain = extract_domain(canonical_url)
        assert domain == "example.com"

        # Step 2: Insert source row (status=pending)
        source_id = insert_source(
            db_conn, ckb_id, ingest_run_id,
            original_url, canonical_url, domain,
            status="pending"
        )

        # Step 3: Update status to fetching
        update_source_status(db_conn, source_id, "fetching")
        row = get_source(db_conn, source_id)
        assert row["status"] == "fetching"

        # Step 4: Mock fetch
        mock_content = b"<html><body>Test page content</body></html>"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.url = "https://example.com/page"
        mock_response.headers = {
            "content-type": "text/html",
            "etag": '"response-etag"'
        }
        mock_response.iter_bytes = lambda: [mock_content]

        with patch("httpx.Client") as mock_client:
            mock_client.return_value.__enter__.return_value.get.return_value = mock_response
            fetch_result = basic_fetch(canonical_url, config)

        # Step 5: Verify fetch result
        assert fetch_result.status_code == 200
        assert fetch_result.content_bytes == mock_content
        expected_hash = hashlib.sha256(mock_content).hexdigest()
        assert fetch_result.content_hash == expected_hash
        assert len(fetch_result.content_hash) == 64  # SHA256 hex

        # Step 6: Cache to filesystem
        content_path, headers_path = cache_fetch_result(
            ckb_id, source_id,
            fetch_result.content_bytes,
            fetch_result.headers,
            cache_root=temp_cache_dir
        )

        assert content_path.exists()
        assert content_path.read_bytes() == mock_content
        assert headers_path.exists()

        # Step 7: Update source with fetch result (status=done)
        update_source_fetch_result(
            db_conn, source_id, "done",
            fetch_result.url_final,
            fetch_result.content_hash,
            fetch_result.etag,
            fetch_result.last_modified
        )

        # Step 8: Verify final source row
        final_row = get_source(db_conn, source_id)
        assert final_row["status"] == "done"
        assert final_row["url_final"] == "https://example.com/page"
        assert final_row["content_hash"] == expected_hash
        assert final_row["etag"] == '"response-etag"'
        assert final_row["canonical_url"] == canonical_url
        assert final_row["fetched_at"] is not None


def test_browser_headers_constant_shape():
    """_BROWSER_HEADERS must exist with required keys and correct values."""
    from rag.ingest.fetcher import _BROWSER_HEADERS

    assert isinstance(_BROWSER_HEADERS, dict)
    assert "User-Agent" in _BROWSER_HEADERS
    assert _BROWSER_HEADERS["User-Agent"].startswith("Mozilla/")
    assert "python-httpx" not in _BROWSER_HEADERS["User-Agent"]
    assert "Accept" in _BROWSER_HEADERS
    assert "Accept-Language" in _BROWSER_HEADERS
    assert "Accept-Encoding" in _BROWSER_HEADERS
    assert "br" not in _BROWSER_HEADERS["Accept-Encoding"], \
        "brotli must not be advertised (brotli package not installed)"
