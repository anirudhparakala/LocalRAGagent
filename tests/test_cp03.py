"""CP-03 tests: HTML parse + normalize + quality eval."""

import sqlite3
import unicodedata
from pathlib import Path

import pytest

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.ingest.parse_html import parse_html
from rag.ingest.normalize import normalize_text
from rag.ingest.quality import evaluate_quality, QualityResult
from rag.ingest.doc_type import detect_doc_type
from rag.db.ops_doc import insert_doc, get_doc
from rag.models.elements import DocumentElement
from rag.models.ids import generate_doc_id


@pytest.fixture
def config():
    """Load CKB config."""
    return load_ckb_config()


@pytest.fixture
def db_conn():
    """Create in-memory SQLite database with schema."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)

    # Create test CKB and source for foreign key constraints
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_test', 'Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, created_at, status)
        VALUES ('run_001', 'ckb_test', '2024-01-01T00:00:00', 'running')
    """)
    # Create source with 64-char content_hash (SHA256 hex length)
    content_hash = 'abc123def456' + '0' * 52
    conn.execute("""
        INSERT INTO source (
            source_id, ingest_run_id, ckb_id, url_original, canonical_url,
            domain, status, content_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        'src_test123', 'run_001', 'ckb_test',
        'https://example.com/page', 'https://example.com/page',
        'example.com', 'done', content_hash
    ))
    conn.commit()

    yield conn
    conn.close()


@pytest.fixture
def fixture_html():
    """Load sample HTML fixture."""
    fixture_path = Path(__file__).parent / "fixtures" / "sample.html"
    return fixture_path.read_bytes()


class TestHTMLParsing:
    """Test HTML parsing with Unstructured."""

    def test_parse_html_returns_elements(self, fixture_html, config):
        """Should parse HTML into DocumentElement list."""
        elements = parse_html(fixture_html, config)

        assert len(elements) > 0
        assert all(isinstance(elem, DocumentElement) for elem in elements)

    def test_elements_have_valid_fields(self, fixture_html, config):
        """Should have all required DocumentElement fields."""
        elements = parse_html(fixture_html, config)

        for elem in elements:
            assert isinstance(elem.element_id, int)
            assert elem.element_id >= 0
            assert isinstance(elem.element_type, str)
            assert len(elem.element_type) > 0
            assert isinstance(elem.text, str)
            assert isinstance(elem.metadata, dict)

    def test_extracts_text_content(self, fixture_html, config):
        """Should extract text content from HTML."""
        elements = parse_html(fixture_html, config)

        # Concatenate all text
        full_text = " ".join(elem.text for elem in elements)

        # Verify key content is present
        assert "Retrieval-Augmented Generation" in full_text
        assert "Abstract" in full_text
        assert "RAG" in full_text

    def test_identifies_element_types(self, fixture_html, config):
        """Should identify different element types."""
        elements = parse_html(fixture_html, config)

        element_types = {elem.element_type for elem in elements}

        # Should have at least Title and NarrativeText
        assert len(element_types) > 1
        # Common types from Unstructured
        assert any(t in element_types for t in ["Title", "NarrativeText", "ListItem"])


class TestTextNormalization:
    """Test text normalization."""

    def test_normalize_produces_both_raw_and_norm(self, fixture_html, config):
        """Should return both text_raw and text_norm."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"

        text_raw, text_norm = normalize_text(elements, doc_id, config)

        assert isinstance(text_raw, str)
        assert isinstance(text_norm, str)
        assert len(text_raw) > 0
        assert len(text_norm) > 0

    def test_text_norm_is_nfkc_normalized(self, fixture_html, config):
        """Should apply Unicode NFKC normalization."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"

        _, text_norm = normalize_text(elements, doc_id, config)

        # Verify NFKC normalization by checking it's idempotent
        nfkc_again = unicodedata.normalize('NFKC', text_norm)
        assert text_norm == nfkc_again

    def test_whitespace_normalization(self, fixture_html, config):
        """Should normalize whitespace correctly."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"

        _, text_norm = normalize_text(elements, doc_id, config)

        # Should not have excessive whitespace
        assert "   " not in text_norm  # No triple spaces
        assert "\n\n\n" not in text_norm  # No triple newlines

        # Should be trimmed
        assert text_norm == text_norm.strip()

    def test_persists_to_filesystem(self, fixture_html, config, tmp_path, monkeypatch):
        """Should write text files to parsed/ directory."""
        # Mock the ckb directory to tmp_path
        monkeypatch.setattr("rag.ingest.normalize.Path", lambda x: tmp_path / x if x == "ckb" else Path(x))

        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"

        text_raw, text_norm = normalize_text(elements, doc_id, config)

        # Check files were created
        parsed_dir = tmp_path / "ckb" / "parsed" / doc_id
        assert parsed_dir.exists()
        assert (parsed_dir / "text_raw.txt").exists()
        assert (parsed_dir / "text_norm.txt").exists()
        assert (parsed_dir / "elements.json").exists()

        # Verify content
        assert (parsed_dir / "text_raw.txt").read_text(encoding="utf-8") == text_raw
        assert (parsed_dir / "text_norm.txt").read_text(encoding="utf-8") == text_norm


class TestQualityEvaluation:
    """Test document quality evaluation."""

    def test_evaluate_quality_returns_result(self, fixture_html, config):
        """Should return QualityResult with all fields."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        text_raw, text_norm = normalize_text(elements, doc_id, config)

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        assert isinstance(result, QualityResult)
        assert isinstance(result.score, float)
        assert isinstance(result.tier, str)
        assert isinstance(result.signals, dict)

    def test_quality_score_in_valid_range(self, fixture_html, config):
        """Should produce score in [0, 1]."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        text_raw, text_norm = normalize_text(elements, doc_id, config)

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        assert 0.0 <= result.score <= 1.0

    def test_quality_tier_is_valid(self, fixture_html, config):
        """Should assign valid quality tier."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        text_raw, text_norm = normalize_text(elements, doc_id, config)

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        assert result.tier in ["OK", "DEGRADED", "FAILED"]

    def test_fixture_passes_viability(self, fixture_html, config):
        """Sample HTML should pass viability check."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        text_raw, text_norm = normalize_text(elements, doc_id, config)

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        # Should not be FAILED (viable)
        assert result.tier in ["OK", "DEGRADED"]

    def test_quality_signals_populated(self, fixture_html, config):
        """Should populate all 6 quality feature signals."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        text_raw, text_norm = normalize_text(elements, doc_id, config)

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        # Check for feature signals (if not FAILED)
        if result.tier != "FAILED":
            signals = result.signals
            assert "f_len" in signals
            assert "f_alpha" in signals
            assert "f_boiler" in signals
            assert "f_repeat" in signals
            assert "f_struct" in signals
            assert "f_parse" in signals

    def test_viability_failure_short_text(self, config):
        """Should fail viability for very short text."""
        # Create minimal elements with very short text
        elements = [
            DocumentElement(
                element_id=0,
                element_type="NarrativeText",
                text="Too short.",
                metadata={}
            )
        ]
        text_raw = "Too short."
        text_norm = "Too short."

        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)

        assert result.tier == "FAILED"
        assert result.score == 0.0

    def test_viability_failure_low_alpha_ratio(self, config):
        """Should fail viability for low alphabetic character ratio."""
        # Create text with lots of non-alpha characters
        text = "123456789 " * 200  # Numbers only, 2000+ chars but low alpha
        elements = [
            DocumentElement(
                element_id=0,
                element_type="NarrativeText",
                text=text,
                metadata={}
            )
        ]

        result = evaluate_quality(text, text, elements, "unstructured", config)

        assert result.tier == "FAILED"


class TestDocTypeDetection:
    """Test document type detection heuristics."""

    def test_detects_paper_type(self, fixture_html, config):
        """Should detect paper doc_type for sample HTML."""
        elements = parse_html(fixture_html, config)
        doc_id = "doc_test123_001"
        _, text_norm = normalize_text(elements, doc_id, config)

        doc_type = detect_doc_type(elements, text_norm)

        # Sample HTML has Abstract + References + DOI pattern
        assert doc_type == "paper"

    def test_detects_article_type(self, config):
        """Should detect article for narrative structure."""
        elements = [
            DocumentElement(0, "Title", "Article Title", {}),
            DocumentElement(1, "NarrativeText", "First paragraph.", {}),
            DocumentElement(2, "NarrativeText", "Second paragraph.", {}),
            DocumentElement(3, "NarrativeText", "Third paragraph.", {})
        ]
        text_norm = "Article Title\nFirst paragraph.\nSecond paragraph.\nThird paragraph."

        doc_type = detect_doc_type(elements, text_norm)

        assert doc_type == "article"

    def test_detects_documentation_type(self, config):
        """Should detect documentation for code patterns."""
        text_norm = """
        API Reference

        GET /api/users

        function getUserById(id) {
            return fetch(`/api/users/${id}`);
        }
        """
        elements = [
            DocumentElement(0, "Title", "API Reference", {}),
            DocumentElement(1, "NarrativeText", text_norm, {})
        ]

        doc_type = detect_doc_type(elements, text_norm)

        assert doc_type == "documentation"

    def test_detects_legal_type(self, config):
        """Should detect legal for clause patterns."""
        text_norm = """
        Section 1.2 Definitions

        The parties hereby agree that this agreement shall be binding.
        Whereas the parties have entered into this contract pursuant to the terms.
        """
        elements = [
            DocumentElement(0, "Title", "Section 1.2 Definitions", {}),
            DocumentElement(1, "NarrativeText", text_norm, {})
        ]

        doc_type = detect_doc_type(elements, text_norm)

        assert doc_type == "legal"

    def test_defaults_to_other(self, config):
        """Should default to 'other' for unrecognized types."""
        elements = [
            DocumentElement(0, "NarrativeText", "Just some random text here.", {})
        ]
        text_norm = "Just some random text here."

        doc_type = detect_doc_type(elements, text_norm)

        assert doc_type == "other"


class TestDocDatabaseOps:
    """Test doc table operations."""

    def test_insert_doc(self, db_conn):
        """Should insert doc row with all fields."""
        doc_id = generate_doc_id("src_test123", 1)

        insert_doc(
            conn=db_conn,
            doc_id=doc_id,
            source_id="src_test123",
            ckb_id="ckb_test",
            version=1,
            active=True,
            title="Test Document",
            author="Test Author",
            published_at="2024-01-01T00:00:00",
            date_confidence="high",
            language="en",
            doc_type="article",
            parser_used="unstructured",
            ocr_used=False,
            quality_tier="OK",
            quality_score=0.85,
            quality_signals={"f_len": 0.9, "f_alpha": 0.95}
        )

        # Verify row was inserted
        doc = get_doc(db_conn, doc_id)
        assert doc is not None
        assert doc["doc_id"] == doc_id
        assert doc["source_id"] == "src_test123"
        assert doc["ckb_id"] == "ckb_test"
        assert doc["version"] == 1
        assert doc["active"] == 1  # SQLite stores as int
        assert doc["title"] == "Test Document"
        assert doc["doc_type"] == "article"
        assert doc["quality_tier"] == "OK"
        assert doc["quality_score"] == 0.85

    def test_get_doc_deserializes_quality_signals(self, db_conn):
        """Should deserialize quality_signals JSON."""
        doc_id = generate_doc_id("src_test123", 1)
        quality_signals = {
            "f_len": 0.8,
            "f_alpha": 0.9,
            "f_boiler": 0.95,
            "f_repeat": 0.85,
            "f_struct": 0.7,
            "f_parse": 0.7
        }

        insert_doc(
            db_conn, doc_id, "src_test123", "ckb_test", 1, True,
            None, None, None, None, "en", "other", "unstructured", False,
            "OK", 0.75, quality_signals
        )

        doc = get_doc(db_conn, doc_id)
        assert "quality_signals" in doc
        assert doc["quality_signals"] == quality_signals


class TestEndToEndCP03:
    """End-to-end integration test for CP-03."""

    def test_full_parse_normalize_quality_pipeline(self, fixture_html, config, db_conn, tmp_path, monkeypatch):
        """Test complete flow: parse → normalize → quality → doc_type → persist."""
        # Mock filesystem path
        monkeypatch.setattr("rag.ingest.normalize.Path", lambda x: tmp_path / x if x == "ckb" else Path(x))

        # Step 1: Parse HTML
        elements = parse_html(fixture_html, config)
        assert len(elements) > 0
        print(f"Parsed {len(elements)} elements")

        # Step 2: Normalize text
        doc_id = generate_doc_id("src_test123", 1)
        text_raw, text_norm = normalize_text(elements, doc_id, config)
        assert len(text_norm) > 0
        assert text_norm == unicodedata.normalize('NFKC', text_norm)
        print(f"Normalized text: {len(text_norm)} chars")

        # Step 3: Evaluate quality
        result = evaluate_quality(text_raw, text_norm, elements, "unstructured", config)
        assert 0.0 <= result.score <= 1.0
        assert result.tier in ["OK", "DEGRADED"]
        print(f"Quality: {result.tier} (score={result.score:.2f})")

        # Step 4: Detect doc type
        doc_type = detect_doc_type(elements, text_norm)
        assert doc_type in ["paper", "article", "documentation", "legal", "other"]
        print(f"Doc type: {doc_type}")

        # Step 5: Insert doc row
        insert_doc(
            conn=db_conn,
            doc_id=doc_id,
            source_id="src_test123",
            ckb_id="ckb_test",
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
            quality_tier=result.tier,
            quality_score=result.score,
            quality_signals=result.signals
        )

        # Step 6: Verify doc row persisted correctly
        doc = get_doc(db_conn, doc_id)
        assert doc is not None
        assert doc["doc_id"] == doc_id
        assert doc["source_id"] == "src_test123"
        assert doc["quality_tier"] == result.tier
        assert doc["quality_score"] == result.score
        assert doc["doc_type"] == doc_type
        assert doc["parser_used"] == "unstructured"
        assert doc["quality_signals"] == result.signals

        print(f"✓ CP-03 end-to-end test passed")
        print(f"  - Elements: {len(elements)}")
        print(f"  - Text length: {len(text_norm)} chars")
        print(f"  - Quality: {result.tier} ({result.score:.2f})")
        print(f"  - Doc type: {doc_type}")
        print(f"  - Doc persisted: {doc_id}")
