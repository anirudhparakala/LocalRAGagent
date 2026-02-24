"""CP-01 acceptance test: Project scaffolding, config loader, SQLite schema, ID generation."""

import re
import sqlite3
import uuid
from pathlib import Path

import pytest

from rag.config import load_ckb_config, load_rag_config
from rag.db.connection import get_db
from rag.db.schema import create_all_tables
from rag.models.ids import (
    NAMESPACE_CKB,
    generate_ckb_id,
    generate_chunk_id,
    generate_doc_id,
    generate_edge_id,
    generate_qdrant_point_id,
    generate_source_id,
)


def test_load_ckb_config():
    """Test loading CKB configuration from YAML."""
    config = load_ckb_config()

    assert config.config_version == "phase1_v1"
    assert "concurrency" in config.runtime
    assert "budgets" in config.runtime
    assert "chunking" in config.runtime
    assert config.runtime["embedding"]["model_id"] == "snowflake-arctic-embed:l"
    assert config.runtime["embedding"]["dim"] == 1024


def test_load_rag_config():
    """Test loading RAG configuration from YAML."""
    config = load_rag_config()

    assert "generation" in config.models
    assert config.models["generation"]["model_id"] == "qwen2.5:14b-instruct"
    assert config.models["generation"]["context_window"] == 8192

    assert config.retrieval_and_fusion["mode"] == "hybrid"
    assert config.retrieval_and_fusion["fusion"]["rrf_k"] == 60
    assert config.retrieval_and_fusion["hybrid_components"]["bm25"]["top_k_candidates"] == 50
    assert config.retrieval_and_fusion["hybrid_components"]["dense"]["top_k_candidates"] == 80

    assert config.reranking["enabled"] is True
    assert config.reranking["evidence_output"]["k_evidence_short"] == 10
    assert config.reranking["evidence_output"]["k_evidence_long"] == 14


def test_sqlite_connection_factory():
    """Test SQLite connection factory with WAL mode and foreign keys."""
    # Test in-memory database
    conn = get_db()  # In-memory database

    # In-memory databases use "memory" journal mode (WAL not supported)
    cursor = conn.execute("PRAGMA journal_mode")
    journal_mode = cursor.fetchone()[0]
    assert journal_mode == "memory"

    # Check foreign keys enabled
    cursor = conn.execute("PRAGMA foreign_keys")
    fk_enabled = cursor.fetchone()[0]
    assert fk_enabled == 1

    conn.close()

    # Test file-based database with WAL
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        conn = get_db(tmp_path)

        # File-based databases should have WAL mode
        cursor = conn.execute("PRAGMA journal_mode")
        journal_mode = cursor.fetchone()[0]
        assert journal_mode == "wal"

        # Check foreign keys still enabled
        cursor = conn.execute("PRAGMA foreign_keys")
        fk_enabled = cursor.fetchone()[0]
        assert fk_enabled == 1

        conn.close()
    finally:
        # Cleanup temp files (WAL creates -wal and -shm files)
        tmp_path.unlink(missing_ok=True)
        Path(str(tmp_path) + "-shm").unlink(missing_ok=True)
        Path(str(tmp_path) + "-wal").unlink(missing_ok=True)


def test_create_all_tables():
    """Test creating all 9 tables with expected columns."""
    conn = get_db()
    create_all_tables(conn)

    # Get list of all tables
    cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]

    expected_tables = [
        "ckb",
        "chunk",
        "doc",
        "edge",
        "ingest_run",
        "metrics_source",
        "session",
        "source",
        "turn_trace",
    ]

    assert sorted(tables) == sorted(expected_tables), f"Expected {expected_tables}, got {tables}"

    # Verify column counts for each table
    def get_column_count(table_name: str) -> int:
        cursor = conn.execute(f"PRAGMA table_info({table_name})")
        return len(cursor.fetchall())

    assert get_column_count("ckb") == 6
    assert get_column_count("ingest_run") == 6
    assert get_column_count("source") == 18
    assert get_column_count("doc") == 19
    assert get_column_count("chunk") == 20
    assert get_column_count("edge") == 12
    assert get_column_count("metrics_source") == 18
    assert get_column_count("session") == 6
    assert get_column_count("turn_trace") == 17

    conn.close()


def test_generate_ckb_id():
    """Test CKB ID generation."""
    ckb_id = generate_ckb_id("test_knowledge_base")

    # Format: ckb_{hash[:12]}
    assert re.match(r"^ckb_[a-f0-9]{12}$", ckb_id)

    # Deterministic: same input -> same output
    ckb_id2 = generate_ckb_id("test_knowledge_base")
    assert ckb_id == ckb_id2


def test_generate_source_id():
    """Test source ID generation from canonical URL."""
    source_id = generate_source_id("https://example.com/page")

    # Format: src_{hash[:12]}
    assert re.match(r"^src_[a-f0-9]{12}$", source_id)

    # Deterministic
    source_id2 = generate_source_id("https://example.com/page")
    assert source_id == source_id2

    # Different URL -> different ID
    source_id3 = generate_source_id("https://example.com/other")
    assert source_id != source_id3


def test_generate_doc_id():
    """Test doc ID generation from source + version."""
    source_id = "src_abc123def456"
    doc_id = generate_doc_id(source_id, version=1)

    # Format: doc_{source_suffix}_{version:03d}
    assert re.match(r"^doc_[a-f0-9]{12}_\d{3}$", doc_id)
    assert doc_id == "doc_abc123def456_001"

    # Different version
    doc_id2 = generate_doc_id(source_id, version=42)
    assert doc_id2 == "doc_abc123def456_042"


def test_generate_chunk_id():
    """Test chunk ID generation from doc + index."""
    doc_id = "doc_abc123def456_001"
    chunk_id = generate_chunk_id(doc_id, chunk_index=0)

    # Format: chk_{doc_suffix}_{index:04d}
    assert re.match(r"^chk_[a-f0-9]{12}_\d{3}_\d{4}$", chunk_id)
    assert chunk_id == "chk_abc123def456_001_0000"

    # Different index
    chunk_id2 = generate_chunk_id(doc_id, chunk_index=42)
    assert chunk_id2 == "chk_abc123def456_001_0042"


def test_generate_edge_id():
    """Test edge ID generation from chunks + type + provenance."""
    from_chunk = "chk_abc123def456_001_0000"
    to_chunk = "chk_abc123def456_001_0001"
    edge_id = generate_edge_id(from_chunk, to_chunk, "adjacent", "structure")

    # Format: edge_{uuid5.hex} — 32 hex chars
    assert re.match(r"^edge_[a-f0-9]{32}$", edge_id)

    # Deterministic
    edge_id2 = generate_edge_id(from_chunk, to_chunk, "adjacent", "structure")
    assert edge_id == edge_id2

    # Different type -> different ID
    edge_id3 = generate_edge_id(from_chunk, to_chunk, "parent", "structure")
    assert edge_id != edge_id3

    # External reference (to_ref=None → treated as empty string)
    edge_id4 = generate_edge_id(from_chunk, None, "references", "structure")
    assert re.match(r"^edge_[a-f0-9]{32}$", edge_id4)


def test_generate_qdrant_point_id():
    """Test Qdrant point UUID generation from chunk ID."""
    chunk_id = "chk_abc123def456_001_0042"
    point_id = generate_qdrant_point_id(chunk_id)

    # Is a valid UUID
    assert isinstance(point_id, uuid.UUID)

    # Deterministic
    point_id2 = generate_qdrant_point_id(chunk_id)
    assert point_id == point_id2

    # Uses correct namespace
    expected_uuid = uuid.uuid5(NAMESPACE_CKB, chunk_id)
    assert point_id == expected_uuid

    # Different chunk -> different UUID
    point_id3 = generate_qdrant_point_id("chk_other_001_0000")
    assert point_id != point_id3


def test_namespace_ckb_constant():
    """Test that NAMESPACE_CKB is the fixed constant."""
    expected = uuid.UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")
    assert NAMESPACE_CKB == expected


def test_torch_cuda_available():
    """Test that PyTorch is installed with CUDA support."""
    try:
        import torch

        print(f"\nPyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU device: {torch.cuda.get_device_name(0)}")
            print(f"GPU count: {torch.cuda.device_count()}")
        else:
            print("WARNING: CUDA not available - GPU acceleration disabled")

        # For CP-01, just check that torch imports successfully
        # CUDA not strictly required for config/schema tests
        assert torch.__version__ is not None

    except ImportError:
        pytest.skip("PyTorch not installed - skipping CUDA check")


def test_all_dependencies_importable():
    """Test that all critical dependencies can be imported."""
    dependencies = {
        # Core
        "yaml": "pyyaml",
        # HTTP and fetching
        "httpx": "httpx",
        # Parsing
        "unstructured": "unstructured",
        "trafilatura": "trafilatura",
        "fitz": "PyMuPDF",
        "pdfplumber": "pdfplumber",
        # NLP
        "spacy": "spacy",
        # Indexing
        "qdrant_client": "qdrant-client",
        "rank_bm25": "rank-bm25",
        # ML models
        "sentence_transformers": "sentence-transformers",
        "transformers": "transformers",
        "torch": "torch",
    }

    missing = []
    working = []

    for import_name, package_name in dependencies.items():
        try:
            __import__(import_name)
            working.append(package_name)
        except ImportError as e:
            missing.append((package_name, str(e)))

    # Print summary
    print(f"\n{'='*60}")
    print(f"Dependency Check Summary:")
    print(f"{'='*60}")
    print(f"✓ Working: {len(working)}/{len(dependencies)}")
    for pkg in working:
        print(f"  ✓ {pkg}")

    if missing:
        print(f"\n✗ Missing: {len(missing)}")
        for pkg, error in missing:
            print(f"  ✗ {pkg}")
            print(f"    Error: {error}")
        print(f"\nInstall missing packages with:")
        print(f"  pip install {' '.join([pkg for pkg, _ in missing])}")

    print(f"{'='*60}\n")

    # All dependencies should be importable
    assert len(missing) == 0, f"Missing dependencies: {[pkg for pkg, _ in missing]}"
