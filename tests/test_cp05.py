"""CP-05 tests: Embedding + Qdrant upsert + BM25 build.

Tests metadata denormalization, Ollama embedding, Qdrant vector store,
and BM25 lexical index per plan.md CP-05 acceptance criteria.
"""

import sqlite3
import json
import pickle
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import List, Tuple

import pytest
import httpx
import time

from rag.config import load_ckb_config
from rag.db.schema import create_all_tables
from rag.models.chunk import ChunkRecord
from rag.models.ids import generate_source_id, generate_doc_id, generate_chunk_id, generate_qdrant_point_id
from rag.index.metadata_denorm import denormalize_metadata
from rag.index.embedder import embed_chunks, EmbedError
from rag.index.qdrant_store import QdrantStore, QdrantUpsertError
from rag.index.bm25_store import BM25Store, BM25BuildError


# Helper to check if Ollama is running
def is_ollama_running() -> bool:
    """Check if Ollama server is running and responsive."""
    try:
        response = httpx.get("http://localhost:11434/api/tags", timeout=2.0)
        return response.status_code == 200
    except Exception:
        return False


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

    # Create test CKB
    conn.execute("""
        INSERT INTO ckb (ckb_id, name, created_at, updated_at, build_status, config_version)
        VALUES ('ckb_test', 'Test CKB', '2024-01-01T00:00:00', '2024-01-01T00:00:00', 'building', 'phase1_v1')
    """)

    # Create ingest run
    conn.execute("""
        INSERT INTO ingest_run (ingest_run_id, ckb_id, started_at, status)
        VALUES ('run_001', 'ckb_test', '2024-01-01T00:00:00', 'running')
    """)

    # Create test source
    source_id = generate_source_id("https://example.com/doc1")
    conn.execute("""
        INSERT INTO source (
            source_id, ingest_run_id, ckb_id, url_original, canonical_url,
            domain, status, content_hash, url_final
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        source_id, 'run_001', 'ckb_test',
        'https://example.com/doc1', 'https://example.com/doc1',
        'example.com', 'done', 'a' * 64, 'https://example.com/doc1'
    ))

    # Create test doc with quality fields
    doc_id = generate_doc_id(source_id, 1)
    conn.execute("""
        INSERT INTO doc (
            doc_id, source_id, ckb_id, version, active, language,
            doc_type, parser_used, ocr_used, quality_tier, quality_score,
            quality_signals_json, title, published_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_id, source_id, 'ckb_test', 1, True, 'en',
        'article', 'unstructured', False, 'OK', 0.85,
        '{}', 'Test Document Title', '2024-01-15'
    ))

    conn.commit()
    yield conn
    conn.close()


@pytest.fixture
def sample_chunks(db_conn):
    """Create sample ChunkRecord objects for testing."""
    source_id = generate_source_id("https://example.com/doc1")
    doc_id = generate_doc_id(source_id, 1)

    chunks = []
    for i in range(5):
        chunk = ChunkRecord(
            chunk_id=generate_chunk_id(doc_id, i),
            doc_id=doc_id,
            ckb_id="ckb_test",
            chunk_index=i,
            active=True,
            heading_path=["Section 1", "Subsection 1.1"],
            chunk_type="paragraph",
            page=None,
            element_index_start=i,
            element_index_end=i,
            start_offset=None,
            end_offset=None,
            text_raw=f"This is chunk number {i} with some content.",
            text_norm=f"this is chunk number {i} with some content.",
            token_estimate=10,
            metadata_json={},
            duplicate_of_chunk_id=None,
            boilerplate_flag=False
        )
        chunks.append(chunk)

    # Add a duplicate chunk
    dup_chunk = ChunkRecord(
        chunk_id=generate_chunk_id(doc_id, 5),
        doc_id=doc_id,
        ckb_id="ckb_test",
        chunk_index=5,
        active=True,
        heading_path=["Section 1"],
        chunk_type="paragraph",
        page=None,
        element_index_start=5,
        element_index_end=5,
        start_offset=None,
        end_offset=None,
        text_raw="Duplicate content",
        text_norm="duplicate content",
        token_estimate=5,
        metadata_json={},
        duplicate_of_chunk_id=generate_chunk_id(doc_id, 0),  # Duplicate of chunk 0
        boilerplate_flag=False
    )
    chunks.append(dup_chunk)

    # Add a boilerplate chunk
    boiler_chunk = ChunkRecord(
        chunk_id=generate_chunk_id(doc_id, 6),
        doc_id=doc_id,
        ckb_id="ckb_test",
        chunk_index=6,
        active=True,
        heading_path=["Footer"],
        chunk_type="paragraph",
        page=None,
        element_index_start=6,
        element_index_end=6,
        start_offset=None,
        end_offset=None,
        text_raw="Copyright footer",
        text_norm="copyright footer",
        token_estimate=3,
        metadata_json={},
        duplicate_of_chunk_id=None,
        boilerplate_flag=True
    )
    chunks.append(boiler_chunk)

    return chunks


@pytest.fixture
def temp_cache_root(tmp_path):
    """Create temporary cache directory."""
    cache_dir = tmp_path / "ckb"
    cache_dir.mkdir()
    yield str(cache_dir)
    # Cleanup: Windows file locking with Qdrant - best effort only
    # pytest will clean up tmp_path automatically


# ============================================================================
# METADATA DENORMALIZATION TESTS
# ============================================================================

class TestMetadataDenormalization:
    """Test metadata_denorm module."""

    def test_denormalize_copies_10_fields(self, db_conn, sample_chunks):
        """Should copy all 10 required fields from doc + source tables."""
        chunks = sample_chunks[:3]  # Use first 3 chunks

        result = denormalize_metadata(db_conn, chunks)

        assert len(result) == 3
        for chunk in result:
            meta = chunk.metadata_json

            # Check all 10 fields are present
            assert "source_id" in meta
            assert "doc_quality_score" in meta
            assert "doc_quality_tier" in meta
            assert "token_estimate" in meta
            assert "doc_version" in meta
            assert "url_final" in meta
            assert "title" in meta
            assert "doc_type" in meta
            assert "language" in meta
            assert "published_at" in meta

            # Verify values
            assert meta["doc_quality_score"] == 0.85
            assert meta["doc_quality_tier"] == "OK"
            assert meta["token_estimate"] == chunk.token_estimate
            assert meta["doc_version"] == 1
            assert meta["url_final"] == "https://example.com/doc1"
            assert meta["title"] == "Test Document Title"
            assert meta["doc_type"] == "article"
            assert meta["language"] == "en"
            assert meta["published_at"] == "2024-01-15"

    def test_denormalize_persists_to_sqlite(self, db_conn, sample_chunks):
        """Should persist updated metadata_json to SQLite."""
        chunks = sample_chunks[:2]

        denormalize_metadata(db_conn, chunks)

        # Read back from database
        cursor = db_conn.cursor()
        for chunk in chunks:
            cursor.execute(
                "SELECT metadata_json FROM chunk WHERE chunk_id = ?",
                (chunk.chunk_id,)
            )
            row = cursor.fetchone()
            assert row is None  # Chunks not in DB yet - this tests the UPDATE would work

        # Insert chunks first
        for chunk in chunks:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate, "{}"
            ))
        db_conn.commit()

        # Now denormalize should update
        denormalize_metadata(db_conn, chunks)

        # Verify persistence
        for chunk in chunks:
            cursor.execute(
                "SELECT metadata_json FROM chunk WHERE chunk_id = ?",
                (chunk.chunk_id,)
            )
            row = cursor.fetchone()
            assert row is not None
            stored_meta = json.loads(row[0])
            assert "doc_quality_score" in stored_meta
            assert stored_meta["doc_quality_score"] == 0.85

    def test_denormalize_handles_multiple_docs(self, db_conn):
        """Should query doc + source once per unique doc_id."""
        # Create second source and doc
        source_id2 = generate_source_id("https://example.com/doc2")
        db_conn.execute("""
            INSERT INTO source (
                source_id, ingest_run_id, ckb_id, url_original, canonical_url,
                domain, status, content_hash, url_final
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            source_id2, 'run_001', 'ckb_test',
            'https://example.com/doc2', 'https://example.com/doc2',
            'example.com', 'done', 'b' * 64, 'https://example.com/doc2'
        ))

        doc_id2 = generate_doc_id(source_id2, 1)
        db_conn.execute("""
            INSERT INTO doc (
                doc_id, source_id, ckb_id, version, active, language,
                doc_type, parser_used, ocr_used, quality_tier, quality_score,
                quality_signals_json, title
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id2, source_id2, 'ckb_test', 1, True, 'fr',
            'paper', 'grobid', False, 'DEGRADED', 0.45,
            '{}', 'Second Document'
        ))
        db_conn.commit()

        # Create chunks from both docs
        source_id1 = generate_source_id("https://example.com/doc1")
        doc_id1 = generate_doc_id(source_id1, 1)

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id1, 0),
                doc_id=doc_id1,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="Doc1 chunk",
                text_norm="doc1 chunk",
                token_estimate=5,
                metadata_json={}
            ),
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id2, 0),
                doc_id=doc_id2,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="Doc2 chunk",
                text_norm="doc2 chunk",
                token_estimate=5,
                metadata_json={}
            )
        ]

        result = denormalize_metadata(db_conn, chunks)

        # Verify different metadata for each doc
        assert result[0].metadata_json["title"] == "Test Document Title"
        assert result[0].metadata_json["doc_quality_tier"] == "OK"
        assert result[1].metadata_json["title"] == "Second Document"
        assert result[1].metadata_json["doc_quality_tier"] == "DEGRADED"
        assert result[1].metadata_json["language"] == "fr"

    def test_denormalize_handles_missing_doc(self, db_conn):
        """Should skip chunks whose doc_id is not found."""
        fake_chunk = ChunkRecord(
            chunk_id="chk_fake_0000",
            doc_id="doc_nonexistent_001",
            ckb_id="ckb_test",
            chunk_index=0,
            active=True,
            heading_path=[],
            chunk_type="paragraph",
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=None,
            end_offset=None,
            text_raw="Fake chunk",
            text_norm="fake chunk",
            token_estimate=5,
            metadata_json={}
        )

        result = denormalize_metadata(db_conn, [fake_chunk])

        # Should not crash, metadata_json should be empty or unchanged
        assert result[0].metadata_json == {}

    def test_denormalize_empty_chunks_list(self, db_conn):
        """Should handle empty chunks list gracefully."""
        result = denormalize_metadata(db_conn, [])
        assert result == []


# ============================================================================
# EMBEDDER TESTS
# ============================================================================

class TestEmbedder:
    """Test embedder module (Ollama /api/embed)."""

    def test_embed_chunks_calls_ollama_api(self, config, sample_chunks):
        """Should call Ollama /api/embed with correct payload."""
        chunks = sample_chunks[:2]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024, [0.2] * 1024]
            }
            mock_client.post.return_value = mock_response

            result = embed_chunks(chunks, config.runtime)

            # Verify API call
            mock_client.post.assert_called_once()
            call_args = mock_client.post.call_args
            assert call_args[0][0] == "http://localhost:11434/api/embed"

            payload = call_args[1]["json"]
            assert payload["model"] == "snowflake-arctic-embed2:568m"
            assert len(payload["input"]) == 2
            assert payload["input"][0] == chunks[0].text_norm

            # Verify result
            assert len(result) == 2
            assert result[0][0] == chunks[0]
            assert len(result[0][1]) == 1024

    def test_embed_chunks_batching(self, config, sample_chunks):
        """Should batch requests by embed_batch_size."""
        # Create 65 chunks (> 32 batch size)
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        large_chunk_list = []
        for i in range(65):
            chunk = ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, i),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=i,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=i,
                element_index_end=i,
                start_offset=None,
                end_offset=None,
                text_raw=f"Chunk {i}",
                text_norm=f"chunk {i}",
                token_estimate=5
            )
            large_chunk_list.append(chunk)

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            # Return appropriate number of embeddings for each batch
            def mock_post(url, json):
                batch_size = len(json["input"])
                mock_response = Mock()
                mock_response.json.return_value = {
                    "embeddings": [[0.1] * 1024] * batch_size
                }
                return mock_response

            mock_client.post.side_effect = mock_post

            result = embed_chunks(large_chunk_list, config.runtime)

            # Should have made 3 calls (32 + 32 + 1)
            assert mock_client.post.call_count == 3
            assert len(result) == 65

    def test_embed_chunks_skips_duplicates(self, config, sample_chunks):
        """Should skip chunks marked as duplicates."""
        # sample_chunks has 1 duplicate (index 5)

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            # Should only embed 5 chunks (0-4, skipping 5 and 6)
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024] * 5
            }
            mock_client.post.return_value = mock_response

            result = embed_chunks(sample_chunks, config.runtime)

            # Should skip duplicate (chunk 5) and boilerplate (chunk 6)
            assert len(result) == 5
            assert all(chunk.duplicate_of_chunk_id is None for chunk, _ in result)
            assert all(not chunk.boilerplate_flag for chunk, _ in result)

    def test_embed_chunks_skips_boilerplate(self, config, sample_chunks):
        """Should skip chunks marked as boilerplate."""
        # sample_chunks has 1 boilerplate chunk (index 6)

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024] * 5
            }
            mock_client.post.return_value = mock_response

            result = embed_chunks(sample_chunks, config.runtime)

            # Verify no boilerplate chunks
            assert all(not chunk.boilerplate_flag for chunk, _ in result)

    def test_embed_chunks_skips_empty_text(self, config):
        """Should skip chunks with empty text_norm."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="",
                text_norm="",  # Empty
                token_estimate=0
            ),
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 1),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=1,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=1,
                element_index_end=1,
                start_offset=None,
                end_offset=None,
                text_raw="Valid content",
                text_norm="valid content",
                token_estimate=5
            )
        ]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024]  # Only 1 embedding
            }
            mock_client.post.return_value = mock_response

            result = embed_chunks(chunks, config.runtime)

            # Should only embed chunk 1
            assert len(result) == 1
            assert result[0][0].chunk_index == 1

    def test_embed_chunks_raises_on_ollama_error(self, config, sample_chunks):
        """Should raise EmbedError on Ollama API failure."""
        chunks = sample_chunks[:2]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            # Simulate HTTP error
            mock_client.post.side_effect = httpx.HTTPError("Connection failed")

            with pytest.raises(EmbedError, match="Ollama /api/embed failed"):
                embed_chunks(chunks, config.runtime)

    def test_embed_chunks_raises_on_embedding_count_mismatch(self, config, sample_chunks):
        """Should raise EmbedError if embedding count doesn't match batch size."""
        chunks = sample_chunks[:2]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            # Return wrong number of embeddings
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024]  # Only 1 instead of 2
            }
            mock_client.post.return_value = mock_response

            with pytest.raises(EmbedError, match="Batch size mismatch"):
                embed_chunks(chunks, config.runtime)

    def test_embed_chunks_empty_list(self, config):
        """Should handle empty chunks list gracefully."""
        result = embed_chunks([], config.runtime)
        assert result == []


# ============================================================================
# QDRANT STORE TESTS
# ============================================================================

class TestQdrantStore:
    """Test QdrantStore class."""

    def test_collection_name_sanitization(self, config, temp_cache_root):
        """Should sanitize model_id for collection name (/ and : → _)."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)

        # snowflake-arctic-embed2:568m → snowflake-arctic-embed2_568m
        assert store.collection_name == "chunks_snowflake-arctic-embed2_568m_1024_v1"

    def test_ensure_collection_creates_collection(self, config, temp_cache_root):
        """Should create Qdrant collection with correct parameters."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)

        store.ensure_collection()

        # Verify collection exists
        collections = store.client.get_collections().collections
        collection_names = [c.name for c in collections]
        assert store.collection_name in collection_names

        # Verify collection config
        collection_info = store.client.get_collection(store.collection_name)
        assert collection_info.config.params.vectors.size == 1024
        assert collection_info.config.params.vectors.distance.name == "COSINE"

    def test_ensure_collection_idempotent(self, config, temp_cache_root):
        """Should be no-op if collection already exists with correct config."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)

        store.ensure_collection()
        store.ensure_collection()  # Second call should not fail

        # Verify only one collection
        collections = store.client.get_collections().collections
        collection_names = [c.name for c in collections]
        assert collection_names.count(store.collection_name) == 1

    def test_ensure_collection_raises_on_dimension_mismatch(self, config, tmp_path):
        """Should raise QdrantUpsertError if collection exists with wrong dimension."""
        from qdrant_client.models import Distance, VectorParams

        cache_root = str(tmp_path / "shared_cache")
        Path(cache_root).mkdir()

        # Manually create a collection with dim=512 but using the 1024 collection name
        # This simulates a corrupted state or manual interference
        store = QdrantStore("ckb_test", config.runtime, cache_root=cache_root)
        collection_name = store.collection_name  # Should be chunks_snowflake-arctic-embed_l_1024_v1

        # Create collection with WRONG dimension (512 instead of 1024)
        store.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=512,  # Wrong dimension
                distance=Distance.COSINE,
                on_disk=False,
            ),
        )

        # Now ensure_collection should detect the mismatch
        with pytest.raises(QdrantUpsertError, match="exists with dim=512, expected dim=1024"):
            store.ensure_collection()

        # Cleanup
        try:
            store.client.close()
        except:
            pass

    def test_upsert_creates_17_field_payload(self, config, temp_cache_root, sample_chunks):
        """Should create payload with all 17 required fields."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        # Denormalize metadata first
        chunk = sample_chunks[0]
        chunk.metadata_json = {
            "source_id": "src_test123",
            "doc_quality_score": 0.85,
            "doc_quality_tier": "OK",
            "doc_version": 1,
            "url_final": "https://example.com/doc1",
            "title": "Test Document",
            "doc_type": "article",
            "language": "en",
            "published_at": "2024-01-15"
        }

        # Create embedding
        vector = [0.1] * 1024
        chunks_with_vectors = [(chunk, vector)]

        store.upsert(chunks_with_vectors)

        # Search to verify payload
        results = store.search(vector, limit=1)
        assert len(results) == 1

        payload = results[0]["payload"]

        # Verify all 17 fields present
        assert payload["chunk_id"] == chunk.chunk_id
        assert payload["ckb_id"] == "ckb_test"
        assert payload["doc_id"] == chunk.doc_id
        assert payload["source_id"] == "src_test123"
        assert payload["doc_version"] == 1
        assert payload["chunk_index"] == chunk.chunk_index
        assert payload["active"] == True
        assert payload["url_final"] == "https://example.com/doc1"
        assert payload["title"] == "Test Document"
        assert payload["doc_type"] == "article"
        assert payload["language"] == "en"
        assert payload["published_at"] == "2024-01-15"
        assert payload["heading_path"] == chunk.heading_path
        assert payload["chunk_type"] == "paragraph"
        assert payload["page"] == None
        assert payload["quality_tier"] == "OK"  # Unprefixed in payload
        assert payload["quality_score"] == 0.85  # Unprefixed in payload

    def test_upsert_maps_metadata_fields_correctly(self, config, temp_cache_root, sample_chunks):
        """Should map doc_quality_score → quality_score in payload."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        chunk = sample_chunks[0]
        chunk.metadata_json = {
            "doc_quality_score": 0.75,  # Prefixed in metadata_json
            "doc_quality_tier": "DEGRADED"
        }

        vector = [0.1] * 1024
        store.upsert([(chunk, vector)])

        results = store.search(vector, limit=1)
        payload = results[0]["payload"]

        # Should be unprefixed in payload
        assert payload["quality_score"] == 0.75
        assert payload["quality_tier"] == "DEGRADED"

    def test_upsert_generates_correct_point_id(self, config, temp_cache_root, sample_chunks):
        """Should generate point ID using uuid5(NAMESPACE_CKB, chunk_id)."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        chunk = sample_chunks[0]
        vector = [0.1] * 1024

        store.upsert([(chunk, vector)])

        # Verify point ID matches expected
        expected_point_id = str(generate_qdrant_point_id(chunk.chunk_id))

        # Retrieve by ID
        point = store.client.retrieve(
            collection_name=store.collection_name,
            ids=[expected_point_id]
        )
        assert len(point) == 1
        assert point[0].id == expected_point_id

    def test_upsert_handles_empty_list(self, config, temp_cache_root):
        """Should handle empty chunks_with_vectors list gracefully."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        # Should not raise
        store.upsert([])

    def test_search_returns_results(self, config, temp_cache_root, sample_chunks):
        """Should return search results with chunk_id, score, and payload."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        # Upsert chunks
        chunks = sample_chunks[:3]
        vectors = [[0.1 * i] * 1024 for i in range(3)]
        chunks_with_vectors = list(zip(chunks, vectors))
        store.upsert(chunks_with_vectors)

        # Search
        query_vector = [0.15] * 1024
        results = store.search(query_vector, limit=2)

        assert len(results) <= 2
        for result in results:
            assert "chunk_id" in result
            assert "score" in result
            assert "payload" in result
            assert result["score"] >= 0.0

    def test_delete_removes_points(self, config, temp_cache_root, sample_chunks):
        """Should delete points by ID."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        # Upsert chunks
        chunk = sample_chunks[0]
        vector = [0.1] * 1024
        store.upsert([(chunk, vector)])

        # Verify exists
        point_id = str(generate_qdrant_point_id(chunk.chunk_id))
        points = store.client.retrieve(
            collection_name=store.collection_name,
            ids=[point_id]
        )
        assert len(points) == 1

        # Delete
        store.delete([point_id])

        # Verify deleted
        points = store.client.retrieve(
            collection_name=store.collection_name,
            ids=[point_id]
        )
        assert len(points) == 0


# ============================================================================
# BM25 STORE TESTS
# ============================================================================

class TestBM25Store:
    """Test BM25Store class."""

    def test_build_queries_active_non_dup_non_boilerplate(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should build index over only active, non-duplicate, non-boilerplate chunks."""
        # Insert chunks into database
        for chunk in sample_chunks:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json,
                    duplicate_of_chunk_id, boilerplate_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json),
                chunk.duplicate_of_chunk_id, chunk.boilerplate_flag
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Should have built index with only first 5 chunks (excluding dup and boilerplate)
        assert len(store.docmap) == 5
        assert store.bm25 is not None

    def test_build_orders_by_chunk_id(self, db_conn, config, temp_cache_root):
        """Should query chunks ordered by chunk_id for determinism."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        # Insert chunks in reverse order
        for i in [2, 0, 1]:
            chunk_id = generate_chunk_id(doc_id, i)
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk_id, doc_id, 'ckb_test', i, True, '[]',
                'paragraph', f'Text {i}', f'text {i}', 5, '{}'
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Docmap should be ordered by chunk_id (lexicographic)
        expected_order = [
            generate_chunk_id(doc_id, 0),
            generate_chunk_id(doc_id, 1),
            generate_chunk_id(doc_id, 2)
        ]
        assert store.docmap == expected_order

    def test_build_handles_file_path_storage(self, db_conn, config, temp_cache_root):
        """Should read text_norm from file if text_norm_path is set."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)
        chunk_id = generate_chunk_id(doc_id, 0)

        # Create text file
        text_file = Path(temp_cache_root) / "ckb_test" / "chunks" / f"{chunk_id}.txt"
        text_file.parent.mkdir(parents=True, exist_ok=True)
        text_file.write_text("this is file stored text", encoding="utf-8")

        # Insert chunk with text_norm_path
        db_conn.execute("""
            INSERT INTO chunk (
                chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                chunk_type, text_raw, text_norm, text_norm_path, token_estimate, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            chunk_id, doc_id, 'ckb_test', 0, True, '[]',
            'paragraph', 'Original text', None, str(text_file), 5, '{}'
        ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Should have read from file
        assert len(store.docmap) == 1

        # Query should work
        results = store.query("file stored", top_k=1)
        assert len(results) == 1
        assert results[0][0] == chunk_id

    def test_tokenize_whitespace_lowercase(self, config, temp_cache_root):
        """Should tokenize: lowercase + whitespace split + stopword filter + stemmer."""
        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)

        tokens = store._tokenize("This Is A Test Sentence")

        # "this", "is", "a" are stopwords → removed; "test" and "sentence" pass through
        # stemmer does not alter either word (no matching suffix rules)
        assert tokens == ["test", "sentence"]

    def test_persist_creates_files(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should persist index.bin and docmap.json files."""
        # Insert chunks
        for chunk in sample_chunks[:3]:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)
        store.persist()

        # Verify files exist
        assert store.index_path.exists()
        assert store.docmap_path.exists()

        # Verify docmap is valid JSON
        with open(store.docmap_path, 'r') as f:
            docmap = json.load(f)
        assert isinstance(docmap, list)
        assert len(docmap) == 3

    def test_load_restores_index(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should load BM25 index and docmap from files."""
        # Build and persist
        for chunk in sample_chunks[:3]:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        store1 = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store1.build(db_conn)
        store1.persist()

        # Load in new instance
        store2 = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store2.load()

        assert store2.bm25 is not None
        assert store2.docmap == store1.docmap

    def test_query_returns_ranked_results(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should return (chunk_id, score) tuples sorted by score descending."""
        # Insert chunks
        for chunk in sample_chunks[:5]:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Query for "chunk"
        results = store.query("chunk", top_k=3)

        assert len(results) <= 3
        # Verify result format
        for chunk_id, score in results:
            assert isinstance(chunk_id, str)
            assert isinstance(score, float)

        # Verify sorted by score descending
        if len(results) > 1:
            scores = [score for _, score in results]
            assert scores == sorted(scores, reverse=True)

    def test_query_respects_top_k(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should return at most top_k results."""
        for chunk in sample_chunks[:5]:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        results = store.query("chunk", top_k=2)
        assert len(results) <= 2

    def test_build_raises_on_no_chunks(self, db_conn, config, temp_cache_root):
        """Should raise BM25BuildError if no chunks to index."""
        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)

        with pytest.raises(BM25BuildError, match="No chunks to index"):
            store.build(db_conn)

    def test_persist_raises_if_not_built(self, config, temp_cache_root):
        """Should raise BM25BuildError if trying to persist before build."""
        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)

        with pytest.raises(BM25BuildError, match="not built, cannot persist"):
            store.persist()

    def test_load_raises_if_files_missing(self, config, temp_cache_root):
        """Should raise BM25BuildError if index files don't exist."""
        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)

        with pytest.raises(BM25BuildError, match="not found"):
            store.load()

    def test_query_raises_if_not_loaded(self, config, temp_cache_root):
        """Should raise BM25BuildError if querying before load/build."""
        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)

        with pytest.raises(BM25BuildError, match="not loaded"):
            store.query("test")


# ============================================================================
# INTEGRATION TEST
# ============================================================================

class TestCP05Integration:
    """Integration test for full CP-05 indexing flow."""

    def test_full_indexing_flow(self, db_conn, sample_chunks, config, temp_cache_root):
        """Acceptance check: Full flow from denormalization → embedding → Qdrant + BM25."""
        # Insert chunks into database
        for chunk in sample_chunks:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json,
                    duplicate_of_chunk_id, boilerplate_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json),
                chunk.duplicate_of_chunk_id, chunk.boilerplate_flag
            ))
        db_conn.commit()

        # Step 1: Metadata denormalization
        chunks = denormalize_metadata(db_conn, sample_chunks)

        # Verify metadata populated
        assert all("doc_quality_score" in c.metadata_json for c in chunks)

        # Step 2: Embedding (mock Ollama)
        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            # Should embed 5 chunks (skip dup and boilerplate)
            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1 * i] * 1024 for i in range(5)]
            }
            mock_client.post.return_value = mock_response

            chunks_with_vectors = embed_chunks(chunks, config.runtime)

        assert len(chunks_with_vectors) == 5

        # Step 3: Qdrant upsert
        qdrant_store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        qdrant_store.ensure_collection()
        qdrant_store.upsert(chunks_with_vectors)

        # Verify Qdrant
        query_vector = [0.15] * 1024
        results = qdrant_store.search(query_vector, limit=5)
        assert len(results) > 0

        # Verify 17-field payload
        payload = results[0]["payload"]
        assert "chunk_id" in payload
        assert "quality_score" in payload
        assert "url_final" in payload

        # Step 4: BM25 build
        bm25_store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        bm25_store.build(db_conn)
        bm25_store.persist()

        # Verify BM25
        bm25_results = bm25_store.query("chunk", top_k=5)
        assert len(bm25_results) > 0

        # Verify result format
        for chunk_id, score in bm25_results:
            assert isinstance(chunk_id, str)
            assert isinstance(score, float)

        # Step 5: Verify index files exist
        assert bm25_store.index_path.exists()
        assert bm25_store.docmap_path.exists()

        # Step 6: Verify docmap is valid JSON list
        with open(bm25_store.docmap_path, 'r') as f:
            docmap = json.load(f)
        assert isinstance(docmap, list)
        assert len(docmap) == 5

    def test_indexes_are_queryable(self, db_conn, sample_chunks, config, temp_cache_root):
        """Should be able to query both Qdrant and BM25 indexes."""
        # Setup
        for chunk in sample_chunks[:5]:  # Use only non-dup, non-boilerplate
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        chunks = denormalize_metadata(db_conn, sample_chunks[:5])

        # Mock embedding
        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client
            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1 * i] * 1024 for i in range(5)]
            }
            mock_client.post.return_value = mock_response
            chunks_with_vectors = embed_chunks(chunks, config.runtime)

        # Index
        qdrant_store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        qdrant_store.ensure_collection()
        qdrant_store.upsert(chunks_with_vectors)

        bm25_store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        bm25_store.build(db_conn)

        # Query Qdrant
        query_vector = [0.2] * 1024
        dense_results = qdrant_store.search(query_vector, limit=3)
        assert len(dense_results) > 0

        # Query BM25
        lexical_results = bm25_store.query("chunk number", top_k=3)
        assert len(lexical_results) > 0

        # Verify both return chunk_ids
        assert all("chunk_id" in r for r in dense_results)
        assert all(isinstance(chunk_id, str) for chunk_id, _ in lexical_results)


# ============================================================================
# REAL OLLAMA INTEGRATION TESTS (HIGH PRIORITY)
# ============================================================================

class TestOllamaIntegration:
    """Real Ollama integration tests (conditional on Ollama running)."""

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_real_ollama_embedding(self, config):
        """Should successfully call real Ollama API and get embeddings."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="Machine learning is a subset of artificial intelligence.",
                text_norm="machine learning is a subset of artificial intelligence.",
                token_estimate=10
            ),
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 1),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=1,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=1,
                element_index_end=1,
                start_offset=None,
                end_offset=None,
                text_raw="Deep learning uses neural networks with multiple layers.",
                text_norm="deep learning uses neural networks with multiple layers.",
                token_estimate=10
            )
        ]

        # Call real Ollama
        result = embed_chunks(chunks, config.runtime)

        # Verify we got embeddings
        assert len(result) == 2
        assert len(result[0][1]) == 1024
        assert len(result[1][1]) == 1024

        # Verify embeddings are not all zeros (real model output)
        assert any(v != 0.0 for v in result[0][1])
        assert any(v != 0.0 for v in result[1][1])

        # Verify embeddings are different (not identical)
        assert result[0][1] != result[1][1]

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_real_ollama_handles_unicode(self, config):
        """Should handle Unicode and special characters correctly."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="Testing émojis 🚀 and spëcial çharacters: α β γ δ 中文 日本語",
                text_norm="testing émojis 🚀 and spëcial çharacters: α β γ δ 中文 日本語",
                token_estimate=20
            )
        ]

        # Should not crash
        result = embed_chunks(chunks, config.runtime)

        assert len(result) == 1
        assert len(result[0][1]) == 1024
        assert any(v != 0.0 for v in result[0][1])


# ============================================================================
# SEARCH QUALITY VALIDATION TESTS (HIGH PRIORITY)
# ============================================================================

class TestSearchQuality:
    """Test search quality and ranking correctness."""

    def test_qdrant_similar_text_scores_higher(self, config, temp_cache_root):
        """Should return higher scores for semantically similar text."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        # Create chunks with varying semantic similarity
        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="machine learning and artificial intelligence",
                text_norm="machine learning and artificial intelligence",
                token_estimate=5
            ),
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 1),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=1,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=1,
                element_index_end=1,
                start_offset=None,
                end_offset=None,
                text_raw="cooking recipes and baking tips",
                text_norm="cooking recipes and baking tips",
                token_estimate=5
            ),
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 2),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=2,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=2,
                element_index_end=2,
                start_offset=None,
                end_offset=None,
                text_raw="neural networks and deep learning algorithms",
                text_norm="neural networks and deep learning algorithms",
                token_estimate=5
            )
        ]

        # Use deterministic fake embeddings that simulate semantic similarity
        # Chunk 0 and 2 are similar (ML-related), chunk 1 is different (cooking)
        vectors = [
            [0.8] * 512 + [0.2] * 512,  # ML-related pattern
            [0.1] * 512 + [0.9] * 512,  # Cooking-related pattern
            [0.75] * 512 + [0.25] * 512,  # ML-related pattern (similar to 0)
        ]

        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()
        store.upsert(list(zip(chunks, vectors)))

        # Query with ML-related pattern
        query_vector = [0.8] * 512 + [0.2] * 512
        results = store.search(query_vector, limit=3)

        # Results should be sorted by score descending
        assert len(results) == 3
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

        # Chunk 0 should rank highest (identical pattern)
        assert results[0]["chunk_id"] == chunks[0].chunk_id

        # Chunk 2 should rank higher than chunk 1 (more similar)
        chunk_ids = [r["chunk_id"] for r in results]
        idx_2 = chunk_ids.index(chunks[2].chunk_id)
        idx_1 = chunk_ids.index(chunks[1].chunk_id)
        assert idx_2 < idx_1

    def test_bm25_exact_match_scores_highest(self, db_conn, config, temp_cache_root):
        """Should rank exact keyword matches higher in BM25."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunks_data = [
            ("quantum computing breakthrough", "chk_0"),
            ("machine learning quantum algorithms", "chk_1"),
            ("quantum physics research", "chk_2"),
            ("distributed computing systems", "chk_3"),
        ]

        for i, (text, _) in enumerate(chunks_data):
            chunk_id = generate_chunk_id(doc_id, i)
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk_id, doc_id, 'ckb_test', i, True, '[]',
                'paragraph', text, text, 5, '{}'
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Query for "quantum computing"
        results = store.query("quantum computing", top_k=4)

        assert len(results) > 0

        # Chunk 0 ("quantum computing breakthrough") should rank highest
        # because it contains both query terms
        assert results[0][0] == generate_chunk_id(doc_id, 0)

        # Verify scores are descending
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_bm25_ranking_is_deterministic(self, db_conn, config, temp_cache_root):
        """Should return identical rankings for same query across multiple calls."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        for i in range(10):
            chunk_id = generate_chunk_id(doc_id, i)
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk_id, doc_id, 'ckb_test', i, True, '[]',
                'paragraph', f'text about machine learning topic {i}',
                f'text about machine learning topic {i}', 10, '{}'
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Run same query 3 times
        results_1 = store.query("machine learning", top_k=5)
        results_2 = store.query("machine learning", top_k=5)
        results_3 = store.query("machine learning", top_k=5)

        # Results should be identical
        assert results_1 == results_2 == results_3


# ============================================================================
# PLAN.MD ACCEPTANCE CRITERIA TESTS (HIGH PRIORITY)
# ============================================================================

class TestPlanAcceptanceCriteria:
    """Validate plan.md CP-05 acceptance criteria explicitly."""

    def test_qdrant_point_count_matches_active_non_dup_chunks(
        self, db_conn, sample_chunks, config, temp_cache_root
    ):
        """Point count should match active non-duplicate non-boilerplate chunks."""
        # Insert chunks
        for chunk in sample_chunks:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json,
                    duplicate_of_chunk_id, boilerplate_flag
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json),
                chunk.duplicate_of_chunk_id, chunk.boilerplate_flag
            ))
        db_conn.commit()

        chunks = denormalize_metadata(db_conn, sample_chunks)

        # Mock embedding (5 active non-dup non-boilerplate chunks)
        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client
            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1 * i] * 1024 for i in range(5)]
            }
            mock_client.post.return_value = mock_response
            chunks_with_vectors = embed_chunks(chunks, config.runtime)

        # Upsert to Qdrant
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()
        store.upsert(chunks_with_vectors)

        # Verify point count
        collection_info = store.client.get_collection(store.collection_name)
        point_count = collection_info.points_count

        # Should have exactly 5 points (sample_chunks has 7 total, but 1 dup + 1 boilerplate)
        assert point_count == 5

    def test_qdrant_collection_has_correct_dimension(self, config, temp_cache_root):
        """Qdrant collection should have dim=1024 per plan.md."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        collection_info = store.client.get_collection(store.collection_name)
        assert collection_info.config.params.vectors.size == 1024

    def test_metadata_contains_all_required_fields(self, db_conn, sample_chunks):
        """chunk.metadata_json should contain all 10 required fields per plan.md."""
        chunks = denormalize_metadata(db_conn, sample_chunks[:1])

        meta = chunks[0].metadata_json

        # All 10 fields from plan.md
        required_fields = {
            "source_id", "doc_quality_score", "doc_quality_tier", "token_estimate",
            "doc_version", "url_final", "title", "doc_type", "language", "published_at"
        }

        assert required_fields.issubset(set(meta.keys()))

    def test_bm25_docmap_is_valid_json_list(self, db_conn, sample_chunks, config, temp_cache_root):
        """BM25 docmap should be valid JSON list per plan.md."""
        for chunk in sample_chunks[:3]:
            db_conn.execute("""
                INSERT INTO chunk (
                    chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                    chunk_type, text_raw, text_norm, token_estimate, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                chunk.chunk_id, chunk.doc_id, chunk.ckb_id, chunk.chunk_index,
                chunk.active, json.dumps(chunk.heading_path), chunk.chunk_type,
                chunk.text_raw, chunk.text_norm, chunk.token_estimate,
                json.dumps(chunk.metadata_json)
            ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)
        store.persist()

        # Load docmap
        with open(store.docmap_path, 'r') as f:
            docmap = json.load(f)

        assert isinstance(docmap, list)
        assert len(docmap) == 3
        assert all(isinstance(chunk_id, str) for chunk_id in docmap)


# ============================================================================
# EDGE CASES AND ROBUSTNESS TESTS (HIGH PRIORITY)
# ============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_denormalize_handles_null_metadata_fields(self, db_conn):
        """Should handle NULL/None values in doc metadata gracefully."""
        # Create source and doc with NULL fields
        source_id = generate_source_id("https://example.com/doc_null")
        db_conn.execute("""
            INSERT INTO source (
                source_id, ingest_run_id, ckb_id, url_original, canonical_url,
                domain, status, content_hash, url_final
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            source_id, 'run_001', 'ckb_test',
            'https://example.com/doc_null', 'https://example.com/doc_null',
            'example.com', 'done', 'c' * 64, 'https://example.com/doc_null'
        ))

        doc_id = generate_doc_id(source_id, 1)
        db_conn.execute("""
            INSERT INTO doc (
                doc_id, source_id, ckb_id, version, active, language,
                doc_type, parser_used, ocr_used, quality_tier, quality_score,
                quality_signals_json, title, published_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            doc_id, source_id, 'ckb_test', 1, True, None,  # NULL language
            None, 'unstructured', False, 'OK', 0.85,  # NULL doc_type
            '{}', None, None  # NULL title, published_at
        ))
        db_conn.commit()

        chunk = ChunkRecord(
            chunk_id=generate_chunk_id(doc_id, 0),
            doc_id=doc_id,
            ckb_id="ckb_test",
            chunk_index=0,
            active=True,
            heading_path=[],
            chunk_type="paragraph",
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=None,
            end_offset=None,
            text_raw="Test",
            text_norm="test",
            token_estimate=1,
            metadata_json={}
        )

        result = denormalize_metadata(db_conn, [chunk])

        # Should not crash, should handle None values
        assert result[0].metadata_json["language"] is None
        assert result[0].metadata_json["doc_type"] is None
        assert result[0].metadata_json["title"] is None
        assert result[0].metadata_json["published_at"] is None

    def test_embed_chunks_handles_special_characters(self, config):
        """Should handle special characters and Unicode without crashing."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw="Test with émojis 😀🎉 and symbols: ©®™ • § ¶ † ‡",
                text_norm="test with émojis 😀🎉 and symbols: ©®™ • § ¶ † ‡",
                token_estimate=15
            )
        ]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            mock_response = Mock()
            mock_response.json.return_value = {
                "embeddings": [[0.1] * 1024]
            }
            mock_client.post.return_value = mock_response

            # Should not crash
            result = embed_chunks(chunks, config.runtime)
            assert len(result) == 1

    def test_embed_chunks_handles_very_long_text(self, config):
        """Should handle very long text (> 10k chars) without truncation issues."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        # Create a very long chunk (15k chars)
        long_text = "word " * 3000  # ~15k chars

        chunks = [
            ChunkRecord(
                chunk_id=generate_chunk_id(doc_id, 0),
                doc_id=doc_id,
                ckb_id="ckb_test",
                chunk_index=0,
                active=True,
                heading_path=[],
                chunk_type="paragraph",
                page=None,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw=long_text,
                text_norm=long_text.lower(),
                token_estimate=3000
            )
        ]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            def check_payload(url, json):
                # Verify full text is sent
                assert len(json["input"][0]) == len(long_text.lower())
                mock_response = Mock()
                mock_response.json.return_value = {
                    "embeddings": [[0.1] * 1024]
                }
                return mock_response

            mock_client.post.side_effect = check_payload

            result = embed_chunks(chunks, config.runtime)
            assert len(result) == 1

    def test_embed_chunks_raises_on_malformed_response(self, config, sample_chunks):
        """Should raise EmbedError on malformed Ollama response."""
        chunks = sample_chunks[:1]

        with patch('httpx.Client') as mock_client_class:
            mock_client = MagicMock()
            mock_client_class.return_value.__enter__.return_value = mock_client

            # Malformed response (missing "embeddings" key)
            mock_response = Mock()
            mock_response.json.return_value = {
                "error": "Model not found"
            }
            mock_client.post.return_value = mock_response

            with pytest.raises(EmbedError):
                embed_chunks(chunks, config.runtime)

    def test_qdrant_upsert_handles_empty_metadata(self, config, temp_cache_root):
        """Should handle chunks with empty metadata_json gracefully."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        chunk = ChunkRecord(
            chunk_id=generate_chunk_id(doc_id, 0),
            doc_id=doc_id,
            ckb_id="ckb_test",
            chunk_index=0,
            active=True,
            heading_path=[],
            chunk_type="paragraph",
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=None,
            end_offset=None,
            text_raw="Test",
            text_norm="test",
            token_estimate=1,
            metadata_json={}  # Empty metadata
        )

        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        vector = [0.1] * 1024
        # Should not crash
        store.upsert([(chunk, vector)])

        results = store.search(vector, limit=1)
        assert len(results) == 1

        # Payload should have None/null for missing metadata fields
        payload = results[0]["payload"]
        assert payload["chunk_id"] == chunk.chunk_id
        # Missing metadata fields should be None or absent
        assert payload.get("quality_score") is None or "quality_score" not in payload

    def test_bm25_handles_whitespace_only_queries(self, db_conn, config, temp_cache_root):
        """Should handle whitespace-only or empty queries gracefully."""
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)

        db_conn.execute("""
            INSERT INTO chunk (
                chunk_id, doc_id, ckb_id, chunk_index, active, heading_path_json,
                chunk_type, text_raw, text_norm, token_estimate, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            generate_chunk_id(doc_id, 0), doc_id, 'ckb_test', 0, True, '[]',
            'paragraph', 'test content', 'test content', 5, '{}'
        ))
        db_conn.commit()

        store = BM25Store("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.build(db_conn)

        # Whitespace-only query
        results = store.query("   ", top_k=5)
        # Should return empty or all results with low scores
        assert isinstance(results, list)

        # Empty query
        results = store.query("", top_k=5)
        assert isinstance(results, list)


# ============================================================================
# RESOURCE CLEANUP TESTS (MEDIUM PRIORITY)
# ============================================================================

class TestResourceCleanup:
    """Test proper resource cleanup and lifecycle management."""

    def test_qdrant_client_can_be_closed(self, config, temp_cache_root):
        """Should be able to close Qdrant client without errors."""
        store = QdrantStore("ckb_test", config.runtime, cache_root=temp_cache_root)
        store.ensure_collection()

        # Close client
        store.client.close()

        # Should not raise

    def test_multiple_qdrant_instances_isolated(self, config, tmp_path):
        """Multiple QdrantStore instances with different cache_roots should be isolated."""
        cache_root_1 = str(tmp_path / "cache1")
        cache_root_2 = str(tmp_path / "cache2")
        Path(cache_root_1).mkdir()
        Path(cache_root_2).mkdir()

        store1 = QdrantStore("ckb_test1", config.runtime, cache_root=cache_root_1)
        store2 = QdrantStore("ckb_test2", config.runtime, cache_root=cache_root_2)

        store1.ensure_collection()
        store2.ensure_collection()

        # Upsert to store1
        source_id = generate_source_id("https://example.com/doc1")
        doc_id = generate_doc_id(source_id, 1)
        chunk = ChunkRecord(
            chunk_id=generate_chunk_id(doc_id, 0),
            doc_id=doc_id,
            ckb_id="ckb_test1",
            chunk_index=0,
            active=True,
            heading_path=[],
            chunk_type="paragraph",
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=None,
            end_offset=None,
            text_raw="Test",
            text_norm="test",
            token_estimate=1
        )
        vector = [0.1] * 1024
        store1.upsert([(chunk, vector)])

        # store1 should have 1 point
        collection_info_1 = store1.client.get_collection(store1.collection_name)
        assert collection_info_1.points_count == 1

        # store2 should have 0 points
        collection_info_2 = store2.client.get_collection(store2.collection_name)
        assert collection_info_2.points_count == 0

        # Cleanup
        store1.client.close()
        store2.client.close()
