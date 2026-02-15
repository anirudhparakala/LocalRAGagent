"""Focused test to debug Ollama embedding 500 errors.

This test isolates the embedding step to pinpoint the root cause of 500 errors.
"""

import httpx
import pytest

from rag.index.embedder import embed_chunks, EmbedError
from rag.models.chunk import ChunkRecord


def test_ollama_direct_api_call():
    """Test direct Ollama API call with simple text."""
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                "http://localhost:11434/api/embeddings",
                json={
                    "model": "snowflake-arctic-embed2:568m",
                    "prompt": "This is a simple test sentence.",
                }
            )
            response.raise_for_status()
            data = response.json()

            assert "embedding" in data, "No embedding field in response"
            embedding = data["embedding"]
            assert isinstance(embedding, list), "Embedding should be a list"
            assert len(embedding) > 0, "Embedding should not be empty"

            print(f"✓ Direct API call works, embedding dim: {len(embedding)}")
    except httpx.HTTPError as e:
        pytest.fail(f"Direct API call failed: {e}")


def test_ollama_with_short_chunk():
    """Test embed_chunks with a very short chunk."""
    chunk = ChunkRecord(
        chunk_id="chk_test_001",
        ckb_id="ckb_test",
        doc_id="doc_test_001",
        chunk_index=0,
        active=True,
        heading_path=["Test Heading"],
        chunk_type="paragraph",
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=0,
        end_offset=17,
        text_raw="Short test text.",
        text_norm="Short test text.",
        token_estimate=4,
        metadata_json={}
    )

    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m"},
        "concurrency": {"embed_batch_size": 32},
        "dedup": {"skip_embed_duplicates": True},
        "boilerplate": {"exclude_from_index": True}
    }

    try:
        result = embed_chunks([chunk], config)
        assert len(result) == 1, f"Expected 1 result, got {len(result)}"
        chunk_result, vector = result[0]
        assert chunk_result.chunk_id == chunk.chunk_id
        assert isinstance(vector, list)
        assert len(vector) > 0
        print(f"✓ Short chunk embedded successfully, dim: {len(vector)}")
    except EmbedError as e:
        pytest.fail(f"Short chunk embedding failed: {e}")


def test_ollama_with_medium_chunk():
    """Test embed_chunks with a medium-length chunk (~500 chars)."""
    # Realistic paragraph from HTML content
    text = """Herman Melville's 'Moby-Dick' is widely considered to be one of the
    greatest American novels ever written. Published in 1851, the novel tells the story
    of Captain Ahab's obsessive quest to hunt down the white whale that had previously
    destroyed his ship and severed his leg. The novel explores themes of obsession,
    revenge, and the relationship between humanity and nature. Melville's prose is dense
    and filled with symbolic meaning, making the novel a challenging but rewarding read."""

    chunk = ChunkRecord(
        chunk_id="chk_test_002",
        ckb_id="ckb_test",
        doc_id="doc_test_001",
        chunk_index=1,
        active=True,
        heading_path=["Test Heading"],
        chunk_type="paragraph",
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=0,
        end_offset=len(text),
        text_raw=text,
        text_norm=text,
        token_estimate=len(text.split()),
        metadata_json={}
    )

    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m"},
        "concurrency": {"embed_batch_size": 32},
        "dedup": {"skip_embed_duplicates": True},
        "boilerplate": {"exclude_from_index": True}
    }

    try:
        result = embed_chunks([chunk], config)
        assert len(result) == 1, f"Expected 1 result, got {len(result)}"
        chunk_result, vector = result[0]
        assert chunk_result.chunk_id == chunk.chunk_id
        assert isinstance(vector, list)
        assert len(vector) > 0
        print(f"✓ Medium chunk embedded successfully, text len: {len(text)}, dim: {len(vector)}")
    except EmbedError as e:
        pytest.fail(f"Medium chunk embedding failed: {e}")


def test_ollama_with_large_chunk():
    """Test embed_chunks with a large chunk (~2000 chars)."""
    # Generate a larger realistic text
    text = """Herman Melville's 'Moby-Dick' is widely considered to be one of the
    greatest American novels ever written. Published in 1851, the novel tells the story
    of Captain Ahab's obsessive quest to hunt down the white whale that had previously
    destroyed his ship and severed his leg. The novel explores themes of obsession,
    revenge, and the relationship between humanity and nature. Melville's prose is dense
    and filled with symbolic meaning, making the novel a challenging but rewarding read.

    The narrative structure is complex, with the story being told by Ishmael, a sailor
    who joins the crew of the Pequod. Throughout the voyage, the reader is introduced to
    a diverse cast of characters, each with their own motivations and backgrounds. The
    novel is also notable for its detailed descriptions of whaling practices and the
    maritime world of the 19th century.

    One of the most striking aspects of 'Moby-Dick' is its use of symbolism. The white
    whale itself can be interpreted in multiple ways - as a force of nature, as divine
    retribution, or as a symbol of the unknowable. This ambiguity has led to countless
    interpretations and analyses over the years. The novel's exploration of man's
    relationship with the natural world remains relevant today, particularly in
    discussions about environmental conservation and humanity's impact on ecosystems.

    Despite its current reputation as a masterpiece, 'Moby-Dick' was not initially
    well-received by critics or the public. It was only in the 20th century that the
    novel began to receive widespread acclaim and recognition as a foundational work of
    American literature. Today, it is studied in universities worldwide and continues to
    influence writers and artists across various mediums."""

    chunk = ChunkRecord(
        chunk_id="chk_test_003",
        ckb_id="ckb_test",
        doc_id="doc_test_001",
        chunk_index=2,
        active=True,
        heading_path=["Test Heading"],
        chunk_type="paragraph",
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=0,
        end_offset=len(text),
        text_raw=text,
        text_norm=text,
        token_estimate=len(text.split()),
        metadata_json={}
    )

    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m"},
        "concurrency": {"embed_batch_size": 32},
        "dedup": {"skip_embed_duplicates": True},
        "boilerplate": {"exclude_from_index": True}
    }

    try:
        result = embed_chunks([chunk], config)
        assert len(result) == 1, f"Expected 1 result, got {len(result)}"
        chunk_result, vector = result[0]
        assert chunk_result.chunk_id == chunk.chunk_id
        assert isinstance(vector, list)
        assert len(vector) > 0
        print(f"✓ Large chunk embedded successfully, text len: {len(text)}, dim: {len(vector)}")
    except EmbedError as e:
        pytest.fail(f"Large chunk embedding failed: {e}")


def test_ollama_with_multiple_chunks_sequential():
    """Test embed_chunks with multiple chunks to check if it's a rate issue."""
    chunks = []
    for i in range(3):
        text = f"This is test chunk number {i}. It contains some simple text for embedding."
        chunk = ChunkRecord(
            chunk_id=f"chk_test_{i:03d}",
            ckb_id="ckb_test",
            doc_id="doc_test_001",
            chunk_index=i,
            active=True,
            heading_path=["Test Heading"],
            chunk_type="paragraph",
            page=None,
            element_index_start=i,
            element_index_end=i,
            start_offset=0,
            end_offset=len(text),
            text_raw=text,
            text_norm=text,
            token_estimate=len(text.split()),
            metadata_json={}
        )
        chunks.append(chunk)

    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m"},
        "concurrency": {"embed_batch_size": 32},
        "dedup": {"skip_embed_duplicates": True},
        "boilerplate": {"exclude_from_index": True}
    }

    try:
        result = embed_chunks(chunks, config)
        assert len(result) == 3, f"Expected 3 results, got {len(result)}"

        for i, (chunk_result, vector) in enumerate(result):
            assert chunk_result.chunk_id == f"chk_test_{i:03d}"
            assert isinstance(vector, list)
            assert len(vector) > 0

        print(f"✓ Multiple chunks embedded successfully, count: {len(result)}")
    except EmbedError as e:
        pytest.fail(f"Multiple chunk embedding failed: {e}")


def test_ollama_skip_filters():
    """Test that chunks are properly filtered (duplicates, boilerplate, empty)."""
    chunks = [
        # Normal chunk - should be embedded
        ChunkRecord(
            chunk_id="chk_test_001",
            ckb_id="ckb_test",
            doc_id="doc_test_001",
            chunk_index=0,
            active=True,
            heading_path=["Test"],
            chunk_type="paragraph",
            page=None,
            element_index_start=0,
            element_index_end=0,
            start_offset=0,
            end_offset=18,
            text_raw="Normal chunk text.",
            text_norm="Normal chunk text.",
            token_estimate=3,
            metadata_json={},
            duplicate_of_chunk_id=None,
            boilerplate_flag=False
        ),
        # Duplicate - should be skipped
        ChunkRecord(
            chunk_id="chk_test_002",
            ckb_id="ckb_test",
            doc_id="doc_test_001",
            chunk_index=1,
            active=True,
            heading_path=["Test"],
            chunk_type="paragraph",
            page=None,
            element_index_start=1,
            element_index_end=1,
            start_offset=0,
            end_offset=16,
            text_raw="Duplicate chunk.",
            text_norm="Duplicate chunk.",
            token_estimate=2,
            metadata_json={},
            duplicate_of_chunk_id="chk_test_001",
            boilerplate_flag=False
        ),
        # Boilerplate - should be skipped
        ChunkRecord(
            chunk_id="chk_test_003",
            ckb_id="ckb_test",
            doc_id="doc_test_001",
            chunk_index=2,
            active=True,
            heading_path=["Test"],
            chunk_type="paragraph",
            page=None,
            element_index_start=2,
            element_index_end=2,
            start_offset=0,
            end_offset=19,
            text_raw="Boilerplate chunk.",
            text_norm="Boilerplate chunk.",
            token_estimate=2,
            metadata_json={},
            duplicate_of_chunk_id=None,
            boilerplate_flag=True
        ),
        # Empty - should be skipped
        ChunkRecord(
            chunk_id="chk_test_004",
            ckb_id="ckb_test",
            doc_id="doc_test_001",
            chunk_index=3,
            active=True,
            heading_path=["Test"],
            chunk_type="paragraph",
            page=None,
            element_index_start=3,
            element_index_end=3,
            start_offset=0,
            end_offset=0,
            text_raw="",
            text_norm="",
            token_estimate=0,
            metadata_json={},
            duplicate_of_chunk_id=None,
            boilerplate_flag=False
        ),
    ]

    config = {
        "embedding": {"model_id": "snowflake-arctic-embed2:568m"},
        "concurrency": {"embed_batch_size": 32},
        "dedup": {"skip_embed_duplicates": True},
        "boilerplate": {"exclude_from_index": True}
    }

    result = embed_chunks(chunks, config)

    # Only the first chunk should be embedded
    assert len(result) == 1, f"Expected 1 result (after filtering), got {len(result)}"
    assert result[0][0].chunk_id == "chk_test_001"
    print(f"✓ Filtering works correctly, embedded 1 of 4 chunks")


if __name__ == "__main__":
    print("\n=== Ollama Embedding Debug Tests ===\n")

    # Run tests in order
    print("1. Testing direct API call...")
    test_ollama_direct_api_call()

    print("\n2. Testing short chunk...")
    test_ollama_with_short_chunk()

    print("\n3. Testing medium chunk...")
    test_ollama_with_medium_chunk()

    print("\n4. Testing large chunk...")
    test_ollama_with_large_chunk()

    print("\n5. Testing multiple chunks...")
    test_ollama_with_multiple_chunks_sequential()

    print("\n6. Testing skip filters...")
    test_ollama_skip_filters()

    print("\n=== All tests passed! ===")
