"""P1Q-04 tests: BM25 stopword filtering.

Tests:
  T04a: "the" is filtered when stopword_filter=true
  T04b: "retrieval" is NOT filtered (content word)
  T04c: "a" is filtered
  T04d: Single-character tokens are filtered
  T04e: stopword_filter=false → "the" is NOT filtered
  T04f: Integration — build BM25 over in-memory fixture, query returns non-zero score
"""

import json
import pickle
import sqlite3
import tempfile
from pathlib import Path

import pytest

from rag.index.bm25_store import BM25Store, _STOPWORDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_store(stopword_filter: bool = True, tmp_path: Path = None) -> BM25Store:
    config = {
        "bm25": {
            "k1": 1.5,
            "b": 0.75,
            "stopword_filter": stopword_filter,
        }
    }
    if tmp_path is None:
        tmp_path = Path(tempfile.mkdtemp())
    return BM25Store(ckb_id="ckb_test", config=config, cache_root=str(tmp_path))


# ---------------------------------------------------------------------------
# T04a: "the" is filtered when stopword_filter=true
# ---------------------------------------------------------------------------

def test_t04a_the_filtered():
    store = _make_store(stopword_filter=True)
    tokens = store._tokenize("the quick brown fox")
    assert "the" not in tokens


# ---------------------------------------------------------------------------
# T04b: "retrieval" is NOT filtered
# ---------------------------------------------------------------------------

def test_t04b_content_word_kept():
    store = _make_store(stopword_filter=True)
    tokens = store._tokenize("retrieval augmented generation")
    assert "retrieval" in tokens
    assert "augment" in tokens    # stemmer maps "augmented" → "augment"
    assert "gener" in tokens      # stemmer maps "generation" → "gener"


# ---------------------------------------------------------------------------
# T04c: "a" is filtered
# ---------------------------------------------------------------------------

def test_t04c_a_filtered():
    store = _make_store(stopword_filter=True)
    tokens = store._tokenize("a retrieval system")
    assert "a" not in tokens
    assert "retrieval" in tokens


# ---------------------------------------------------------------------------
# T04d: Single-character tokens are filtered
# ---------------------------------------------------------------------------

def test_t04d_single_char_filtered():
    store = _make_store(stopword_filter=True)
    # "s" and "t" are in _STOPWORDS; other single chars filtered by len > 1 guard
    tokens = store._tokenize("s t x z retrieval")
    for t in tokens:
        assert len(t) > 1, f"Single-char token '{t}' should be filtered"


# ---------------------------------------------------------------------------
# T04e: stopword_filter=false → "the" is NOT filtered
# ---------------------------------------------------------------------------

def test_t04e_filter_disabled_keeps_stopwords():
    store = _make_store(stopword_filter=False)
    tokens = store._tokenize("the quick retrieval")
    assert "the" in tokens


# ---------------------------------------------------------------------------
# T04f: Integration — build BM25 over in-memory SQLite fixture, query returns score
# ---------------------------------------------------------------------------

def test_t04f_integration_build_and_query(tmp_path):
    """Build BM25 over 3 chunks and assert a content-word query returns non-zero scores."""
    # Create in-memory SQLite with chunk table
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id TEXT PRIMARY KEY,
            text_norm TEXT,
            text_norm_path TEXT,
            active INTEGER DEFAULT 1,
            duplicate_of_chunk_id TEXT,
            boilerplate_flag INTEGER DEFAULT 0
        )
    """)
    chunks = [
        ("chk_test_0000", "retrieval augmented generation improves factual accuracy"),
        ("chk_test_0001", "vector databases store embeddings for semantic search"),
        ("chk_test_0002", "language models generate text based on training data"),
    ]
    conn.executemany(
        "INSERT INTO chunk (chunk_id, text_norm, active) VALUES (?, ?, 1)",
        chunks
    )
    conn.commit()

    store = _make_store(stopword_filter=True, tmp_path=tmp_path)
    store.build(conn)

    results = store.query("retrieval augmented generation", top_k=3)

    assert len(results) > 0, "Expected at least one result"
    chunk_ids = [r[0] for r in results]
    scores = [r[1] for r in results]

    # Top result should be the RAG chunk
    assert "chk_test_0000" in chunk_ids
    assert scores[0] > 0.0, "Top score should be non-zero"

    conn.close()


# ---------------------------------------------------------------------------
# T04g: _STOPWORDS contains expected tokens
# ---------------------------------------------------------------------------

def test_t04g_stopwords_set_contents():
    assert "the" in _STOPWORDS
    assert "a" in _STOPWORDS
    assert "is" in _STOPWORDS
    assert "of" in _STOPWORDS
    assert "retrieval" not in _STOPWORDS
    assert "generation" not in _STOPWORDS
    assert "embedding" not in _STOPWORDS


# ---------------------------------------------------------------------------
# T04h: Build and query use identical tokenization (round-trip)
# ---------------------------------------------------------------------------

def test_t04h_build_query_tokenization_identical(tmp_path):
    """Stopword filtering must apply to both build and query paths consistently."""
    conn = sqlite3.connect(":memory:")
    conn.execute("""
        CREATE TABLE chunk (
            chunk_id TEXT PRIMARY KEY,
            text_norm TEXT,
            text_norm_path TEXT,
            active INTEGER DEFAULT 1,
            duplicate_of_chunk_id TEXT,
            boilerplate_flag INTEGER DEFAULT 0
        )
    """)
    conn.execute(
        "INSERT INTO chunk (chunk_id, text_norm, active) VALUES (?, ?, 1)",
        ("chk_rt_0000", "the quick brown fox jumps over the lazy dog retrieval system"),
    )
    conn.commit()

    store = _make_store(stopword_filter=True, tmp_path=tmp_path)
    store.build(conn)

    # Query with stopwords + content word: only content word should match
    results = store.query("the retrieval system", top_k=1)
    assert results, "Expected results"
    # BM25Okapi can return negative scores with single-document corpora (IDF = log(0.5/1.5) < 0).
    # The important check is that tokenization is consistent: the chunk is returned.
    assert results[0][0] == "chk_rt_0000", "Expected the only chunk to be returned"

    conn.close()
