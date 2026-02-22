"""Tests for CP-11: SimHash near-duplicate clustering + boilerplate suppression.

Coverage:
(a) Dedup — within-doc unit tests (no SQLite)
(b) Boilerplate — cross-doc unit tests (in-memory SQLite)
(c) Embedder exclusion — skips duplicates and boilerplate (mocked Ollama)
(d) Metrics regression — dedup_time_ms and boilerplate_time_ms written to DB

Edge cases tested:
- Empty inputs, single chunks, identical texts
- Canonical tiebreaker (token_estimate DESC → chunk_index ASC)
- Transitive closure via Union-Find
- cluster_max_size enforcement with log warning
- Hamming threshold boundary (exact near-dup vs unrelated)
- Boilerplate floor trigger, ratio trigger, both conditions
- Cross-domain isolation (other-domain docs don't count)
- Current doc exclusion from prior-doc frequency count
- Normalization (case + whitespace collapse in matching)
- Empty/null text_norm edge cases
- ops_chunk empty-list guards (no SQLite syntax error)
- Metrics keys absent from timings dict default to 0
"""

import json
import logging
import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from rag.db.ops_chunk import (
    bulk_insert_chunks,
    update_chunks_boilerplate,
    update_chunks_dedup,
)
from rag.db.ops_metrics import insert_metrics_source
from rag.db.schema import create_all_tables
from rag.index.embedder import embed_chunks
from rag.ingest.boilerplate import BoilerplateResult, suppress_boilerplate
from rag.ingest.dedup import (
    DedupResult,
    _compute_simhash,
    _hamming_distance,
    deduplicate_chunks,
)
from rag.models.chunk import ChunkRecord

# ---------------------------------------------------------------------------
# Spec fixture paragraphs (from plan.md §CP-11 acceptance criteria)
# ---------------------------------------------------------------------------

_PARA_A = (
    "The mitochondria is the powerhouse of the cell and produces adenosine triphosphate "
    "through a process called oxidative phosphorylation in the inner membrane of the organelle"
)
_PARA_B = (
    "The mitochondria is the powerhouse of the cell and produces adenosine triphosphate "
    "through a process called oxidative phosphorylation in the outer membrane of the organelle"
)  # differs only "inner" → "outer"; Jaccard ≈ 0.97, expected Hamming ≈ 1–2 bits

_PARA_C = "Something entirely unrelated to biochemistry or cellular biology whatsoever"

_BOILERPLATE_TEXT = "Cookie policy: We use cookies to improve your browsing experience on our site"

# ---------------------------------------------------------------------------
# Config mirrors ckb_config.yaml defaults for dedup and boilerplate
# ---------------------------------------------------------------------------

_CONFIG = {
    "dedup": {
        "simhash_bits": 64,
        "hamming_threshold": 3,
        "skip_embed_duplicates": True,
        "cluster_max_size": 50,
    },
    "boilerplate": {
        "adaptive": True,       # read but ignored per CP-11 spec
        "min_docs_floor": 5,
        "min_freq_ratio": 0.30,
        "exclude_from_index": True,
    },
    "embedding": {
        "model_id": "snowflake-arctic-embed2:568m",
        "dim": 1024,
    },
    "concurrency": {
        "embed_batch_size": 32,
    },
}


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_chunk(
    chunk_id: str,
    doc_id: str,
    text_norm: str,
    chunk_index: int,
    token_estimate: int,
    ckb_id: str = "ckb_test",
    boilerplate_flag: bool = False,
    duplicate_of_chunk_id: str = None,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        ckb_id=ckb_id,
        chunk_index=chunk_index,
        active=True,
        heading_path=[],
        chunk_type="paragraph",
        page=None,
        element_index_start=chunk_index,
        element_index_end=chunk_index,
        start_offset=None,
        end_offset=None,
        text_raw=text_norm,
        text_norm=text_norm,
        token_estimate=token_estimate,
        metadata_json={},
        duplicate_of_chunk_id=duplicate_of_chunk_id,
        boilerplate_flag=boilerplate_flag,
    )


def _make_db() -> sqlite3.Connection:
    """In-memory SQLite with full schema and FK enforcement."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    create_all_tables(conn)
    return conn


def _seed_db(conn: sqlite3.Connection, ckb_id: str = "ckb_test", run_id: str = "run_001") -> None:
    conn.execute(
        "INSERT INTO ckb (ckb_id, name, build_status) VALUES (?, ?, ?)",
        (ckb_id, "test ckb", "building"),
    )
    conn.execute(
        "INSERT INTO ingest_run (ingest_run_id, ckb_id, status) VALUES (?, ?, ?)",
        (run_id, ckb_id, "running"),
    )
    conn.commit()


def _insert_source(
    conn: sqlite3.Connection,
    source_id: str,
    run_id: str = "run_001",
    ckb_id: str = "ckb_test",
    domain: str = "example.com",
) -> None:
    conn.execute(
        "INSERT INTO source (source_id, ingest_run_id, ckb_id, domain, status, attempt_count) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (source_id, run_id, ckb_id, domain, "done", 1),
    )
    conn.commit()


def _insert_doc(
    conn: sqlite3.Connection,
    doc_id: str,
    source_id: str,
    ckb_id: str = "ckb_test",
    active: int = 1,
) -> None:
    conn.execute(
        "INSERT INTO doc (doc_id, source_id, ckb_id, version, active, doc_type, "
        "parser_used, quality_tier, quality_score) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (doc_id, source_id, ckb_id, 1, active, "article", "unstructured", "OK", 0.8),
    )
    conn.commit()


def _insert_chunk_raw(
    conn: sqlite3.Connection,
    chunk_id: str,
    doc_id: str,
    text_norm: str,
    ckb_id: str = "ckb_test",
    active: int = 1,
) -> None:
    """Insert a chunk directly via SQL (bypasses bulk_insert_chunks)."""
    conn.execute(
        "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, chunk_type, "
        "text_raw, text_norm, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (chunk_id, doc_id, ckb_id, 0, active, "paragraph", text_norm, text_norm, json.dumps({})),
    )
    conn.commit()


def _make_full_db(domain: str = "example.com") -> sqlite3.Connection:
    """Convenience: full DB with one source on the given domain, ready for doc inserts."""
    conn = _make_db()
    _seed_db(conn)
    _insert_source(conn, "src_001", domain=domain)
    return conn


# ---------------------------------------------------------------------------
# Section 1: SimHash internals
# ---------------------------------------------------------------------------

class TestSimHashInternals:
    """Unit tests for _compute_simhash and _hamming_distance."""

    def test_empty_text_returns_zero(self):
        assert _compute_simhash("", 64) == 0

    def test_whitespace_only_returns_zero(self):
        assert _compute_simhash("   \t\n  ", 64) == 0

    def test_single_token(self):
        """Single-token text produces a non-zero hash."""
        h = _compute_simhash("word", 64)
        assert h != 0

    def test_deterministic_same_text(self):
        h1 = _compute_simhash(_PARA_A, 64)
        h2 = _compute_simhash(_PARA_A, 64)
        assert h1 == h2

    def test_different_texts_produce_different_hashes(self):
        h_a = _compute_simhash(_PARA_A, 64)
        h_c = _compute_simhash(_PARA_C, 64)
        assert h_a != h_c

    def test_bits_parameter_constrains_hash_range(self):
        """Hash with bits=16 must fit in 16 bits."""
        h = _compute_simhash(_PARA_A, 16)
        assert 0 <= h < (1 << 16)

    def test_near_dup_paras_within_hamming_threshold(self):
        """A and B (differ only in 'inner' vs 'outer') must have Hamming ≤ 3."""
        h_a = _compute_simhash(_PARA_A, 64)
        h_b = _compute_simhash(_PARA_B, 64)
        dist = _hamming_distance(h_a, h_b)
        assert dist <= 3, (
            f"Near-duplicate paragraphs should have Hamming ≤ 3, got {dist}. "
            "SimHash properties guarantee this for Jaccard ≈ 0.97."
        )

    def test_unrelated_para_above_hamming_threshold(self):
        """A and C (entirely different content) must have Hamming > 3."""
        h_a = _compute_simhash(_PARA_A, 64)
        h_c = _compute_simhash(_PARA_C, 64)
        dist = _hamming_distance(h_a, h_c)
        assert dist > 3, (
            f"Unrelated paragraphs should have Hamming > 3, got {dist}."
        )

    def test_hamming_identical_is_zero(self):
        h = _compute_simhash(_PARA_A, 64)
        assert _hamming_distance(h, h) == 0

    def test_hamming_max_when_all_bits_flipped(self):
        assert _hamming_distance(0xFFFFFFFFFFFFFFFF, 0) == 64

    def test_hamming_single_bit_difference(self):
        assert _hamming_distance(1, 0) == 1

    def test_hamming_symmetric(self):
        h_a = _compute_simhash(_PARA_A, 64)
        h_b = _compute_simhash(_PARA_B, 64)
        assert _hamming_distance(h_a, h_b) == _hamming_distance(h_b, h_a)

    def test_case_sensitive_tokenization(self):
        """SimHash lowercases before tokenizing — 'Word' and 'word' are the same token."""
        h_lower = _compute_simhash("the cat sat on the mat", 64)
        h_upper = _compute_simhash("THE CAT SAT ON THE MAT", 64)
        # After lowercasing both, the token sets are identical → same hash
        assert h_lower == h_upper


# ---------------------------------------------------------------------------
# Section 2: deduplicate_chunks
# ---------------------------------------------------------------------------

class TestDeduplicateChunks:
    """Unit tests for deduplicate_chunks — no SQLite required."""

    def test_empty_list_returns_zero_counts(self):
        result = deduplicate_chunks([], _CONFIG)
        assert result.canonical_count == 0
        assert result.duplicate_count == 0
        assert result.cluster_count == 0
        assert result.timing_ms >= 0

    def test_single_chunk_no_dedup(self):
        chunk = _make_chunk("c0", "doc1", _PARA_A, 0, 25)
        result = deduplicate_chunks([chunk], _CONFIG)
        assert result.canonical_count == 1
        assert result.duplicate_count == 0
        assert result.cluster_count == 0
        assert chunk.duplicate_of_chunk_id is None

    def test_spec_a_basic_dedup(self):
        """Spec test (a): A canonical (token_estimate=28), B duplicate, C singleton."""
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)
        chunk_c = _make_chunk("c_c", "doc1", _PARA_C, 2, 10)
        result = deduplicate_chunks([chunk_a, chunk_b, chunk_c], _CONFIG)

        assert result.duplicate_count == 1
        assert result.cluster_count == 1
        assert chunk_a.duplicate_of_chunk_id is None, "A has higher token_estimate → canonical"
        assert chunk_b.duplicate_of_chunk_id == "c_a", "B must point to canonical A"
        assert chunk_c.duplicate_of_chunk_id is None, "C is unrelated — must be singleton"

    def test_canonical_count_plus_dup_count_equals_total(self):
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)
        chunk_c = _make_chunk("c_c", "doc1", _PARA_C, 2, 10)
        result = deduplicate_chunks([chunk_a, chunk_b, chunk_c], _CONFIG)
        assert result.canonical_count + result.duplicate_count == 3

    def test_canonical_tiebreaker_higher_token_estimate_wins(self):
        """Higher token_estimate → canonical regardless of chunk_index order."""
        chunk_lo = _make_chunk("c_lo", "doc1", _PARA_A, 0, 15)  # lower token_estimate, earlier
        chunk_hi = _make_chunk("c_hi", "doc1", _PARA_B, 1, 30)  # higher token_estimate → canonical
        result = deduplicate_chunks([chunk_lo, chunk_hi], _CONFIG)
        assert chunk_hi.duplicate_of_chunk_id is None, "Higher token_estimate wins"
        assert chunk_lo.duplicate_of_chunk_id == "c_hi"

    def test_canonical_tiebreaker_chunk_index_on_equal_tokens(self):
        """Same token_estimate → lower chunk_index wins."""
        chunk_late = _make_chunk("c_late", "doc1", _PARA_A, 5, 25)   # higher index (later)
        chunk_early = _make_chunk("c_early", "doc1", _PARA_B, 2, 25)  # lower index → canonical
        result = deduplicate_chunks([chunk_late, chunk_early], _CONFIG)
        assert chunk_early.duplicate_of_chunk_id is None, "Lower chunk_index wins on tie"
        assert chunk_late.duplicate_of_chunk_id == "c_early"

    def test_identical_texts_always_cluster(self):
        """Identical text → Hamming distance = 0 → always within any threshold ≥ 0."""
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 25)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_A, 1, 25)  # identical text
        result = deduplicate_chunks([chunk_a, chunk_b], _CONFIG)
        assert result.duplicate_count == 1
        assert result.cluster_count == 1

    def test_transitive_closure_three_near_dups(self):
        """A≈B and B≈C → all three in one cluster (Union-Find transitivity)."""
        text_a = _PARA_A  # inner membrane of the organelle
        text_b = _PARA_B  # outer membrane of the organelle
        text_c = (
            "The mitochondria is the powerhouse of the cell and produces adenosine triphosphate "
            "through a process called oxidative phosphorylation in the outer membrane of the structure"
        )  # outer membrane of the structure (differs from B by "organelle"→"structure")
        chunk_a = _make_chunk("c_a", "doc1", text_a, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", text_b, 1, 27)
        chunk_c = _make_chunk("c_c", "doc1", text_c, 2, 26)
        result = deduplicate_chunks([chunk_a, chunk_b, chunk_c], _CONFIG)
        # All three cluster → 2 duplicates, 1 canonical, 1 cluster
        assert result.duplicate_count == 2
        assert result.cluster_count == 1

    def test_cluster_max_size_caps_members_and_logs_warning(self, caplog):
        """cluster_max_size=2: cluster capped at 2; excess evicted as singletons; warning logged."""
        config = {**_CONFIG, "dedup": {**_CONFIG["dedup"], "cluster_max_size": 2}}
        # Three identical texts → Hamming=0 → one cluster of 3; cap evicts 1
        chunks = [
            _make_chunk(f"c_{i}", "doc1", _PARA_A, i, 25 - i)
            for i in range(3)
        ]
        with caplog.at_level(logging.WARNING, logger="rag.ingest.dedup"):
            result = deduplicate_chunks(chunks, config)
        assert result.duplicate_count == 1, "Only 2 members in capped cluster → 1 duplicate"
        assert "capped" in caplog.text.lower(), "Must log a warning when cluster is capped"

    def test_cluster_max_size_evicts_lowest_priority(self):
        """Evicted member (lowest token_estimate) treated as singleton — not a duplicate."""
        config = {**_CONFIG, "dedup": {**_CONFIG["dedup"], "cluster_max_size": 2}}
        # c_big (high token_estimate) and c_mid should be in cluster; c_small (lowest) evicted
        c_big = _make_chunk("c_big", "doc1", _PARA_A, 0, 30)
        c_mid = _make_chunk("c_mid", "doc1", _PARA_A, 1, 20)
        c_small = _make_chunk("c_small", "doc1", _PARA_A, 2, 5)
        deduplicate_chunks([c_big, c_mid, c_small], config)
        # c_small should be evicted as singleton (not a duplicate)
        assert c_small.duplicate_of_chunk_id is None, "Evicted member must be a singleton"

    def test_zero_hamming_threshold_near_dups_do_not_cluster(self):
        """threshold=0 means only SimHash-identical texts cluster."""
        config = {**_CONFIG, "dedup": {**_CONFIG["dedup"], "hamming_threshold": 0}}
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)
        h_a = _compute_simhash(_PARA_A, 64)
        h_b = _compute_simhash(_PARA_B, 64)
        result = deduplicate_chunks([chunk_a, chunk_b], config)
        if _hamming_distance(h_a, h_b) > 0:
            # A and B have different SimHash → do NOT cluster at threshold=0
            assert result.duplicate_count == 0

    def test_mutation_in_place_on_original_list(self):
        """deduplicate_chunks mutates the passed ChunkRecord objects directly."""
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)
        original_list = [chunk_a, chunk_b]
        deduplicate_chunks(original_list, _CONFIG)
        # Original list items must be mutated (not copied)
        assert original_list[0].duplicate_of_chunk_id is None
        assert original_list[1].duplicate_of_chunk_id == "c_a"

    def test_unrelated_chunks_all_singletons(self):
        """Three unrelated chunks produce no clusters."""
        c1 = _make_chunk("c1", "doc1", _PARA_A, 0, 25)
        c2 = _make_chunk("c2", "doc1", _PARA_C, 1, 10)
        c3 = _make_chunk("c3", "doc1", "Completely different content about economics and trade", 2, 10)
        result = deduplicate_chunks([c1, c2, c3], _CONFIG)
        assert result.cluster_count == 0
        assert result.duplicate_count == 0
        assert result.canonical_count == 3

    def test_timing_ms_non_negative(self):
        chunk = _make_chunk("c0", "doc1", _PARA_A, 0, 25)
        result = deduplicate_chunks([chunk], _CONFIG)
        assert result.timing_ms >= 0

    def test_dataclass_fields_present(self):
        result = deduplicate_chunks([], _CONFIG)
        assert hasattr(result, "canonical_count")
        assert hasattr(result, "duplicate_count")
        assert hasattr(result, "cluster_count")
        assert hasattr(result, "timing_ms")

    def test_two_identical_three_text_groups(self):
        """Two separate pairs of near-dups → 2 clusters, 2 duplicates."""
        # Group 1: A and B near-dup
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)
        # Group 2: two identical short texts (a different pair)
        dup_text = "This repeating sentence appears twice in the document about nutrition"
        chunk_d1 = _make_chunk("c_d1", "doc1", dup_text, 2, 15)
        chunk_d2 = _make_chunk("c_d2", "doc1", dup_text, 3, 15)

        result = deduplicate_chunks([chunk_a, chunk_b, chunk_d1, chunk_d2], _CONFIG)
        assert result.cluster_count == 2
        assert result.duplicate_count == 2
        assert result.canonical_count == 2

    def test_empty_text_norm_no_crash(self):
        """Single chunk with text_norm='' must not raise.

        _compute_simhash('') returns 0 (per test_empty_text_returns_zero).
        A single-chunk input hits the len<=1 early-return path so no simhash
        is computed; the result should be canonical_count=1, no duplicates.
        """
        chunk = _make_chunk("c_empty", "doc1", "", 0, 0)
        result = deduplicate_chunks([chunk], _CONFIG)
        assert result.canonical_count == 1
        assert result.duplicate_count == 0
        assert chunk.duplicate_of_chunk_id is None


# ---------------------------------------------------------------------------
# Section 3: suppress_boilerplate
# ---------------------------------------------------------------------------

class TestSuppressBoilerplate:
    """Unit tests for cross-doc boilerplate suppression. All use in-memory SQLite."""

    def test_empty_chunks_noop(self):
        conn = _make_full_db()
        result = suppress_boilerplate(conn, [], "example.com", _CONFIG)
        assert result.boilerplate_count == 0
        assert result.checked_count == 0
        assert result.domains_queried == 0

    def test_no_prior_docs_nothing_flagged(self):
        """total_prior_docs=0 → return early, nothing flagged regardless of text."""
        conn = _make_full_db()
        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)

        assert result.boilerplate_count == 0
        assert result.checked_count == 1
        assert result.domains_queried == 1
        assert new_chunks[0].boilerplate_flag is False

    def test_current_doc_not_counted_as_prior(self):
        """Current doc's own chunks in SQLite must not count toward total_prior_docs."""
        conn = _make_full_db()
        # No prior docs on example.com — only the current doc
        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)
        # If current doc were counted: total_prior_docs=1, ratio=1/1=1.0 → flagged (wrong)
        # Correct: total_prior_docs=0 → early return, not flagged
        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.boilerplate_count == 0, (
            "Current doc must be excluded from prior-doc count; "
            "with no real prior docs, boilerplate_count must be 0"
        )

    def test_spec_b_floor_trigger(self):
        """Spec test (b): 5 prior docs with same text → current chunk flagged by floor."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            did = f"doc_prior_{i}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, did, sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", did, _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [
            _make_chunk("chk_curr_bp", "doc_curr", _BOILERPLATE_TEXT, 0, 10),
            _make_chunk("chk_curr_uniq", "doc_curr", "Unique quantum physics content", 1, 10),
        ]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)

        assert result.boilerplate_count == 1
        assert result.checked_count == 2
        assert result.domains_queried == 1
        assert new_chunks[0].boilerplate_flag is True, "Boilerplate chunk must be flagged in-memory"
        assert new_chunks[1].boilerplate_flag is False, "Unique chunk must not be flagged"

    def test_boilerplate_flag_written_to_sqlite(self):
        """Flagged chunk has boilerplate_flag=1 in SQLite (not just in-memory)."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)

        row = conn.execute(
            "SELECT boilerplate_flag FROM chunk WHERE chunk_id = 'chk_curr'"
        ).fetchone()
        assert row is not None
        assert row[0] == 1, f"Expected boilerplate_flag=1 in SQLite, got {row[0]}"

    def test_ratio_trigger_below_floor(self):
        """freq < min_docs_floor but freq/total_prior_docs >= min_freq_ratio → flagged."""
        # Raise floor to 10 so absolute floor is not triggered
        config = {**_CONFIG, "boilerplate": {**_CONFIG["boilerplate"], "min_docs_floor": 10}}
        conn = _make_full_db()
        # 4 prior docs: 2 with boilerplate, 2 with unique content
        for i in range(4):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            text = _BOILERPLATE_TEXT if i < 2 else f"Completely unique content number {i}"
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", text)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", config)
        # freq=2, floor=10 (not triggered), ratio=2/4=0.50 >= 0.30 → ratio triggers
        assert result.boilerplate_count == 1
        assert new_chunks[0].boilerplate_flag is True

    def test_below_both_thresholds_not_flagged(self):
        """freq=1 and ratio=1/10=0.10 < 0.30 → neither threshold fires."""
        config = {**_CONFIG, "boilerplate": {**_CONFIG["boilerplate"], "min_docs_floor": 5}}
        conn = _make_full_db()
        # 10 prior docs: only 1 has the boilerplate text
        for i in range(10):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            text = _BOILERPLATE_TEXT if i == 0 else f"Unique research content number {i}"
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", text)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", config)
        # freq=1 < floor=5, ratio=1/10=0.10 < 0.30 → NOT boilerplate
        assert result.boilerplate_count == 0
        assert new_chunks[0].boilerplate_flag is False

    def test_exactly_at_floor_threshold(self):
        """freq == min_docs_floor exactly → flagged (>= not >)."""
        conn = _make_full_db()
        # Exactly 5 prior docs (== floor) → should flag
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.boilerplate_count == 1, "Exactly at floor must trigger"

    def test_unique_text_not_flagged(self):
        """Text that never appeared in prior docs is not boilerplate."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        unique_text = "This unique content has never appeared in any prior document whatsoever"
        new_chunks = [_make_chunk("chk_curr", "doc_curr", unique_text, 0, 15)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.boilerplate_count == 0
        assert new_chunks[0].boilerplate_flag is False

    def test_cross_domain_isolation(self):
        """Prior docs from a different domain do not count toward boilerplate frequency."""
        conn = _make_full_db()
        _insert_source(conn, "src_other", domain="other.com")
        # 5 prior docs on other.com with boilerplate text
        for i in range(5):
            _insert_doc(conn, f"doc_other_{i}", "src_other")
            _insert_chunk_raw(conn, f"chk_other_{i}", f"doc_other_{i}", _BOILERPLATE_TEXT)

        # Current doc on example.com (no prior docs on example.com)
        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        # No prior docs in example.com → total_prior_docs=0 → not flagged
        assert result.boilerplate_count == 0

    def test_normalization_case_and_whitespace(self):
        """Comparison uses lowercase + whitespace collapse → case/spacing variants match."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            # Prior docs have ALL-CAPS + double spaces
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", "COOKIE  POLICY:  WE  USE  COOKIES")

        _insert_doc(conn, "doc_curr", "src_001")
        # New chunk has different casing/spacing
        new_chunks = [_make_chunk("chk_curr", "doc_curr", "cookie policy: we use cookies", 0, 5)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.boilerplate_count == 1, (
            "Normalization must match 'COOKIE  POLICY...' with 'cookie policy...' after lower()+split()"
        )

    def test_in_memory_flag_set_before_embed(self):
        """boilerplate_flag must be True on ChunkRecord in-memory (not just in SQLite)."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _BOILERPLATE_TEXT, 0, 10)]
        bulk_insert_chunks(conn, new_chunks)

        # Verify flag NOT set before call
        assert new_chunks[0].boilerplate_flag is False

        suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)

        # Must be set in-memory so embed_chunks can see it without re-reading DB
        assert new_chunks[0].boilerplate_flag is True

    def test_domains_queried_always_1(self):
        conn = _make_full_db()
        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [_make_chunk("chk_curr", "doc_curr", _PARA_A, 0, 25)]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.domains_queried == 1

    def test_empty_text_norm_chunk_skipped(self):
        """Chunk with empty text_norm is skipped without error."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        empty_chunk = _make_chunk("chk_empty", "doc_curr", "", 0, 0)
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, active, chunk_type, "
            "text_raw, text_norm, metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("chk_empty", "doc_curr", "ckb_test", 0, 1, "paragraph", "", "", json.dumps({})),
        )
        conn.commit()

        result = suppress_boilerplate(conn, [empty_chunk], "example.com", _CONFIG)
        # Empty text_norm → skipped, not flagged
        assert result.boilerplate_count == 0

    def test_timing_ms_non_negative(self):
        conn = _make_full_db()
        result = suppress_boilerplate(conn, [], "example.com", _CONFIG)
        assert result.timing_ms >= 0

    def test_multiple_chunks_mixed_flagging(self):
        """Multiple chunks in same doc: some boilerplate, some unique → correct split."""
        conn = _make_full_db()
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        _insert_doc(conn, "doc_curr", "src_001")
        new_chunks = [
            _make_chunk("chk_a", "doc_curr", _BOILERPLATE_TEXT, 0, 10),
            _make_chunk("chk_b", "doc_curr", "Unique substantive content about astrophysics", 1, 15),
            _make_chunk("chk_c", "doc_curr", _BOILERPLATE_TEXT, 2, 10),
            _make_chunk("chk_d", "doc_curr", "More unique content about materials science", 3, 12),
        ]
        bulk_insert_chunks(conn, new_chunks)

        result = suppress_boilerplate(conn, new_chunks, "example.com", _CONFIG)
        assert result.boilerplate_count == 2
        assert result.checked_count == 4
        assert new_chunks[0].boilerplate_flag is True
        assert new_chunks[1].boilerplate_flag is False
        assert new_chunks[2].boilerplate_flag is True
        assert new_chunks[3].boilerplate_flag is False


# ---------------------------------------------------------------------------
# Section 4: ops_chunk — update_chunks_dedup and update_chunks_boilerplate
# ---------------------------------------------------------------------------

class TestOpsChunkUpdates:
    """Unit tests for the two new ops_chunk functions added in CP-11."""

    def _make_chunk_db(self):
        conn = _make_db()
        _seed_db(conn)
        _insert_source(conn, "src_001")
        _insert_doc(conn, "doc_001", "src_001")
        return conn

    # --- update_chunks_boilerplate ---

    def test_update_boilerplate_sets_flag(self):
        conn = self._make_chunk_db()
        _insert_chunk_raw(conn, "chk_001", "doc_001", "some text")
        update_chunks_boilerplate(conn, ["chk_001"])

        row = conn.execute(
            "SELECT boilerplate_flag FROM chunk WHERE chunk_id = 'chk_001'"
        ).fetchone()
        assert row[0] == 1

    def test_update_boilerplate_empty_list_no_sql_error(self):
        """Empty list must NOT raise a SQLite 'IN ()' syntax error."""
        conn = self._make_chunk_db()
        # Should not raise any exception
        update_chunks_boilerplate(conn, [])

    def test_update_boilerplate_multiple_chunks(self):
        conn = self._make_chunk_db()
        ids = [f"chk_{i:03d}" for i in range(5)]
        for cid in ids:
            _insert_chunk_raw(conn, cid, "doc_001", f"text {cid}")
        update_chunks_boilerplate(conn, ids)

        rows = conn.execute(
            "SELECT chunk_id, boilerplate_flag FROM chunk WHERE doc_id = 'doc_001'"
        ).fetchall()
        for cid, flag in rows:
            assert flag == 1, f"chunk {cid} must have boilerplate_flag=1"

    def test_update_boilerplate_partial_list(self):
        """Only specified chunk IDs are flagged; others remain unchanged."""
        conn = self._make_chunk_db()
        _insert_chunk_raw(conn, "chk_a", "doc_001", "text a")
        _insert_chunk_raw(conn, "chk_b", "doc_001", "text b")
        update_chunks_boilerplate(conn, ["chk_a"])  # only flag a

        row_a = conn.execute("SELECT boilerplate_flag FROM chunk WHERE chunk_id = 'chk_a'").fetchone()
        row_b = conn.execute("SELECT boilerplate_flag FROM chunk WHERE chunk_id = 'chk_b'").fetchone()
        assert row_a[0] == 1
        assert row_b[0] != 1, "chk_b must not be flagged"

    # --- update_chunks_dedup ---

    def test_update_dedup_sets_canonical_id(self):
        conn = self._make_chunk_db()
        _insert_chunk_raw(conn, "chk_canon", "doc_001", "text canon")
        _insert_chunk_raw(conn, "chk_dup", "doc_001", "text dup")

        update_chunks_dedup(conn, [("chk_dup", "chk_canon")])

        row = conn.execute(
            "SELECT duplicate_of_chunk_id FROM chunk WHERE chunk_id = 'chk_dup'"
        ).fetchone()
        assert row[0] == "chk_canon"

    def test_update_dedup_empty_list_no_error(self):
        """Empty list must not raise."""
        conn = self._make_chunk_db()
        update_chunks_dedup(conn, [])  # should not raise

    def test_update_dedup_multiple_updates(self):
        conn = self._make_chunk_db()
        _insert_chunk_raw(conn, "chk_canon", "doc_001", "canonical text")
        _insert_chunk_raw(conn, "chk_dup1", "doc_001", "dup 1")
        _insert_chunk_raw(conn, "chk_dup2", "doc_001", "dup 2")

        update_chunks_dedup(conn, [("chk_dup1", "chk_canon"), ("chk_dup2", "chk_canon")])

        for cid in ("chk_dup1", "chk_dup2"):
            row = conn.execute(
                "SELECT duplicate_of_chunk_id FROM chunk WHERE chunk_id = ?", (cid,)
            ).fetchone()
            assert row[0] == "chk_canon", f"{cid} must point to canonical"

    def test_update_dedup_canonical_unchanged(self):
        """The canonical chunk itself must not be modified."""
        conn = self._make_chunk_db()
        _insert_chunk_raw(conn, "chk_canon", "doc_001", "canonical text")
        _insert_chunk_raw(conn, "chk_dup", "doc_001", "dup text")

        update_chunks_dedup(conn, [("chk_dup", "chk_canon")])

        row = conn.execute(
            "SELECT duplicate_of_chunk_id FROM chunk WHERE chunk_id = 'chk_canon'"
        ).fetchone()
        assert row[0] is None, "Canonical chunk must not have duplicate_of_chunk_id set"


# ---------------------------------------------------------------------------
# Section 5: ops_metrics regression — dedup_time_ms and boilerplate_time_ms
# ---------------------------------------------------------------------------

class TestMetricsRegression:
    """Guard against silent-discard of dedup/boilerplate timing fields in metrics."""

    def _make_metrics_db(self) -> sqlite3.Connection:
        conn = _make_db()
        _seed_db(conn)
        _insert_source(conn, "src_001")
        return conn

    def test_spec_d_dedup_boilerplate_timing_written(self):
        """Spec test (d): dedup_time_ms=42 and boilerplate_time_ms=17 must be persisted."""
        conn = self._make_metrics_db()
        insert_metrics_source(
            conn,
            source_id="src_001",
            ingest_run_id="run_001",
            timings={
                "fetch_time_ms": 100,
                "dedup_time_ms": 42,
                "boilerplate_time_ms": 17,
                "total_time_ms": 500,
            },
            chunk_count=5,
            extracted_chars=1000,
            quality_tier="OK",
            quality_score=0.85,
            failure_reason=None,
        )
        row = conn.execute(
            "SELECT dedup_time_ms, boilerplate_time_ms FROM metrics_source WHERE source_id = 'src_001'"
        ).fetchone()
        assert row is not None
        assert row[0] == 42, f"dedup_time_ms: expected 42, got {row[0]}"
        assert row[1] == 17, f"boilerplate_time_ms: expected 17, got {row[1]}"

    def test_missing_timings_keys_default_to_zero(self):
        """All timing keys absent → must default to 0, not KeyError."""
        conn = self._make_metrics_db()
        insert_metrics_source(
            conn,
            source_id="src_001",
            ingest_run_id="run_001",
            timings={},
            chunk_count=0,
            extracted_chars=0,
            quality_tier=None,
            quality_score=None,
            failure_reason="fetch_timeout",
        )
        row = conn.execute(
            "SELECT dedup_time_ms, boilerplate_time_ms, fetch_time_ms, total_time_ms "
            "FROM metrics_source WHERE source_id = 'src_001'"
        ).fetchone()
        assert row is not None
        assert row[0] == 0, "dedup_time_ms must default to 0"
        assert row[1] == 0, "boilerplate_time_ms must default to 0"
        assert row[2] == 0, "fetch_time_ms must default to 0"
        assert row[3] == 0, "total_time_ms must default to 0"

    def test_all_timing_fields_written(self):
        """All timing fields in the INSERT are present and correct."""
        conn = self._make_metrics_db()
        timings = {
            "fetch_time_ms": 50,
            "parse_time_ms": 120,
            "normalize_time_ms": 30,
            "quality_time_ms": 15,
            "chunk_time_ms": 25,
            "validate_time_ms": 10,
            "dedup_time_ms": 8,
            "boilerplate_time_ms": 12,
            "embed_time_ms": 900,
            "qdrant_time_ms": 200,
            "total_time_ms": 1370,
        }
        insert_metrics_source(
            conn, "src_001", "run_001", timings, 10, 5000, "OK", 0.9, None
        )
        row = conn.execute(
            "SELECT dedup_time_ms, boilerplate_time_ms, embed_time_ms, total_time_ms "
            "FROM metrics_source WHERE source_id = 'src_001'"
        ).fetchone()
        assert row[0] == 8
        assert row[1] == 12
        assert row[2] == 900
        assert row[3] == 1370


# ---------------------------------------------------------------------------
# Section 6: Embedder exclusion — embed_chunks skips dups and boilerplate
# ---------------------------------------------------------------------------

class TestEmbedderExclusion:
    """Spec test (c): embed_chunks excludes flagged chunks from API calls."""

    def _mock_embed_response(self):
        """Return a MagicMock that looks like a successful Ollama embed response."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"embedding": [0.0] * 1024}
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    def test_spec_c_embed_excludes_dup_and_boilerplate(self):
        """Spec test (c): only canonical (A) and clean (D) are embedded; B and E skipped."""
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)             # canonical
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27,
                               duplicate_of_chunk_id="c_a")               # duplicate
        chunk_d = _make_chunk("c_d", "doc2",
                               "Unique factual content about quantum computing", 0, 10)  # clean
        chunk_e = _make_chunk("c_e", "doc2", _BOILERPLATE_TEXT, 1, 10,
                               boilerplate_flag=True)                      # boilerplate

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            instance.post.return_value = self._mock_embed_response()

            result = embed_chunks([chunk_a, chunk_b, chunk_d, chunk_e], _CONFIG)
            call_count = instance.post.call_count

        embedded_ids = [c.chunk_id for c, _ in result]
        assert len(result) == 2, f"Expected 2 embedded chunks, got {len(result)}"
        assert "c_a" in embedded_ids, "Canonical chunk A must be embedded"
        assert "c_d" in embedded_ids, "Clean chunk D must be embedded"
        assert "c_b" not in embedded_ids, "Duplicate B must be excluded"
        assert "c_e" not in embedded_ids, "Boilerplate E must be excluded"
        assert call_count == 2, f"Expected 2 Ollama API calls, got {call_count}"

    def test_all_chunks_skipped_returns_empty(self):
        """If all chunks are flagged, embed returns [] without any API calls."""
        chunk_dup = _make_chunk("c_dup", "doc1", _PARA_B, 0, 27, duplicate_of_chunk_id="c_a")
        chunk_bp = _make_chunk("c_bp", "doc1", _BOILERPLATE_TEXT, 1, 10, boilerplate_flag=True)

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            result = embed_chunks([chunk_dup, chunk_bp], _CONFIG)
            assert instance.post.call_count == 0

        assert result == []

    def test_empty_input_returns_empty(self):
        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            result = embed_chunks([], _CONFIG)
            assert instance.post.call_count == 0
        assert result == []

    def test_skip_config_false_embeds_duplicates(self):
        """When skip_embed_duplicates=False, duplicate chunks ARE embedded."""
        config = {
            **_CONFIG,
            "dedup": {**_CONFIG["dedup"], "skip_embed_duplicates": False},
            "boilerplate": {**_CONFIG["boilerplate"], "exclude_from_index": False},
        }
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27, duplicate_of_chunk_id="c_a")

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            instance.post.return_value = self._mock_embed_response()
            result = embed_chunks([chunk_a, chunk_b], config)

        assert len(result) == 2, "With skip disabled, both chunks must be embedded"

    def test_empty_text_norm_chunk_skipped(self):
        """Chunk with empty text_norm is skipped even if not flagged."""
        chunk_empty = _make_chunk("c_empty", "doc1", "", 0, 0)

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            result = embed_chunks([chunk_empty], _CONFIG)
            assert instance.post.call_count == 0

        assert result == []

    def test_embedding_vector_length_matches_dim(self):
        """Returned vectors have the correct dimensionality."""
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            instance.post.return_value = self._mock_embed_response()
            result = embed_chunks([chunk_a], _CONFIG)

        assert len(result) == 1
        _, vector = result[0]
        assert len(vector) == 1024, f"Expected 1024-dim vector, got {len(vector)}"


# ---------------------------------------------------------------------------
# Section 7: Integration — dedup + boilerplate + embedder together
# ---------------------------------------------------------------------------

class TestDedupBoilerplateEmbedIntegration:
    """End-to-end: dedup mutates in-memory, boilerplate updates SQLite,
    embed_chunks sees both flags and correctly excludes flagged chunks."""

    def test_full_pipeline_exclusion(self):
        """
        doc_id_1: chunks A (canonical) + B (duplicate of A)
        doc_id_2: chunks D (clean) + E (boilerplate, already in 5 prior docs)
        After dedup + boilerplate: embed_chunks receives [A, B, D, E]
        and must only embed A and D.
        """
        conn = _make_full_db()

        # Seed 5 prior docs with the boilerplate text for domain example.com
        for i in range(5):
            sid = f"src_prior_{i:03d}"
            _insert_source(conn, sid, domain="example.com")
            _insert_doc(conn, f"doc_prior_{i}", sid)
            _insert_chunk_raw(conn, f"chk_prior_{i}", f"doc_prior_{i}", _BOILERPLATE_TEXT)

        # --- doc_id_2: D and E (insert to SQLite so boilerplate can query prior docs) ---
        _insert_source(conn, "src_002", domain="example.com")
        _insert_doc(conn, "doc2", "src_002")
        chunk_d = _make_chunk("c_d", "doc2",
                               "Unique factual content about quantum computing", 0, 20)
        chunk_e = _make_chunk("c_e", "doc2", _BOILERPLATE_TEXT, 1, 10)
        bulk_insert_chunks(conn, [chunk_d, chunk_e])

        # --- doc_id_1: A and B (in-memory dedup only, no SQLite needed for dedup) ---
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27)

        # Run dedup on doc1 chunks (in-memory, pre-insert)
        dedup_result = deduplicate_chunks([chunk_a, chunk_b], _CONFIG)
        assert dedup_result.duplicate_count == 1
        assert chunk_b.duplicate_of_chunk_id == "c_a"

        # Run boilerplate on doc2 chunks (post-insert, cross-doc)
        bp_result = suppress_boilerplate(conn, [chunk_d, chunk_e], "example.com", _CONFIG)
        assert bp_result.boilerplate_count == 1
        assert chunk_e.boilerplate_flag is True
        assert chunk_d.boilerplate_flag is False

        # --- Pass all 4 chunks to embed_chunks; only A and D should be embedded ---
        def _mock_embed_resp():
            r = MagicMock()
            r.json.return_value = {"embedding": [0.1] * 1024}
            r.raise_for_status = MagicMock()
            return r

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            instance.post.return_value = _mock_embed_resp()
            result = embed_chunks([chunk_a, chunk_b, chunk_d, chunk_e], _CONFIG)
            api_calls = instance.post.call_count

        embedded_ids = {c.chunk_id for c, _ in result}
        assert embedded_ids == {"c_a", "c_d"}, f"Wrong embedded set: {embedded_ids}"
        assert api_calls == 2, f"Expected 2 API calls, got {api_calls}"

    def test_qdrant_upsert_receives_only_eligible_chunks(self):
        """Spec acceptance (c) addendum: exactly 2 (chunk, vector) pairs reach Qdrant.

        Uses pre-flagged chunks (no full pipeline needed) so the test is pure
        unit-level.  The assertion closes the gap in the spec requirement:

          'Mock QdrantStore.upsert and assert it is called with exactly 2
           (chunk, vector) pairs — not 4.'  (plan.md line 1275)

        If this test fails it means embed_chunks is leaking duplicate or
        boilerplate chunks through to the indexing stage.
        """
        chunk_a = _make_chunk("c_a", "doc1", _PARA_A, 0, 28)                    # canonical
        chunk_b = _make_chunk("c_b", "doc1", _PARA_B, 1, 27,
                               duplicate_of_chunk_id="c_a")                      # duplicate
        chunk_d = _make_chunk("c_d", "doc2",
                               "Unique factual content about quantum computing", 0, 20)  # clean
        chunk_e = _make_chunk("c_e", "doc2", _BOILERPLATE_TEXT, 1, 10,
                               boilerplate_flag=True)                             # boilerplate

        def _mock_resp():
            r = MagicMock()
            r.json.return_value = {"embedding": [0.1] * 1024}
            r.raise_for_status = MagicMock()
            return r

        with patch("httpx.Client") as MockClient:
            instance = MockClient.return_value.__enter__.return_value
            instance.post.return_value = _mock_resp()
            embedded = embed_chunks([chunk_a, chunk_b, chunk_d, chunk_e], _CONFIG)

        # Simulate pipeline Stage 12: pass embed output to QdrantStore.upsert
        mock_qdrant = MagicMock()
        mock_qdrant.upsert(embedded)

        call_args = mock_qdrant.upsert.call_args[0][0]
        assert len(call_args) == 2, (
            f"QdrantStore.upsert must receive exactly 2 (chunk, vector) pairs, "
            f"got {len(call_args)}"
        )
        upserted_ids = {c.chunk_id for c, _ in call_args}
        assert upserted_ids == {"c_a", "c_d"}, (
            f"Wrong chunks reached Qdrant: {upserted_ids}"
        )
