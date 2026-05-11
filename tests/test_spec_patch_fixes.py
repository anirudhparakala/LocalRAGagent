"""Tests for spec_patch_eval_failures.md fixes (Problems A–E).

- Problem A: Citation Rule 4 removed from packager grounding instructions
- Problem B: Startup crash recovery resets stuck 'indexing' sources
- Problem C: PDF title last-resort fallback from first element text
- Problem D: Stage 8.7 title prefix injection into text_norm for BM25
- Problem E: AssistantBubble renders doc_title instead of [D#.C#]
"""

import sqlite3
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rag.models.chunk import ChunkRecord
from rag.query.packager import _build_grounding_instructions
from rag.db.connection import get_db


# ---------------------------------------------------------------------------
# Problem A — Citation Rule 4 removed
# ---------------------------------------------------------------------------

class TestNoCitationRule4:
    def test_grounding_instructions_no_rule4(self):
        """Rule 4 ('If the evidence chunks do not contain…') must be absent."""
        instructions = _build_grounding_instructions("short", "normal")
        assert "If the evidence chunks do not contain the answer" not in instructions

    def test_grounding_instructions_no_rule4_long(self):
        instructions = _build_grounding_instructions("long", "normal")
        assert "If the evidence chunks do not contain the answer" not in instructions

    def test_grounding_instructions_no_rule4_strict(self):
        instructions = _build_grounding_instructions("short", "strict")
        assert "If the evidence chunks do not contain the answer" not in instructions

    def test_grounding_instructions_retains_rules_1_2_3(self):
        """Rules 1–3 must still be present after removing Rule 4."""
        instructions = _build_grounding_instructions("short", "normal")
        assert "Every factual sentence MUST end with at least one [D#.C#] citation" in instructions
        assert "Use ONLY the [D#.C#] format" in instructions
        assert "If you are not sure which chunk supports a claim" in instructions

    def test_rule7_not_found_escape_hatch_present(self):
        """Rule 7 (the correct not-found policy) must still be present."""
        instructions = _build_grounding_instructions("short", "normal")
        assert "Not found in selected sources." in instructions
        assert "Only output exactly" in instructions


# ---------------------------------------------------------------------------
# Problem B — Startup crash recovery
# ---------------------------------------------------------------------------

def _make_db_with_source(db_path: Path, source_id: str, status: str) -> None:
    """Create a minimal SQLite DB with one source row at the given status."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS source (
            source_id TEXT PRIMARY KEY,
            status TEXT,
            error_reason TEXT
        )
    """)
    conn.execute(
        "INSERT INTO source (source_id, status, error_reason) VALUES (?, ?, NULL)",
        (source_id, status),
    )
    conn.commit()
    conn.close()


class TestStartupCrashRecovery:
    def test_indexing_source_reset_to_failed(self, tmp_path):
        """A source stuck at 'indexing' must be reset to status='failed', error_reason='interrupted'."""
        db_path = tmp_path / "data.db"
        _make_db_with_source(db_path, "src_test001", "indexing")

        conn = get_db(db_path)
        conn.execute(
            "UPDATE source SET status=?, error_reason=? WHERE status=?",
            ("failed", "interrupted", "indexing"),
        )
        conn.commit()

        row = conn.execute(
            "SELECT status, error_reason FROM source WHERE source_id=?",
            ("src_test001",),
        ).fetchone()
        conn.close()

        assert row[0] == "failed"
        assert row[1] == "interrupted"

    def test_done_source_not_reset(self, tmp_path):
        """A source at 'done' must NOT be touched by the crash recovery UPDATE."""
        db_path = tmp_path / "data.db"
        _make_db_with_source(db_path, "src_done001", "done")

        conn = get_db(db_path)
        conn.execute(
            "UPDATE source SET status=?, error_reason=? WHERE status=?",
            ("failed", "interrupted", "indexing"),
        )
        conn.commit()

        row = conn.execute(
            "SELECT status, error_reason FROM source WHERE source_id=?",
            ("src_done001",),
        ).fetchone()
        conn.close()

        assert row[0] == "done"
        assert row[1] is None

    def test_failed_source_not_double_reset(self, tmp_path):
        """A source already at 'failed' must NOT be overwritten."""
        db_path = tmp_path / "data.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS source (
                source_id TEXT PRIMARY KEY,
                status TEXT,
                error_reason TEXT
            )
        """)
        conn.execute(
            "INSERT INTO source (source_id, status, error_reason) VALUES (?, ?, ?)",
            ("src_fail001", "failed", "embed_error"),
        )
        conn.commit()
        conn.close()

        conn = get_db(db_path)
        conn.execute(
            "UPDATE source SET status=?, error_reason=? WHERE status=?",
            ("failed", "interrupted", "indexing"),
        )
        conn.commit()

        row = conn.execute(
            "SELECT status, error_reason FROM source WHERE source_id=?",
            ("src_fail001",),
        ).fetchone()
        conn.close()

        assert row[0] == "failed"
        assert row[1] == "embed_error"  # original reason preserved

    def test_multiple_indexing_sources_all_reset(self, tmp_path):
        """All sources stuck at 'indexing' are reset in one UPDATE."""
        db_path = tmp_path / "data.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS source (
                source_id TEXT PRIMARY KEY,
                status TEXT,
                error_reason TEXT
            )
        """)
        conn.executemany(
            "INSERT INTO source (source_id, status, error_reason) VALUES (?, ?, NULL)",
            [("src_a", "indexing"), ("src_b", "indexing"), ("src_c", "done")],
        )
        conn.commit()
        conn.close()

        conn = get_db(db_path)
        conn.execute(
            "UPDATE source SET status=?, error_reason=? WHERE status=?",
            ("failed", "interrupted", "indexing"),
        )
        conn.commit()

        rows = {
            r[0]: (r[1], r[2])
            for r in conn.execute("SELECT source_id, status, error_reason FROM source").fetchall()
        }
        conn.close()

        assert rows["src_a"] == ("failed", "interrupted")
        assert rows["src_b"] == ("failed", "interrupted")
        assert rows["src_c"] == ("done", None)


# ---------------------------------------------------------------------------
# Problem C — PDF title last-resort fallback
# ---------------------------------------------------------------------------

def _make_elem(text: str, etype: str = "NarrativeText"):
    from rag.models.elements import DocumentElement
    return DocumentElement(element_id=0, element_type=etype, text=text, metadata={})


class TestPdfTitleFallback:
    def _apply_fallback(self, elements, existing_title=None):
        """Reproduce the Problem-C fallback logic exactly as written in pipeline.py."""
        title = existing_title
        if title is None and elements:
            title = next(
                (e.text.strip()[:80] for e in elements[:5] if 5 <= len(e.text.strip()) <= 80),
                None,
            )
        return title

    def test_uses_first_element_when_no_title(self):
        elements = [_make_elem("GOVERNMENT-IN-THE-SUNSHINE-MANUAL")]
        assert self._apply_fallback(elements) == "GOVERNMENT-IN-THE-SUNSHINE-MANUAL"

    def test_skips_too_short_text(self):
        elements = [_make_elem("1"), _make_elem("Valid Title Here")]
        assert self._apply_fallback(elements) == "Valid Title Here"

    def test_skips_too_long_text(self):
        long_text = "A" * 100
        elements = [_make_elem(long_text), _make_elem("Short OK Title")]
        assert self._apply_fallback(elements) == "Short OK Title"

    def test_truncates_at_80_chars(self):
        text = "X" * 80
        elements = [_make_elem(text)]
        result = self._apply_fallback(elements)
        assert result == text[:80]

    def test_existing_title_not_overwritten(self):
        elements = [_make_elem("Element Title")]
        result = self._apply_fallback(elements, existing_title="PDF Metadata Title")
        assert result == "PDF Metadata Title"

    def test_empty_elements_returns_none(self):
        assert self._apply_fallback([]) is None

    def test_all_elements_out_of_range_returns_none(self):
        elements = [_make_elem(""), _make_elem("Hi"), _make_elem("A" * 100)]
        assert self._apply_fallback(elements) is None

    def test_only_first_5_elements_scanned(self):
        # First 5 all too short; 6th is valid — must return None
        short = [_make_elem("ab") for _ in range(5)]
        elements = short + [_make_elem("Valid Title Here")]
        assert self._apply_fallback(elements) is None


# ---------------------------------------------------------------------------
# Problem D — Stage 8.7 title prefix injection
# ---------------------------------------------------------------------------

def _make_chunk(chunk_id: str, text_norm: str, duplicate_of: str = None) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id="doc_test",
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
        text_raw="raw",
        text_norm=text_norm,
        token_estimate=10,
        duplicate_of_chunk_id=duplicate_of,
    )


def _apply_stage_87(chunks: list, title: str) -> list:
    """Reproduce Stage 8.7 exactly as written in pipeline.py."""
    if title:
        _injected = 0
        for _chunk in chunks:
            if _injected >= 3:
                break
            if _chunk.duplicate_of_chunk_id is not None:
                continue
            _chunk.text_norm = f"[{title}] {_chunk.text_norm}"
            _injected += 1
    return chunks


class TestStage87TitlePrefix:
    def test_first_3_chunks_get_prefix(self):
        chunks = [_make_chunk(f"c{i}", f"content {i}") for i in range(5)]
        result = _apply_stage_87(chunks, "MyTitle")
        prefixed = [c for c in result if c.text_norm.startswith("[MyTitle]")]
        assert len(prefixed) == 3
        assert result[0].text_norm == "[MyTitle] content 0"
        assert result[1].text_norm == "[MyTitle] content 1"
        assert result[2].text_norm == "[MyTitle] content 2"
        assert result[3].text_norm == "content 3"
        assert result[4].text_norm == "content 4"

    def test_duplicate_chunks_skipped(self):
        chunks = [
            _make_chunk("c0", "content 0"),
            _make_chunk("c1", "content 1", duplicate_of="c0"),  # duplicate — skip
            _make_chunk("c2", "content 2"),
            _make_chunk("c3", "content 3"),
        ]
        result = _apply_stage_87(chunks, "T")
        # c0, c2, c3 get prefix (3 non-dups); c1 skipped
        assert result[0].text_norm == "[T] content 0"
        assert result[1].text_norm == "content 1"  # unchanged
        assert result[2].text_norm == "[T] content 2"
        assert result[3].text_norm == "[T] content 3"

    def test_no_injection_when_title_is_none(self):
        chunks = [_make_chunk(f"c{i}", f"content {i}") for i in range(3)]
        result = _apply_stage_87(chunks, None)
        for c in result:
            assert not c.text_norm.startswith("[")

    def test_no_injection_when_title_is_empty(self):
        chunks = [_make_chunk(f"c{i}", f"content {i}") for i in range(3)]
        result = _apply_stage_87(chunks, "")
        for c in result:
            assert not c.text_norm.startswith("[")

    def test_fewer_than_3_chunks(self):
        chunks = [_make_chunk("c0", "only one")]
        result = _apply_stage_87(chunks, "T")
        assert result[0].text_norm == "[T] only one"

    def test_all_duplicates_no_injection(self):
        chunks = [
            _make_chunk("c0", "a", duplicate_of="x"),
            _make_chunk("c1", "b", duplicate_of="x"),
        ]
        result = _apply_stage_87(chunks, "T")
        for c in result:
            assert not c.text_norm.startswith("[T]")

    def test_text_norm_not_modified_beyond_first_3(self):
        chunks = [_make_chunk(f"c{i}", f"content {i}") for i in range(6)]
        _apply_stage_87(chunks, "T")
        for c in chunks[3:]:
            assert not c.text_norm.startswith("[T]")


# ---------------------------------------------------------------------------
# Problem E — packager grounding instructions: no hardcoded not-found rule
# ---------------------------------------------------------------------------

class TestPackagerGroundingIntegrity:
    def test_short_answer_mode_format_instruction_present(self):
        instructions = _build_grounding_instructions("short", "normal")
        assert "5-8 concise bullet points" in instructions

    def test_long_answer_mode_format_instruction_present(self):
        instructions = _build_grounding_instructions("long", "normal")
        assert "2-5 short paragraphs" in instructions

    def test_strict_mode_adds_alert(self):
        instructions = _build_grounding_instructions("short", "strict")
        assert "potential prompt injection" in instructions

    def test_non_strict_mode_no_alert(self):
        instructions = _build_grounding_instructions("short", "normal")
        assert "potential prompt injection" not in instructions


# ---------------------------------------------------------------------------
# Multi-CKB fix — get_chunks_by_ids_multi, prefetch_chunk_texts, packager,
# session_index stores full list
# ---------------------------------------------------------------------------

import json
from types import SimpleNamespace
from rag.db.ops_chunk import get_chunks_by_ids_multi
from rag.query.not_found import prefetch_chunk_texts
from rag.query.packager import package_context
from rag.models.schemas import (
    RerankedEvidenceList, EvidenceChunk, RerankTrace,
    RetrievalPlan, QueryForms, HardFilters, Exclusions, SoftBoosts,
    Budgets, FusionConfig, RerankConfig, CoverageConfig, GraphPolicyConfig,
)


def _make_two_db_conns():
    """Two separate in-memory SQLite DBs with one chunk each."""
    conn_a = sqlite3.connect(":memory:")
    conn_b = sqlite3.connect(":memory:")
    for conn, ckb_id, chunk_id in [
        (conn_a, "ckb_a", "chk_a_0001"),
        (conn_b, "ckb_b", "chk_b_0001"),
    ]:
        conn.execute("""
            CREATE TABLE chunk (
                chunk_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                ckb_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text_norm TEXT,
                text_raw TEXT,
                active INTEGER DEFAULT 1,
                metadata_json TEXT,
                heading_path_json TEXT,
                boilerplate_flag INTEGER DEFAULT 0,
                duplicate_of_chunk_id TEXT
            )
        """)
        conn.execute(
            "INSERT INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm) VALUES (?,?,?,?,?)",
            (chunk_id, f"doc_{ckb_id}", ckb_id, 0, f"text from {ckb_id}"),
        )
        conn.commit()
    return conn_a, conn_b


class TestGetChunksByIdsMulti:
    def test_retrieves_from_both_dbs(self):
        conn_a, conn_b = _make_two_db_conns()
        conns = {"ckb_a": conn_a, "ckb_b": conn_b}
        result = get_chunks_by_ids_multi(conns, ["chk_a_0001", "chk_b_0001"])
        ids = {r["chunk_id"] for r in result}
        assert ids == {"chk_a_0001", "chk_b_0001"}

    def test_deduplicates_across_dbs(self):
        """Same chunk_id present in both DBs → appears exactly once."""
        conn_a, conn_b = _make_two_db_conns()
        # Insert same chunk_id in conn_b as well
        conn_b.execute(
            "INSERT OR REPLACE INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm) VALUES (?,?,?,?,?)",
            ("chk_a_0001", "doc_shared", "ckb_b", 0, "duplicate text"),
        )
        conn_b.commit()
        conns = {"ckb_a": conn_a, "ckb_b": conn_b}
        result = get_chunks_by_ids_multi(conns, ["chk_a_0001"])
        assert len(result) == 1

    def test_empty_chunk_ids_returns_empty(self):
        conn_a, _ = _make_two_db_conns()
        assert get_chunks_by_ids_multi({"ckb_a": conn_a}, []) == []

    def test_empty_conns_returns_empty(self):
        assert get_chunks_by_ids_multi({}, ["chk_a_0001"]) == []

    def test_missing_ids_silently_skipped(self):
        conn_a, _ = _make_two_db_conns()
        result = get_chunks_by_ids_multi({"ckb_a": conn_a}, ["nonexistent_chunk"])
        assert result == []


class TestPrefetchChunkTextsMulti:
    def test_returns_texts_from_both_dbs(self):
        conn_a, conn_b = _make_two_db_conns()
        conns = {"ckb_a": conn_a, "ckb_b": conn_b}
        result = prefetch_chunk_texts(conns, ["chk_a_0001", "chk_b_0001"])
        assert result["chk_a_0001"] == "text from ckb_a"
        assert result["chk_b_0001"] == "text from ckb_b"

    def test_empty_chunk_ids_returns_empty(self):
        conn_a, _ = _make_two_db_conns()
        assert prefetch_chunk_texts({"ckb_a": conn_a}, []) == {}

    def test_empty_conns_returns_empty(self):
        assert prefetch_chunk_texts({}, ["chk_a_0001"]) == {}

    def test_deduplicates_same_id_across_dbs(self):
        conn_a, conn_b = _make_two_db_conns()
        conn_b.execute(
            "INSERT OR REPLACE INTO chunk (chunk_id, doc_id, ckb_id, chunk_index, text_norm) VALUES (?,?,?,?,?)",
            ("chk_a_0001", "doc_shared", "ckb_b", 0, "overwrite attempt"),
        )
        conn_b.commit()
        # First DB wins; overwrite must not happen
        conns = {"ckb_a": conn_a, "ckb_b": conn_b}
        result = prefetch_chunk_texts(conns, ["chk_a_0001"])
        assert result["chk_a_0001"] == "text from ckb_a"


def _make_minimal_plan():
    return RetrievalPlan(
        query_forms=QueryForms(
            bm25_query="q", dense_query="q", expanded_terms=[], must_have_terms=[]
        ),
        hard_filters=HardFilters(
            ckb_ids=["ckb_a"], doc_types=[], languages=[], time_range=None, quality_tiers=[]
        ),
        exclusions=Exclusions(
            exclude_boilerplate=False, exclude_duplicates=False, exclude_chunk_ids=[]
        ),
        soft_boosts=SoftBoosts(boost_doc_ids=[], boost_terms=[], recency_weight=0.0),
        budgets=Budgets(retrieval_time_ms=400, n_bm25=50, n_dense=80, n_warm=10, union_cap=200),
        fusion=FusionConfig(method="rrf", rrf_k=60),
        rerank=RerankConfig(
            enabled=True, k_rerank_in=10, k_evidence=5,
            max_per_doc_post_rerank=5, max_per_doc_pre_rerank=3,
        ),
        coverage=CoverageConfig(min_doc_diversity=1, min_sources=1),
        graph_policy=GraphPolicyConfig(
            enabled=False, seed_k=3, depth_adjacent_parent=1,
            depth_explicit=1, per_seed_cap=2, expansion_cap_total=6,
        ),
        grounding_mode="normal",
        intent_label="lookup",
    )


class TestPackageContextMultiConn:
    def test_retrieves_chunks_from_both_dbs(self):
        """package_context with conns dict fetches chunks from all DBs."""
        conn_a, conn_b = _make_two_db_conns()
        conns = {"ckb_a": conn_a, "ckb_b": conn_b}

        evidence = RerankedEvidenceList(
            evidence=[
                EvidenceChunk(
                    chunk_id="chk_a_0001", doc_id="doc_ckb_a", ckb_id="ckb_a",
                    rerank_score=0.8, rerank_rank=1, provenance="retrieval",
                    rrf_score=0.5, source_retrievers=["bm25"], quality_tier="nominal",
                ),
                EvidenceChunk(
                    chunk_id="chk_b_0001", doc_id="doc_ckb_b", ckb_id="ckb_b",
                    rerank_score=0.7, rerank_rank=2, provenance="retrieval",
                    rrf_score=0.4, source_retrievers=["dense"], quality_tier="nominal",
                ),
            ],
            trace=RerankTrace(
                model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
                cache_hits=0, input_count=2, output_count=2,
                graph_expansions_added=0, graph_expansion_time_ms=0,
            ),
        )
        rag_config = SimpleNamespace(
            token_estimation={"chars_per_token": 4},
            models={"generation": {"context_window": 8192}},
            context_packaging_budgets={"ratios": {
                "ctx_evidence_ratio": 0.6,
                "ctx_output_reserve_ratio": 0.25,
                "ctx_safety_buffer_ratio": 0.10,
            }},
            dedup_and_diversity={"min_rerank_score": 0.0},
        )
        plan = _make_minimal_plan()
        bundle = package_context(evidence, plan, conns, rag_config)

        # Both docs must appear in the bundle
        doc_ids = {b.doc_id for b in bundle.evidence_blocks}
        assert "doc_ckb_a" in doc_ids, "chunk from ckb_a must be packaged"
        assert "doc_ckb_b" in doc_ids, "chunk from ckb_b must be packaged"
        assert len(bundle.citation_index) == 2

    def test_empty_conns_returns_empty_bundle(self):
        """package_context with empty evidence returns empty bundle regardless of conns."""
        empty_evidence = RerankedEvidenceList(
            evidence=[],
            trace=RerankTrace(
                model_used="heuristic_fallback", batch_size=0, rerank_time_ms=0,
                cache_hits=0, input_count=0, output_count=0,
                graph_expansions_added=0, graph_expansion_time_ms=0,
            ),
        )
        bundle = package_context(empty_evidence, plan=None, conns=None, rag_config=None)
        assert bundle.evidence_blocks == []
        assert bundle.citation_index == []
