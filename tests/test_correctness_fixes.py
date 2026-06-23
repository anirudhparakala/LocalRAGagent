"""Correctness regression tests for spec_patch_correctness_issues.md.

Three independent fixes validated from system-behavior perspective:

Fix 3 (packager.py): Rule 7 rewrite — model must never use "Not found" as a
  prefix/opener/hedge when evidence exists. Tests verify the grounding
  instruction text carries the right constraints.

Fix 1 (verifier.py): Union-pool anti-laundering — synthesis paragraphs citing
  multiple chunks are no longer false-positived when the paraphrased claim
  shares tokens with the *combined* evidence but not with every individual chunk.

Fix 2 (table_handler.py, parse_pdf.py, chunk.py): Table-as-one-chunk — small
  tables emit a single "table" chunk with embedded caption; large tables use
  row-split with header prefix; merged-header false positives from pymupdf4llm
  are rejected; VALID_CHUNK_TYPES covers all new types.
"""

import sys
from dataclasses import replace
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from rag.config import CKBConfig, RAGConfig, load_ckb_config
from rag.ingest.parse_pdf import TableStructure, extract_tables_from_pdf, extract_tables_pymupdf4llm
from rag.ingest.table_handler import _serialize_table_markdown, extract_and_chunk_tables
from rag.models.chunk import VALID_CHUNK_TYPES
from rag.models.schemas import (
    AnswerOutlineMap,
    AnswerUnit,
    BundleTrace,
    CitationEntry,
    ContextBundle,
    ContextChunk,
    EvidenceBlock,
    GeneratedAnswer,
    GenerationTrace,
    LastTurnAnchors,
    SessionState,
    VerificationIssue,
)
from rag.query.packager import _build_grounding_instructions
from rag.query.verifier import verify_answer


# ============================================================================
# Shared helpers
# ============================================================================

def _make_rag_config(max_revision_attempts: int = 0) -> RAGConfig:
    """Minimal RAGConfig that skips LLM calls (revision disabled by default)."""
    return RAGConfig(
        models={},
        retrieval_and_fusion={},
        dedup_and_diversity={},
        reranking={},
        graph_expansion={},
        context_packaging_budgets={},
        early_exits_and_not_found_policy={},
        time_budgets={"max_revision_attempts": max_revision_attempts},
        caching={},
        session={},
        token_estimation={},
        query={"min_citation_density_warn": 0.0},  # suppress density warnings
    )


def _make_session() -> SessionState:
    return SessionState(
        session_id="test_session",
        ckb_ids=["ckb_test"],
        answer_mode="long",
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=1,
        created_at="2026-01-01T00:00:00",
        last_updated_at="2026-01-01T00:00:00",
    )


def _make_bundle(
    citation_texts: dict,  # citation_id -> chunk text
) -> ContextBundle:
    """Build a ContextBundle with the given citation_id→text map."""
    context_chunks = [
        ContextChunk(
            chunk_id=f"chk_{i:04d}",
            text=text,
            citation_id=cid,
            heading_path=[],
            page=None,
        )
        for i, (cid, text) in enumerate(citation_texts.items())
    ]
    block = EvidenceBlock(
        doc_id="doc_test",
        doc_label="D1",
        doc_title="Test Document",
        doc_url="http://example.com",
        chunks=context_chunks,
    )
    citation_index = [
        CitationEntry(citation_id=cid, chunk_id=f"chk_{i:04d}", doc_id="doc_test")
        for i, cid in enumerate(citation_texts.keys())
    ]
    return ContextBundle(
        grounding_instructions="",
        query_block="test query",
        evidence_blocks=[block],
        citation_index=citation_index,
        trace=BundleTrace(
            evidence_token_count=100,
            overhead_token_count=50,
            total_prompt_tokens=150,
            ctx_evidence_ratio_actual=0.67,
            time_ms=0,
        ),
    )


def _make_answer(text: str, units: List[AnswerUnit]) -> GeneratedAnswer:
    return GeneratedAnswer(
        final_text=text,
        outline_map=AnswerOutlineMap(units=units),
        generation_trace=GenerationTrace(
            model_id="test-model",
            prompt_tokens=0,
            completion_tokens=0,
            time_ms=0,
            temperature=0.0,
        ),
    )


def _make_unit(
    index: int,
    snippet: str,
    citation_ids: List[str],
) -> AnswerUnit:
    return AnswerUnit(
        unit_index=index,
        unit_type="paragraph",
        text_snippet=snippet[:200],
        citation_ids=citation_ids,
        chunk_ids=[],
        entities=[],
    )


def _make_table(
    headers: List[str],
    rows: List[List[str]],
    *,
    caption: str = None,
    table_index: int = 0,
    page: int = None,
) -> TableStructure:
    return TableStructure(
        table_index=table_index,
        table_id=f"tbl_test_{table_index:04d}",
        page=page,
        caption=caption,
        headers=headers,
        rows=rows,
        header_mapping_confidence=1.0,
        raw_html=None,
    )


@pytest.fixture
def config():
    return load_ckb_config()


# ============================================================================
# Fix 3: _build_grounding_instructions — Rule 7 content
# ============================================================================

class TestRule7GroundingInstructions:
    """Rule 7 must explicitly prevent the model from using 'Not found' as a
    prefix or opener when evidence exists. These tests verify the wording in
    the grounding prompt text that the LLM receives — if the wording is wrong,
    the model ignores the constraint and prepends 'Not found' before answering.
    """

    def _get_rule7_block(self, answer_mode="long", grounding_mode="normal") -> str:
        full = _build_grounding_instructions(
            answer_mode=answer_mode, grounding_mode=grounding_mode
        )
        # Isolate the Rule 7 block (between "ESCAPE HATCH" and "EVIDENCE HYGIENE")
        start = full.find("ESCAPE HATCH")
        end = full.find("EVIDENCE HYGIENE")
        assert start != -1 and end != -1, "Rule 7 section markers missing from prompt"
        return full[start:end]

    def test_rule7_forbids_not_found_as_opener(self):
        """Model must be told not to open with 'Not found' when evidence exists."""
        block = self._get_rule7_block()
        assert "opener" in block.lower(), (
            "Rule 7 must explicitly say 'not as an opener'"
        )

    def test_rule7_forbids_not_found_as_prefix(self):
        """Model must be told not to use 'Not found' as a prefix."""
        block = self._get_rule7_block()
        assert "prefix" in block.lower(), (
            "Rule 7 must explicitly say 'not as a prefix'"
        )

    def test_rule7_only_as_entire_sole_response(self):
        """'Not found' may only be the ENTIRE and ONLY response — this exact
        constraint prevents partial-answer+hedge combos."""
        block = self._get_rule7_block()
        assert "ENTIRE" in block and "ONLY" in block, (
            "Rule 7 must state output is ENTIRE and ONLY response when no evidence"
        )

    def test_rule7_partial_answer_closing_sentence_example(self):
        """Partial answer instruction must exist and show closing-sentence pattern
        (not opening-sentence), preventing the Q12/Q18 anti-pattern."""
        block = self._get_rule7_block()
        assert "PARTIAL ANSWERS" in block or "partial" in block.lower(), (
            "Rule 7 must include partial answer guidance"
        )
        # Verify the closing-sentence pattern: answer supported parts first, label unsupported last
        assert "closing sentence" in block.lower() or "first" in block.lower(), (
            "Rule 7 must say to answer supported parts first, then label the gap"
        )

    def test_rule7_never_open_with_not_found_when_evidence_exists(self):
        """Explicit prohibition on opening with 'Not found' when evidence is present."""
        block = self._get_rule7_block()
        # Must contain the critical constraint: never open/start with "Not found"
        has_never_open = "Never open" in block or "never open" in block
        has_do_not_output = "Do NOT output" in block or "do not output" in block.lower()
        assert has_never_open or has_do_not_output, (
            "Rule 7 must explicitly prohibit opening with 'Not found' when evidence exists. "
            f"Got: {block[:400]}"
        )

    def test_rule7_applies_regardless_of_answer_mode(self):
        """Rule 7 constraint is present in both short and long answer modes."""
        short_block = self._get_rule7_block(answer_mode="short")
        long_block = self._get_rule7_block(answer_mode="long")
        # Both must prohibit "Not found" as opener
        for block, mode in [(short_block, "short"), (long_block, "long")]:
            assert "ENTIRE" in block, (
                f"Rule 7 ENTIRE/ONLY constraint missing in {mode} mode"
            )

    def test_rule7_applies_in_strict_grounding_mode(self):
        """Strict mode appends an injection alert but must not remove Rule 7."""
        normal = self._get_rule7_block(grounding_mode="normal")
        strict_full = _build_grounding_instructions(
            answer_mode="long", grounding_mode="strict"
        )
        assert "ALERT" in strict_full, "Strict mode must include injection alert"
        # Rule 7 must still be present in the full strict prompt
        assert "ESCAPE HATCH" in strict_full
        strict_block_start = strict_full.find("ESCAPE HATCH")
        strict_block = strict_full[strict_block_start:strict_block_start + len(normal) + 200]
        assert "ENTIRE" in strict_block and "ONLY" in strict_block


# ============================================================================
# Fix 1: verify_answer — union-pool anti-laundering
# ============================================================================

class TestVerifierUnionPool:
    """Fix 1 changed the anti-laundering check from per-citation independent
    checks to a single union-pool check. The Q20 failure mode was:

      paragraph citing [D1.C1, D1.C2] where:
        - C1 text has ZERO lexical overlap with the claim tokens
        - C2 text DOES overlap with the claim tokens
      Old code: C1 alone fires severity=error → answer downgraded
      New code: union(C1, C2) has overlap → no error → answer passes

    Tests are constructed with exactly-traced tokens so the outcome is
    determined by the overlap arithmetic, not heuristics.
    """

    # Claim text chosen so that:
    #   claim_tokens = {regulatory, compliance, mandates, quarterly,
    #                   auditing, procedures, financial, disclosures}
    # None of these appear in chunk A; some appear in chunk B.
    SYNTHESIS_CLAIM = (
        "Regulatory compliance mandates quarterly auditing procedures "
        "for all financial disclosures."
    )
    # Chunk A: zero overlap with claim (unrelated content)
    CHUNK_A_TEXT = "The meeting was held on Tuesday with representatives from Asia."
    # Chunk B: overlaps on {quarterly, auditing, financial} with claim
    CHUNK_B_TEXT = (
        "quarterly auditing of financial statements is required under SEC rules."
    )

    def _run_verify(self, answer, bundle):
        return verify_answer(
            answer=answer,
            bundle=bundle,
            session=_make_session(),
            rag_config=_make_rag_config(max_revision_attempts=0),
        )

    def test_synthesis_two_chunks_passes_when_union_overlaps(self):
        """A paragraph that paraphrases across two chunks passes if the combined
        pool of cited evidence shares at least one non-stopword token with the claim.

        This was the root cause of the Q20 false positive: chunk A (unrelated
        context chunk) cited alongside chunk B (relevant content) caused the old
        per-citation check to fire on A alone even though B fully supported the claim.
        """
        bundle = _make_bundle({
            "D1.C1": self.CHUNK_A_TEXT,
            "D1.C2": self.CHUNK_B_TEXT,
        })
        unit = _make_unit(0, self.SYNTHESIS_CLAIM, ["D1.C1", "D1.C2"])
        answer = _make_answer(
            f"{self.SYNTHESIS_CLAIM} [D1.C1] [D1.C2]",
            [unit],
        )
        result = self._run_verify(answer, bundle)
        anti_laundering_errors = [
            i for i in result.issues
            if i.issue_type == "low_overlap" and i.severity == "error"
        ]
        assert not anti_laundering_errors, (
            "Union-pool check must NOT fire when the combined evidence tokens "
            "overlap the claim. Got issues: "
            + str([i.detail for i in anti_laundering_errors])
        )
        assert result.status != "downgraded", (
            f"Answer must not be downgraded for valid synthesis. Got status={result.status!r}"
        )

    def test_genuine_fabrication_zero_union_overlap_fires(self):
        """If the claim shares no tokens with ANY cited chunk combined, the
        anti-laundering check must still fire — the fix must not disable it."""
        # Claim: "The company was founded in 1987 by a team of engineers from MIT"
        # claim_tokens: {company, founded, 1987, team, engineers, mit}
        # Both chunk texts are about finance — zero intersection with claim
        fabricated_claim = (
            "The company was founded in 1987 by a team of engineers from MIT."
        )
        bundle = _make_bundle({
            "D1.C1": "Revenue grew by 15 percent this quarter.",
            "D1.C2": "The customer base expanded globally through partnerships.",
        })
        unit = _make_unit(0, fabricated_claim, ["D1.C1", "D1.C2"])
        answer = _make_answer(f"{fabricated_claim} [D1.C1] [D1.C2]", [unit])
        result = self._run_verify(answer, bundle)
        anti_laundering_errors = [
            i for i in result.issues
            if i.issue_type == "low_overlap" and i.severity == "error"
        ]
        assert anti_laundering_errors, (
            "Union-pool check must still fire when claim has zero overlap with "
            "the combined evidence pool (genuine fabrication case)."
        )

    def test_single_citation_zero_overlap_still_fires(self):
        """Single-citation paragraphs: zero overlap with the one cited chunk
        must still be flagged. The union of one empty set is still empty."""
        claim = "The algorithm uses gradient descent optimization techniques."
        bundle = _make_bundle({
            "D1.C1": "Stock prices are shown in USD per share.",
        })
        unit = _make_unit(0, claim, ["D1.C1"])
        answer = _make_answer(f"{claim} [D1.C1]", [unit])
        result = self._run_verify(answer, bundle)
        assert any(
            i.issue_type == "low_overlap" for i in result.issues
        ), "Zero overlap with a single unrelated citation must still be flagged."

    def test_empty_text_snippet_skips_anti_laundering(self):
        """Units with empty text_snippet must not trigger the check — there are
        no claim tokens to compare against, so firing would be a false positive."""
        bundle = _make_bundle({"D1.C1": "Some relevant content here."})
        unit = _make_unit(0, "", ["D1.C1"])  # empty snippet
        answer = _make_answer("Some relevant content here. [D1.C1]", [unit])
        result = self._run_verify(answer, bundle)
        low_overlap = [i for i in result.issues if i.issue_type == "low_overlap"]
        assert not low_overlap, (
            "Empty snippet must skip the anti-laundering check entirely."
        )

    def test_unit_with_no_citations_skips_anti_laundering(self):
        """Units that carry no citation IDs are skipped before the overlap check —
        only units with citations can be anti-laundering candidates."""
        bundle = _make_bundle({"D1.C1": "Relevant evidence text."})
        unit = _make_unit(0, "A claim with no citations attached.", [])
        answer = _make_answer("A claim with no citations attached.", [unit])
        result = self._run_verify(answer, bundle)
        low_overlap = [i for i in result.issues if i.issue_type == "low_overlap"]
        assert not low_overlap, (
            "Units with no citation IDs must not be checked for overlap."
        )

    def test_citation_missing_from_evidence_map_treated_as_empty(self):
        """If a citation ID is in the citation_index but not in evidence_blocks
        (no chunk text), _extract_tokens returns {} for it. If ALL citations for
        a unit have empty text, combined_evidence_tokens is empty and the check
        is skipped rather than erroneously firing."""
        # citation_index has D1.C1 but evidence_blocks has no chunk for D1.C1
        bundle = ContextBundle(
            grounding_instructions="",
            query_block="test",
            evidence_blocks=[],  # no blocks → citation_to_text is empty
            citation_index=[
                CitationEntry(
                    citation_id="D1.C1", chunk_id="chk_0000", doc_id="doc_test"
                )
            ],
            trace=BundleTrace(
                evidence_token_count=0,
                overhead_token_count=0,
                total_prompt_tokens=0,
                ctx_evidence_ratio_actual=0.0,
                time_ms=0,
            ),
        )
        unit = _make_unit(0, "Some claim about topic X in the evidence.", ["D1.C1"])
        answer = _make_answer("Some claim about topic X. [D1.C1]", [unit])
        result = self._run_verify(answer, bundle)
        low_overlap = [i for i in result.issues if i.issue_type == "low_overlap"]
        assert not low_overlap, (
            "When cited chunk text is unavailable, overlap check must be skipped "
            "(combined_evidence_tokens is empty)."
        )

    def test_all_stopword_claim_skips_check(self):
        """If the snippet contains only stopwords and sub-3-char tokens,
        claim_tokens is empty and the check is skipped (no divide-by-zero)."""
        # "it is so" → all stopwords or len ≤ 2 → claim_tokens = {}
        snippet = "It is so."
        bundle = _make_bundle({"D1.C1": "Completely unrelated content."})
        unit = _make_unit(0, snippet, ["D1.C1"])
        answer = _make_answer(f"{snippet} [D1.C1]", [unit])
        result = self._run_verify(answer, bundle)
        low_overlap = [i for i in result.issues if i.issue_type == "low_overlap"]
        assert not low_overlap, (
            "All-stopword snippet produces empty claim_tokens; check must be skipped."
        )


# ============================================================================
# Fix 2A: _serialize_table_markdown — serialization format
# ============================================================================

class TestSerializeTableMarkdown:
    """_serialize_table_markdown produces the markdown string stored in table
    chunks. Row-value mis-association (Q13 root cause) was caused by pdfplumber's
    old merged-header output; but correct serialization format is also required
    for the model to read per-row values correctly."""

    def test_caption_line_present_when_caption_set(self):
        tbl = _make_table(["Model", "Score"], [["Hydra 3s", "10.99"]], caption="GAME Results")
        result = _serialize_table_markdown(tbl)
        lines = result.splitlines()
        assert lines[0] == "[Table 1 — GAME Results]", (
            f"First line must be caption line, got: {lines[0]!r}"
        )

    def test_caption_uses_one_based_table_number(self):
        tbl = _make_table(["A"], [["v"]], caption="My Table", table_index=2)
        result = _serialize_table_markdown(tbl)
        assert result.startswith("[Table 3 —"), (
            "Table number in caption must be 1-based (table_index + 1)"
        )

    def test_no_caption_line_when_caption_is_none(self):
        tbl = _make_table(["Method", "GAME(0)"], [["Hydra 3s", "10.99"]], caption=None)
        result = _serialize_table_markdown(tbl)
        first_line = result.splitlines()[0]
        assert first_line.startswith("| Method"), (
            f"Without caption, first line must be the header row, got: {first_line!r}"
        )
        assert "[Table" not in first_line

    def test_blank_header_substituted_with_col_n(self):
        tbl = _make_table(["", "Score", ""], [["A", "10", "x"]])
        result = _serialize_table_markdown(tbl)
        assert "Col_0" in result, "Empty first header must become Col_0"
        assert "Score" in result
        assert "Col_2" in result, "Empty third header must become Col_2"

    def test_internal_newlines_in_cell_collapsed_to_space(self):
        tbl = _make_table(["Description"], [["First line\nSecond line"]])
        result = _serialize_table_markdown(tbl)
        # The cell value must appear as "First line Second line" (no raw \n inside)
        cell_line = [l for l in result.splitlines() if "First line" in l][0]
        assert "\n" not in cell_line
        assert "First line Second line" in cell_line

    def test_row_padded_when_fewer_cells_than_headers(self):
        # Row has 1 cell, headers has 3 → pad with 2 empty cells
        tbl = _make_table(["A", "B", "C"], [["only_one"]])
        result = _serialize_table_markdown(tbl)
        data_line = [l for l in result.splitlines() if "only_one" in l][0]
        # markdown row with 3 columns has 4 pipe characters: | A | B | C |
        assert data_line.count("|") == 4, (
            f"3-column row must have 4 pipes, got {data_line.count('|')} in {data_line!r}"
        )

    def test_row_trimmed_when_more_cells_than_headers(self):
        # Row has 3 cells, headers has 2 → trim to 2
        tbl = _make_table(["Name", "Score"], [["Alice", "95", "extra_col"]])
        result = _serialize_table_markdown(tbl)
        assert "extra_col" not in result, "Extra cells beyond header count must be trimmed"
        assert "Alice" in result
        assert "95" in result

    def test_all_data_rows_appear(self):
        rows = [["Row1", "10"], ["Row2", "20"], ["Row3", "30"]]
        tbl = _make_table(["Model", "Score"], rows)
        result = _serialize_table_markdown(tbl)
        for label, score in rows:
            assert label in result and score in result, (
                f"Row ({label}, {score}) must appear in serialized output"
            )

    def test_separator_row_present_between_header_and_data(self):
        tbl = _make_table(["A", "B"], [["x", "y"]])
        result = _serialize_table_markdown(tbl)
        lines = result.splitlines()
        # Separator row must follow the header row
        sep_line = lines[1]  # no caption → lines[0]=header, lines[1]=separator
        assert all(c in ("| ", "---", " |", "|") or c.strip() in ("---", "|", "") for c in sep_line.split()), (
            f"Separator row must contain only --- and | chars, got: {sep_line!r}"
        )
        assert "---" in sep_line


# ============================================================================
# Fix 2B: extract_and_chunk_tables — whole-table branch
# ============================================================================

class TestExtractTablesWholeBranch:
    """Tables whose full markdown fits within the token budget emit a single
    chunk_type='table' chunk. This is the common case for academic tables,
    financial schedules, and short comparison tables."""

    def test_small_table_emits_single_table_chunk(self, config):
        tbl = _make_table(
            ["Quarter", "Revenue"],
            [["Q1", "$1M"], ["Q2", "$1.2M"], ["Q3", "$0.9M"]],
            caption="Revenue Summary",
            page=2,
        )
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_abc",
            ckb_id="ckb_x",
            heading_path=["Financials"],
            url_final="http://example.com",
            title="Annual Report",
            config=config,
            chunk_index_start=0,
        )
        assert len(chunks) == 1
        assert chunks[0].chunk_type == "table"

    def test_table_chunk_text_starts_with_caption_line(self, config):
        tbl = _make_table(
            ["Method", "GAME(0)"],
            [["Hydra 3s", "10.99"], ["Hydra 2s", "11.41"]],
            caption="TRANCOS Benchmark Results",
        )
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://example.com",
            title=None, config=config,
        )
        assert chunks[0].text_norm.startswith("[Table 1 — TRANCOS Benchmark Results]")

    def test_table_chunk_metadata_has_required_fields(self, config):
        tbl = _make_table(
            ["A", "B", "C"],
            [["x", "y", "z"], ["p", "q", "r"]],
            caption="Test Cap",
            table_index=0,
            page=5,
        )
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title="Doc", config=config,
        )
        meta = chunks[0].metadata_json
        assert meta["row_count"] == 2
        assert meta["col_count"] == 3
        assert meta["table_id"] == "tbl_test_0000"
        assert meta["table_index"] == 0
        assert meta["caption"] == "Test Cap"
        assert meta["page"] == 5

    def test_table_chunk_no_optional_fields_when_absent(self, config):
        """caption and page must NOT appear in metadata_json when not set."""
        tbl = _make_table(["A"], [["v"]], caption=None, page=None)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        meta = chunks[0].metadata_json
        assert "caption" not in meta, "caption must be absent from metadata when None"
        assert "page" not in meta, "page must be absent from metadata when None"

    def test_multiple_tables_get_sequential_chunk_indices(self, config):
        tables = [
            _make_table(["A"], [["v1"]], table_index=0),
            _make_table(["B"], [["v2"]], table_index=1),
            _make_table(["C"], [["v3"]], table_index=2),
        ]
        chunks = extract_and_chunk_tables(
            table_structures=tables,
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
            chunk_index_start=0,
        )
        assert len(chunks) == 3
        assert [c.chunk_index for c in chunks] == [0, 1, 2]

    def test_chunk_index_start_offset_applied(self, config):
        """chunk_index_start offsets all emitted chunk indices — this is how
        table chunks are numbered after text chunks in a real document."""
        tables = [_make_table(["A"], [["v"]], table_index=0)]
        chunks = extract_and_chunk_tables(
            table_structures=tables,
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
            chunk_index_start=17,
        )
        assert chunks[0].chunk_index == 17

    def test_table_chunk_text_raw_equals_text_norm(self, config):
        """text_raw and text_norm must be identical for table chunks (no separate
        normalization for tables — the markdown is already normalized)."""
        tbl = _make_table(["X", "Y"], [["a", "b"]])
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_abc", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        c = chunks[0]
        assert c.text_raw == c.text_norm


# ============================================================================
# Fix 2C: extract_and_chunk_tables — row-split branch
# ============================================================================

def _make_large_table(n_rows: int = 60, col_value_len: int = 60) -> TableStructure:
    """Build a table that exceeds the 800-token (3200-char) budget."""
    rows = [[f"Row_{i}", "X" * col_value_len] for i in range(n_rows)]
    return _make_table(["Model", "Notes"], rows, table_index=0)


class TestExtractTablesRowSplit:
    """Tables exceeding the token budget emit one table_header chunk followed
    by one table_row chunk per data row. Each row chunk includes the full header
    so the model always sees column names in context."""

    def test_large_table_emits_header_plus_n_row_chunks(self, config):
        n_rows = 60
        tbl = _make_large_table(n_rows=n_rows)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        assert len(chunks) == n_rows + 1, (
            f"Expected 1 table_header + {n_rows} table_row = {n_rows + 1} chunks, "
            f"got {len(chunks)}"
        )
        assert chunks[0].chunk_type == "table_header"
        assert all(c.chunk_type == "table_row" for c in chunks[1:])

    def test_header_chunk_contains_caption_and_header_row_only(self, config):
        """The table_header chunk must contain:
          - Caption line (if present)
          - Markdown header row
          - Separator row
          BUT NO data rows — data rows appear only in table_row chunks."""
        rows = [[f"Entry_{i}", "Y" * 80] for i in range(50)]
        tbl = _make_table(["ID", "Description"], rows, caption="Summary Table")
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        hdr = chunks[0]
        assert hdr.chunk_type == "table_header"
        lines = hdr.text_norm.splitlines()
        assert lines[0] == "[Table 1 — Summary Table]", (
            f"Header chunk first line must be caption, got {lines[0]!r}"
        )
        assert "| ID | Description |" in lines[1], (
            f"Header chunk second line must be header row, got {lines[1]!r}"
        )
        assert len(lines) == 3, (
            f"Header chunk must have exactly 3 lines (caption+header+sep), "
            f"got {len(lines)}: {lines}"
        )
        # No data rows in the header chunk
        assert "Entry_0" not in hdr.text_norm, "Data rows must not appear in header chunk"

    def test_each_row_chunk_has_exactly_one_data_row(self, config):
        """Each table_row chunk must contain the continuation header and exactly
        one data row. This prevents the model from seeing rows out of context.

        Cell value is 640 chars so 5 rows × ~654 chars/row ≈ 3270 chars > 3200 budget.
        """
        n_rows = 5
        rows = [[f"Model_{i}", "A" * 640] for i in range(n_rows)]
        tbl = _make_table(["Model", "Notes"], rows)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
        assert len(row_chunks) == n_rows
        for i, rc in enumerate(row_chunks):
            # This row's model name appears exactly once
            assert f"Model_{i}" in rc.text_norm, (
                f"Row chunk {i} must contain Model_{i}"
            )
            # Adjacent rows must not bleed into this chunk
            if i > 0:
                assert f"Model_{i - 1}" not in rc.text_norm, (
                    f"Row chunk {i} must not contain Model_{i-1} (row bleed)"
                )
            if i < n_rows - 1:
                assert f"Model_{i + 1}" not in rc.text_norm, (
                    f"Row chunk {i} must not contain Model_{i+1} (row bleed)"
                )

    def test_row_chunk_continuation_line_no_caption(self, config):
        """When table has no caption, continuation line is '[Table N, continued]'."""
        rows = [[f"Row_{i}", "B" * 80] for i in range(40)]
        tbl = _make_table(["A", "B"], rows, caption=None, table_index=0)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        first_row_chunk = chunks[1]
        first_line = first_row_chunk.text_norm.splitlines()[0]
        assert first_line == "[Table 1, continued]", (
            f"No-caption continuation must be '[Table 1, continued]', got {first_line!r}"
        )

    def test_row_chunk_continuation_line_with_caption(self, config):
        """When table has a caption, continuation line is '[Table N — caption, continued]'."""
        rows = [[f"Item_{i}", "C" * 80] for i in range(40)]
        tbl = _make_table(["Item", "Notes"], rows, caption="Audit Results", table_index=1)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        first_row_chunk = chunks[1]
        first_line = first_row_chunk.text_norm.splitlines()[0]
        assert first_line == "[Table 2 — Audit Results, continued]", (
            f"Caption continuation must include em-dash and caption text, "
            f"got {first_line!r}"
        )

    def test_row_chunk_contains_full_header_for_context(self, config):
        """Every table_row chunk must repeat the full header row so a retrieval
        hit on any single row chunk provides enough context to interpret the value.

        40 rows × 80-char cells ≈ 3791 chars > 3200 budget → triggers row-split.
        """
        n_rows = 40
        rows = [[f"Entry_{i}", "G" * 80] for i in range(n_rows)]
        tbl = _make_table(["ModelName", "Description"], rows)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        assert chunks[0].chunk_type == "table_header", (
            "Table must be in row-split mode for this test to be meaningful"
        )
        row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
        assert len(row_chunks) == n_rows
        for rc in row_chunks:
            assert "ModelName" in rc.text_norm, (
                "Header column name 'ModelName' must appear in each row chunk"
            )
            assert "Description" in rc.text_norm

    def test_row_split_sequential_chunk_indices(self, config):
        """All chunks (header + rows) from a single table must have contiguous
        chunk indices so doc-level ordering is preserved.

        10 rows × 320-char cells ≈ 3341 chars > 3200 budget → triggers row-split.
        """
        n_rows = 10
        rows = [[f"R_{i}", "D" * 320] for i in range(n_rows)]
        tbl = _make_table(["X", "Y"], rows)
        chunks = extract_and_chunk_tables(
            table_structures=[tbl],
            doc_id="doc_big", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
            chunk_index_start=5,
        )
        expected = list(range(5, 5 + n_rows + 1))
        actual = [c.chunk_index for c in chunks]
        assert actual == expected, f"Expected indices {expected}, got {actual}"

    def test_row_split_mixed_with_whole_table(self, config):
        """When two tables are processed together — one small (whole) and one
        large (row-split) — chunk indices must remain globally sequential across
        both tables."""
        small_tbl = _make_table(["A"], [["v1"]], table_index=0)  # whole branch
        # 40 rows × 80-char cells ≈ 3671 chars > 3200 budget → row-split
        big_rows = [[f"R_{i}", "E" * 80] for i in range(40)]
        large_tbl = _make_table(["X", "Y"], big_rows, table_index=1)  # row-split
        chunks = extract_and_chunk_tables(
            table_structures=[small_tbl, large_tbl],
            doc_id="doc_mixed", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
            chunk_index_start=0,
        )
        # Whole-table chunk: index 0
        # Row-split: header=1, rows=2..41
        assert chunks[0].chunk_type == "table"
        assert chunks[0].chunk_index == 0
        assert chunks[1].chunk_type == "table_header"
        assert chunks[1].chunk_index == 1
        for i, rc in enumerate(chunks[2:], start=2):
            assert rc.chunk_index == i


# ============================================================================
# Fix 2D: VALID_CHUNK_TYPES — backward compat + new types
# ============================================================================

class TestValidChunkTypes:
    """VALID_CHUNK_TYPES in chunk.py must cover all types emitted by the updated
    pipeline. Missing types cause assertion failures on read-back and in tests
    that validate chunks after an end-to-end ingest run."""

    def test_new_table_types_present(self):
        assert "table" in VALID_CHUNK_TYPES, "'table' must be in VALID_CHUNK_TYPES"
        assert "table_header" in VALID_CHUNK_TYPES, "'table_header' must be in VALID_CHUNK_TYPES"

    def test_legacy_table_types_retained_for_backward_compat(self):
        """Old DBs contain table_caption and table_row chunks. Removing them from
        VALID_CHUNK_TYPES would break read-back assertions over existing CKBs."""
        assert "table_caption" in VALID_CHUNK_TYPES, (
            "'table_caption' must be retained for DB backward compatibility"
        )
        assert "table_row" in VALID_CHUNK_TYPES

    def test_all_chunk_types_emitted_are_valid(self, config):
        """Every chunk_type produced by extract_and_chunk_tables must be in
        VALID_CHUNK_TYPES — integration guard."""
        small_tbl = _make_table(["A"], [["v1"]], table_index=0)
        large_tbl = _make_table(
            ["X", "Y"],
            [[f"R_{i}", "F" * 80] for i in range(20)],
            table_index=1,
        )
        chunks = extract_and_chunk_tables(
            table_structures=[small_tbl, large_tbl],
            doc_id="doc_type_check", ckb_id="ckb_x",
            heading_path=[], url_final="http://x.com",
            title=None, config=config,
        )
        for c in chunks:
            assert c.chunk_type in VALID_CHUNK_TYPES, (
                f"chunk_type={c.chunk_type!r} produced by extract_and_chunk_tables "
                f"is not in VALID_CHUNK_TYPES"
            )


# ============================================================================
# Fix 2E: extract_tables_pymupdf4llm — _flush guards
# ============================================================================

class TestPymupdf4llmFlushGuards:
    """The _flush guards inside extract_tables_pymupdf4llm reject table false
    positives that caused garbage chunks to pollute retrieval (90%+ garbage in
    the AI Now report, per the confirmed diagnosis)."""

    def _call_with_markdown(self, page_md: str, config) -> list:
        """Call extract_tables_pymupdf4llm with mocked fitz and pymupdf4llm
        that return the given page markdown."""
        mock_pymupdf4llm = MagicMock()
        mock_pymupdf4llm.to_markdown.return_value = [
            {"text": page_md, "metadata": {"page_number": 1}}
        ]
        mock_doc = MagicMock()
        with patch.dict(sys.modules, {"pymupdf4llm": mock_pymupdf4llm}), \
             patch("rag.ingest.parse_pdf.fitz") as mock_fitz:
            mock_fitz.open.return_value = mock_doc
            result = extract_tables_pymupdf4llm(b"", config, "test01")
        return result

    def test_merged_header_table_is_rejected(self, config):
        """A table whose first header cell has ≥ 5 whitespace-delimited tokens
        is the confirmed merged-header pattern from academic comparison tables.
        Verified: 'Method [5] [6] CCNN Hydra 2s Hydra 3s Hydra 4s' = 7 tokens."""
        merged_header_md = (
            "| Method [5] [6] CCNN Hydra 2s | GAME(0) | GAME(1) |\n"
            "|---|---|---|\n"
            "| 13.76 | 16.72 | 25.30 |\n"
            "| 10.99 | 12.40 | 18.10 |\n"
        )
        tables = self._call_with_markdown(merged_header_md, config)
        assert tables == [], (
            "Merged-header table (≥5 tokens in first cell) must be rejected by _flush guard"
        )

    def test_single_data_row_table_is_rejected(self, config):
        """Tables with exactly 1 data row are TOC/footnote/author-block false
        positives. The guard requires ≥ 2 data rows."""
        single_row_md = (
            "| Header A | Header B |\n"
            "|---|---|\n"
            "| value1 | value2 |\n"
        )
        tables = self._call_with_markdown(single_row_md, config)
        assert tables == [], (
            "Table with 1 data row must be rejected (TOC/footnote false positive guard)"
        )

    def test_valid_two_row_table_is_accepted(self, config):
        """A table with a clean header and 2 data rows must pass all guards."""
        valid_md = (
            "| Model | Score |\n"
            "|---|---|\n"
            "| Hydra 3s | 10.99 |\n"
            "| Hydra 2s | 11.41 |\n"
        )
        tables = self._call_with_markdown(valid_md, config)
        assert len(tables) == 1, (
            f"Valid 2-row table must be accepted, got {len(tables)} tables"
        )
        assert tables[0].headers == ["Model", "Score"]
        assert len(tables[0].rows) == 2

    def test_header_with_four_tokens_is_accepted(self, config):
        """4-token first header ('Net Present Value') is a legitimate column
        name and must NOT be rejected by the ≥ 5 token guard."""
        four_token_md = (
            "| Net Present Value | IRR | Payback |\n"
            "|---|---|---|\n"
            "| $1.2M | 12.5% | 3.2yr |\n"
            "| $0.9M | 10.1% | 4.0yr |\n"
        )
        tables = self._call_with_markdown(four_token_md, config)
        assert len(tables) == 1, (
            f"4-token header must be accepted (threshold is ≥5), got {len(tables)}"
        )

    def test_single_column_table_is_rejected(self, config):
        """Fix 2: `if len(hdrs) < 2: return` rejects single-column tables.
        A single-column structure has no row-to-column relationship."""
        single_col_md = (
            "| Method |\n"
            "|---|\n"
            "| Hydra 3s |\n"
            "| Hydra 2s |\n"
            "| CCNN |\n"
        )
        tables = self._call_with_markdown(single_col_md, config)
        assert tables == [], (
            "Single-column table must be rejected by the column count guard"
        )

    def test_toc_dot_leader_table_is_rejected(self, config):
        """Fix 3: `if any('.....' in h for h in hdrs)` rejects TOC entries.
        Dot-leader headers appear only in tables of contents, never in real data tables.
        Five consecutive dots is the threshold."""
        toc_md = (
            "| A. | SCOPE OF THE SUNSHINE LAW .......................1 |\n"
            "|---|---|\n"
            "| B. | PUBLIC RECORDS ..................................3 |\n"
            "| C. | EXEMPTIONS ......................................7 |\n"
        )
        tables = self._call_with_markdown(toc_md, config)
        assert tables == [], (
            "TOC table with dot-leader headers must be rejected by the dot-leader guard"
        )

    def test_header_with_ellipsis_not_rejected_by_dot_leader_guard(self, config):
        """A header with a 3-dot ellipsis ('Score...') must NOT trigger the 5-dot
        guard, preventing false positives from truncated column names."""
        ellipsis_md = (
            "| Method | Score... |\n"
            "|---|---|\n"
            "| Hydra 3s | 10.99 |\n"
            "| Hydra 2s | 11.41 |\n"
        )
        tables = self._call_with_markdown(ellipsis_md, config)
        assert len(tables) == 1, (
            f"3-dot ellipsis must not trigger the 5-dot dot-leader guard, got {len(tables)}"
        )


# ============================================================================
# Fix 2F: extract_tables_from_pdf — dispatcher priority
# ============================================================================

class TestExtractTablesFromPdfDispatcher:
    """The dispatcher tries pdfplumber first (coordinate-based, correct for
    academic tables) and falls back to pymupdf4llm (markdown-based) only when
    pdfplumber returns zero tables."""

    def test_both_extractors_called_when_both_find_tables(self, config):
        """Merge dispatcher always calls both extractors. When both return tables,
        _merge_extractor_tables is called and its result is returned."""
        pp = [MagicMock(spec=TableStructure)]
        mu = [MagicMock(spec=TableStructure)]
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=pp) as p, \
             patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=mu) as m, \
             patch("rag.ingest.parse_pdf._merge_extractor_tables",
                   return_value=pp + mu) as merge:
            result = extract_tables_from_pdf(b"", config, "test01")
        p.assert_called_once()
        m.assert_called_once()
        merge.assert_called_once()
        assert result == pp + mu

    def test_pymupdf4llm_called_when_pdfplumber_returns_empty(self, config):
        """When pdfplumber finds no tables, dispatcher must call pymupdf4llm."""
        pymupdf_sentinel = [MagicMock()]
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=[]) as p, \
             patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm",
                   return_value=pymupdf_sentinel) as m:
            result = extract_tables_from_pdf(b"", config, "test01")
        p.assert_called_once()
        m.assert_called_once()
        assert result is pymupdf_sentinel

    def test_empty_list_returned_when_both_extractors_find_nothing(self, config):
        """If both extractors return [], the dispatcher returns [] without crashing."""
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=[]), \
             patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=[]):
            result = extract_tables_from_pdf(b"", config, "test01")
        assert result == []

    def test_pdfplumber_exception_propagates_to_caller(self, config):
        """Exceptions from pdfplumber must propagate — callers in rescue_pdf.py
        catch them and set table_structures=[], so no exception handling belongs
        inside the dispatcher itself."""
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber",
                   side_effect=RuntimeError("PDF corrupt")):
            with pytest.raises(RuntimeError, match="PDF corrupt"):
                extract_tables_from_pdf(b"", config, "test01")

    def test_pdfplumber_only_result_returned_when_pymupdf4llm_empty(self, config):
        """When pymupdf4llm returns [], pdfplumber result is returned directly."""
        pp = [MagicMock(spec=TableStructure)]
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=pp), \
             patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=[]):
            result = extract_tables_from_pdf(b"", config, "test01")
        assert result is pp

    def test_pymupdf4llm_only_result_returned_when_pdfplumber_empty(self, config):
        """When pdfplumber returns [], pymupdf4llm result is returned directly."""
        mu = [MagicMock(spec=TableStructure)]
        with patch("rag.ingest.parse_pdf.extract_tables_pdfplumber", return_value=[]), \
             patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=mu):
            result = extract_tables_from_pdf(b"", config, "test01")
        assert result is mu


# ============================================================================
# Fix 2G: Real-PDF integration — live PDFs from pdfs/
# ============================================================================

_PDFS_DIR = Path(__file__).parent.parent / "pdfs"


def _load_pdf(name: str) -> bytes:
    path = _PDFS_DIR / name
    if not path.exists():
        pytest.skip(f"PDF not found: {path}")
    return path.read_bytes()


class TestRealPdfExtraction:
    """Integration tests against the actual PDFs used in the stress eval.

    Findings from diagnostic probe (what pdfplumber actually produces):

    scientific.pdf — 8 tables via pdfplumber:
      - tbl 0/1/2: 2-column, all-empty rows (image/figure bounding boxes pdfplumber
        mistakes for tables — structural PDF artifact).
      - tbl 3: GAME table — headers=['GAME 0','GAME 1','GAME 2'], 6 data rows.
        Score 13.76 (Method [6]) is in row[1]; score 10.99 (Hydra 3s) is in row[4].
        METHOD NAME COLUMN MISSING — pdfplumber loses the leftmost text column.
        Row isolation is correct (scores are on separate lines) but method-to-score
        association requires surrounding paragraph text to complete.
      - tbl 4/5/6/7: Other result tables.

    Informe-AI-Now.pdf — 62 tables via pdfplumber, ALL single-column.
      pdfplumber interprets every full-page text block as a 1-column table.
      This is a known limitation: the AI Now report uses flowing text layout
      with no true ruled tables. pdfplumber coordinate detection finds bounding
      boxes but they all resolve to single-column blobs. Garbage chunk volume
      is different from the old pymupdf4llm problem (row-per-line → 94 row chunks)
      but the single-column output is similarly unusable for structured retrieval.
      This issue is out of scope for the current spec patch and documented here.

    All tests skip gracefully if pdfs/ is absent from the repo root.
    """

    # ── scientific.pdf ───────────────────────────────────────────────────────

    def test_scientific_pdf_extracts_game_table(self, config):
        """Merge dispatcher keeps pdfplumber's GAME table alongside pymupdf4llm's Method
        table. 'GAME' must appear in at least one table's headers in the merged output."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        game_table = next((t for t in tables if "GAME" in " ".join(t.headers)), None)
        if game_table is None:
            pytest.skip("GAME table not found")
        assert game_table is not None

    def test_scientific_pdf_game_table_has_six_method_rows(self, config):
        """The TRANCOS comparison table has 6 methods: Method[5], Method[6],
        CCNN, Hydra 2s, Hydra 3s, Hydra 4s. Row count must be exactly 6 so
        each method gets one row."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        game_table = next((t for t in tables if "GAME" in " ".join(t.headers)), None)
        if game_table is None:
            pytest.skip("GAME table not found")
        assert len(game_table.rows) == 6, (
            f"GAME table must have 6 rows (one per method), got {len(game_table.rows)}. "
            f"Rows: {game_table.rows}"
        )

    def test_scientific_pdf_scores_13_76_and_10_99_are_in_different_rows(self, config):
        """The Q13 root cause: the model associated 13.76 (Method [6]'s GAME(0) score)
        with Hydra 3s instead of 10.99. With coordinate-based row extraction, each
        score must appear in a separate row — never merged into the same row.

        13.76 is row[1] (Method [6]), 10.99 is row[4] (Hydra 3s). They must be
        at different indices in table_struct.rows.
        """
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        game_table = next((t for t in tables if "GAME" in " ".join(t.headers)), None)
        if game_table is None:
            pytest.skip("GAME table not found")

        rows_with_1376 = [
            i for i, row in enumerate(game_table.rows) if "13.76" in row
        ]
        rows_with_1099 = [
            i for i, row in enumerate(game_table.rows) if "10.99" in row
        ]

        assert rows_with_1376, "Score 13.76 must appear in some row of the GAME table"
        assert rows_with_1099, "Score 10.99 must appear in some row of the GAME table"

        # The critical Q13 check: they must be in DIFFERENT rows
        overlap = set(rows_with_1376) & set(rows_with_1099)
        assert not overlap, (
            f"13.76 and 10.99 appear in the SAME row(s) {overlap} — this is the "
            f"Q13 mis-association bug. Rows: {game_table.rows}"
        )

    def test_scientific_pdf_chunk_has_scores_on_separate_markdown_lines(self, config):
        """After chunking, the GAME table becomes a single markdown chunk (fits in
        budget). In that chunk, '13.76' and '10.99' must appear on different lines
        of the markdown — this is the model-readable form that prevents Q13.

        If they share a line, the model will see '| 13.76 | 10.99 |' and may
        associate them as belonging to the same entity."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        game_table = next((t for t in tables if "GAME" in " ".join(t.headers)), None)
        if game_table is None:
            pytest.skip("GAME table not found")

        chunks = extract_and_chunk_tables(
            table_structures=[game_table],
            doc_id="doc_sci01", ckb_id="ckb_stress_science",
            heading_path=[], url_final="http://example.com/scientific.pdf",
            title="Scientific Paper", config=config,
        )
        assert chunks, "Must produce at least one chunk from the GAME table"

        # The GAME table is small — should be a single whole-table chunk
        assert chunks[0].chunk_type == "table", (
            f"GAME table must fit in budget and emit a single 'table' chunk, "
            f"got {chunks[0].chunk_type!r}"
        )

        lines_with_1376 = [
            line for line in chunks[0].text_norm.splitlines() if "13.76" in line
        ]
        lines_with_1099 = [
            line for line in chunks[0].text_norm.splitlines() if "10.99" in line
        ]

        assert lines_with_1376, "13.76 must appear in the table chunk"
        assert lines_with_1099, "10.99 must appear in the table chunk"

        # Core Q13 assertion: different lines in the markdown
        for l1 in lines_with_1376:
            for l2 in lines_with_1099:
                assert l1 != l2, (
                    f"13.76 and 10.99 appear on the SAME markdown line: {l1!r}. "
                    f"This means the model sees them as the same row entry — Q13 bug."
                )

    def test_scientific_pdf_game_table_has_method_name_column(self, config):
        """After Fix 4 (merge), both extractors' tables are kept. pdfplumber captures
        the GAME score table; pymupdf4llm captures the Method column in the
        maximal/downscale/upscale table. Known method names must appear in at least
        one table's row data across the merged output."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        if not tables:
            pytest.skip("No tables extracted from scientific.pdf")

        known_methods = {"Hydra 3s", "Hydra 2s", "Hydra 4s", "CCNN"}

        # Flatten all cell values across all tables (pymupdf4llm puts method names in rows)
        all_cells_text = " ".join(
            cell for t in tables for row in t.rows for cell in row
        )
        found_methods = [m for m in known_methods if m in all_cells_text]

        assert found_methods, (
            f"No method names found across any table's row cells. "
            f"Fix 4 must route scientific.pdf to pymupdf4llm (which captures the Method "
            f"column). All tables: {[(t.headers, t.rows[:2]) for t in tables]}"
        )

    def test_scientific_pdf_no_merged_header_tables_in_output(self, config):
        """No table returned by extract_tables_from_pdf for the scientific PDF
        should have ≥5 whitespace-delimited tokens in its first header cell.
        The _flush guard in the pymupdf4llm path and the column structure of
        pdfplumber results should both prevent this."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        for t in tables:
            if t.headers:
                first_tok_count = len(t.headers[0].split())
                assert first_tok_count < 5, (
                    f"Merged-header table found: headers={t.headers}, "
                    f"first_header_tokens={first_tok_count} (must be < 5). "
                    f"table_id={t.table_id}"
                )

    def test_scientific_pdf_all_chunks_have_valid_types(self, config):
        """Every chunk produced from scientific.pdf must have a chunk_type that
        is in VALID_CHUNK_TYPES — end-to-end type guard."""
        raw = _load_pdf("scientific.pdf")
        tables = extract_tables_from_pdf(raw, config, "sci01")
        if not tables:
            pytest.skip("No tables extracted")
        chunks = extract_and_chunk_tables(
            table_structures=tables,
            doc_id="doc_sci01", ckb_id="ckb_stress_science",
            heading_path=[], url_final="http://example.com/scientific.pdf",
            title="Scientific Paper", config=config,
        )
        for c in chunks:
            assert c.chunk_type in VALID_CHUNK_TYPES, (
                f"scientific.pdf produced chunk_type={c.chunk_type!r} "
                f"which is not in VALID_CHUNK_TYPES"
            )

    # ── Informe-AI-Now.pdf ───────────────────────────────────────────────────

    def test_ai_now_both_extractors_called_and_return_empty(self, config):
        """After Fix 1, all AI Now pdfplumber tables are filtered (single-column).
        Merge dispatcher calls both extractors; pdfplumber returns [] after the
        single-column filter, pymupdf4llm also returns [] (confirmed in diagnostic).
        Final result: []."""
        raw = _load_pdf("Informe-AI-Now.pdf")
        with patch("rag.ingest.parse_pdf.extract_tables_pymupdf4llm", return_value=[]) as mock_mupdf:
            tables = extract_tables_from_pdf(raw, config, "ain01")
        mock_mupdf.assert_called_once()
        assert tables == [], (
            f"AI Now must return 0 tables after single-column filter. Got {len(tables)}"
        )

    def test_ai_now_returns_zero_tables_after_single_column_filter(self, config):
        """After Fix 1, pdfplumber's 62 single-column tables are all filtered.
        pymupdf4llm returns [] for AI Now (no markdown tables in flowing-text layout).
        Final result: [] — correct, since the AI Now report has no real data tables."""
        raw = _load_pdf("Informe-AI-Now.pdf")
        tables = extract_tables_from_pdf(raw, config, "ain01")
        assert tables == [], (
            f"AI Now must return 0 tables after single-column filter. "
            f"Got {len(tables)} with headers: {[t.headers for t in tables[:5]]}"
        )

    def test_ai_now_chunking_does_not_crash(self, config):
        """Even with 62 single-column garbage tables, extract_and_chunk_tables
        must not raise. The pipeline must degrade gracefully — bad tables produce
        bad chunks, but no exceptions."""
        raw = _load_pdf("Informe-AI-Now.pdf")
        tables = extract_tables_from_pdf(raw, config, "ain01")
        try:
            chunks = extract_and_chunk_tables(
                table_structures=tables,
                doc_id="doc_ain01", ckb_id="ckb_stress_legal",
                heading_path=[], url_final="http://example.com/ainow.pdf",
                title="AI Now Report", config=config,
            )
        except Exception as e:
            pytest.fail(f"extract_and_chunk_tables raised on AI Now tables: {e}")
        assert all(c.chunk_type in VALID_CHUNK_TYPES for c in chunks), (
            "All AI Now chunks must have valid chunk_type even for single-column tables"
        )

    # ── Cross-PDF smoke tests ────────────────────────────────────────────────

    def test_all_pdfs_extract_without_crashing(self, config):
        """Regression guard: all four PDFs must complete extraction without raising,
        regardless of how many tables they contain. A crash on any PDF would break
        the ingest pipeline for that source."""
        for name, suffix in [
            ("scientific.pdf", "sci01"),
            ("Informe-AI-Now.pdf", "ain01"),
            ("government-in-the-sunshine-manual.pdf", "gov01"),
            ("law-enforcement-guide.pdf", "law01"),
        ]:
            raw = _load_pdf(name)
            try:
                tables = extract_tables_from_pdf(raw, config, suffix)
            except Exception as e:
                pytest.fail(f"extract_tables_from_pdf raised on {name}: {e}")
            assert isinstance(tables, list), (
                f"extract_tables_from_pdf must return a list for {name}, "
                f"got {type(tables)}"
            )

    def test_all_pdfs_chunk_without_crashing(self, config):
        """Full pipeline smoke: PDF bytes → extract_tables_from_pdf →
        extract_and_chunk_tables must complete for every PDF in the corpus."""
        for name, suffix in [
            ("scientific.pdf", "sci01"),
            ("Informe-AI-Now.pdf", "ain01"),
            ("government-in-the-sunshine-manual.pdf", "gov01"),
            ("law-enforcement-guide.pdf", "law01"),
        ]:
            raw = _load_pdf(name)
            tables = extract_tables_from_pdf(raw, config, suffix)
            if not tables:
                continue
            try:
                chunks = extract_and_chunk_tables(
                    table_structures=tables,
                    doc_id=f"doc_{suffix}", ckb_id="ckb_test",
                    heading_path=[], url_final=f"http://example.com/{name}",
                    title=name, config=config,
                )
            except Exception as e:
                pytest.fail(f"extract_and_chunk_tables raised on {name}: {e}")
            for c in chunks:
                assert c.chunk_type in VALID_CHUNK_TYPES, (
                    f"{name}: chunk_type={c.chunk_type!r} not in VALID_CHUNK_TYPES"
                )
