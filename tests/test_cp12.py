"""CP-12 tests: Graph building — adjacency, parent, and explicit edges.

Tests every fragile path in:
  - normalize_doi_arxiv()         (pattern_matcher.py)
  - generate_edge_id()            (ids.py)
  - extract_pattern_edges()       (pattern_matcher.py)
  - extract_spacy_edges()         (spacy_matcher.py)
  - _build_adjacency_edges()      (graph_builder.py)
  - _build_parent_edges()         (graph_builder.py)
  - _build_structure_ref_edges()  (graph_builder.py)
  - build_graph()                 (graph_builder.py)
  - _pick_winner()                (ops_edge.py)
  - bulk_insert_edges()           (ops_edge.py)

Spec acceptance criteria (a)–(h) from docs/plan.md §CP-12 are all covered.
"""

import logging
import re
import sqlite3
from datetime import datetime
from typing import List, Optional
from unittest.mock import patch

import pytest

from rag.ingest.edge_extractors.pattern_matcher import (
    _ARXIV_RE,
    _DOI_RE,
    extract_pattern_edges,
    normalize_doi_arxiv,
)
from rag.ingest.edge_extractors.spacy_matcher import extract_spacy_edges
from rag.ingest.graph_builder import (
    _build_adjacency_edges,
    _build_parent_edges,
    _build_structure_ref_edges,
    build_graph,
)
from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import NAMESPACE_CKB, generate_edge_id
from rag.db.ops_edge import _pick_winner, bulk_insert_edges


# =============================================================================
# Helpers / Fixtures
# =============================================================================

def _chunk(
    chunk_id: str,
    chunk_index: int = 0,
    heading_path: Optional[List[str]] = None,
    text_norm: str = "",
    ckb_id: str = "ckb_test12",
    doc_id: str = "doc_test12",
) -> ChunkRecord:
    """Build a minimal ChunkRecord for testing."""
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        ckb_id=ckb_id,
        chunk_index=chunk_index,
        active=True,
        heading_path=heading_path if heading_path is not None else [],
        chunk_type="paragraph",
        page=None,
        element_index_start=0,
        element_index_end=0,
        start_offset=None,
        end_offset=None,
        text_raw=text_norm,
        text_norm=text_norm,
        token_estimate=max(1, len(text_norm) // 4),
        metadata_json={},
    )


class _MockConfig:
    """Minimal config stub for graph_builder and edge_extractors."""

    def __init__(self, add_adjacency: bool = True, add_parent: bool = True):
        self.runtime = {
            "graph": {
                "add_adjacency_edges": add_adjacency,
                "add_parent_edges": add_parent,
                "suggested_edges_enabled": False,
            }
        }


def _make_edge(
    from_chunk_id: str = "chk_from_0001",
    to_ref: Optional[str] = "10.1234/test",
    edge_type: str = "references",
    provenance: str = "structure",
    confidence: float = 1.0,
    to_chunk_id: Optional[str] = None,
    to_external_ref: Optional[str] = None,
    ckb_id: str = "ckb_test12",
) -> EdgeRecord:
    """Build an EdgeRecord for testing bulk_insert_edges."""
    _to_external_ref = to_external_ref if to_external_ref is not None else to_ref
    _to_chunk_id = to_chunk_id
    _to_ref_for_id = to_chunk_id if to_chunk_id is not None else _to_external_ref
    edge_id = generate_edge_id(from_chunk_id, _to_ref_for_id, edge_type, provenance)
    return EdgeRecord(
        edge_id=edge_id,
        ckb_id=ckb_id,
        from_chunk_id=from_chunk_id,
        to_chunk_id=_to_chunk_id,
        to_external_ref=_to_external_ref,
        edge_type=edge_type,
        suggested=False,
        active=True,
        confidence=confidence,
        provenance=provenance,
        evidence_json=None,
        created_at=datetime.utcnow().isoformat(),
    )


@pytest.fixture
def edge_db():
    """In-memory SQLite DB with the edge table; FK enforcement off for isolation."""
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS edge (
            edge_id TEXT PRIMARY KEY,
            ckb_id TEXT NOT NULL,
            from_chunk_id TEXT NOT NULL,
            to_chunk_id TEXT,
            to_external_ref TEXT,
            edge_type TEXT NOT NULL,
            suggested BOOLEAN,
            active BOOLEAN,
            confidence REAL,
            provenance TEXT,
            evidence_json TEXT,
            created_at TEXT,
            UNIQUE (from_chunk_id, to_chunk_id, edge_type)
        )
    """)
    conn.commit()
    yield conn
    conn.close()


# =============================================================================
# 1. normalize_doi_arxiv — pure function, all normalization paths
# =============================================================================

def test_normalize_doi_url_form():
    assert normalize_doi_arxiv("https://doi.org/10.1234/example") == "10.1234/example"


def test_normalize_doi_prefix_form():
    assert normalize_doi_arxiv("doi:10.1234/example") == "10.1234/example"


def test_normalize_doi_bare_form():
    assert normalize_doi_arxiv("10.1234/example") == "10.1234/example"


def test_normalize_doi_strips_trailing_period():
    assert normalize_doi_arxiv("https://doi.org/10.1234/example.") == "10.1234/example"


def test_normalize_doi_strips_trailing_comma():
    assert normalize_doi_arxiv("10.1234/example,") == "10.1234/example"


def test_normalize_doi_strips_trailing_semicolon():
    assert normalize_doi_arxiv("10.1234/example;") == "10.1234/example"


def test_normalize_doi_strips_trailing_parens():
    assert normalize_doi_arxiv("10.1234/example)") == "10.1234/example"
    assert normalize_doi_arxiv("10.1234/example(") == "10.1234/example"


def test_normalize_doi_url_with_trailing_punct():
    """URL form + trailing punctuation: both prefix strip and rstrip must fire."""
    assert normalize_doi_arxiv("https://doi.org/10.1234/example.") == "10.1234/example"
    assert normalize_doi_arxiv("doi:10.1234/example,") == "10.1234/example"


def test_normalize_arxiv_canonical():
    assert normalize_doi_arxiv("arXiv:2301.00001") == "arXiv:2301.00001"


def test_normalize_arxiv_version_stripped():
    assert normalize_doi_arxiv("arXiv:2301.00001v2") == "arXiv:2301.00001"
    assert normalize_doi_arxiv("arXiv:2301.00001v10") == "arXiv:2301.00001"


def test_normalize_arxiv_lowercase_prefix():
    """Any case variant of 'arxiv' must normalize to capital-A 'arXiv:'."""
    assert normalize_doi_arxiv("arxiv:2301.00001") == "arXiv:2301.00001"
    assert normalize_doi_arxiv("ARXIV:2301.00001") == "arXiv:2301.00001"
    assert normalize_doi_arxiv("ArXiv:2301.00001v3") == "arXiv:2301.00001"


def test_normalize_arxiv_five_digit_id():
    assert normalize_doi_arxiv("arXiv:2301.12345") == "arXiv:2301.12345"


def test_normalize_unknown_string_passthrough():
    """Unrecognized strings are returned unchanged."""
    assert normalize_doi_arxiv("not-a-doi-or-arxiv") == "not-a-doi-or-arxiv"
    assert normalize_doi_arxiv("") == ""


def test_normalize_both_modules_agree():
    """graph_builder imports normalize_doi_arxiv from pattern_matcher; verify it
    produces the expected canonical forms that make the dedup key contract hold.

    The original test was a no-op (comparing normalize(x) == normalize(x) is always
    True). This replacement asserts concrete expected output for all three DOI input
    forms and confirms they all collapse to the same canonical bare string — which is
    the actual invariant needed for dedup to fire correctly.
    """
    # All three DOI input forms must normalize to the same bare canonical value.
    assert normalize_doi_arxiv("https://doi.org/10.1234/example") == "10.1234/example"
    assert normalize_doi_arxiv("doi:10.1234/example") == "10.1234/example"
    assert normalize_doi_arxiv("10.1234/example") == "10.1234/example"
    # The three forms are equal — this is the dedup key invariant.
    assert (
        normalize_doi_arxiv("https://doi.org/10.1234/example")
        == normalize_doi_arxiv("doi:10.1234/example")
        == normalize_doi_arxiv("10.1234/example")
    )
    # arXiv: versioned input must normalize to bare canonical form.
    assert normalize_doi_arxiv("arXiv:2301.00001v2") == "arXiv:2301.00001"
    assert normalize_doi_arxiv("arxiv:2301.00001") == "arXiv:2301.00001"


# =============================================================================
# 2. generate_edge_id — determinism, format, uniqueness per argument set
# =============================================================================

def test_generate_edge_id_format():
    edge_id = generate_edge_id("chk_abc_001_0000", "chk_abc_001_0001", "adjacent", "structure")
    assert re.match(r"^edge_[a-f0-9]{32}$", edge_id), f"Bad format: {edge_id!r}"


def test_generate_edge_id_deterministic():
    a = generate_edge_id("chk_abc_001_0000", "chk_abc_001_0001", "adjacent", "structure")
    b = generate_edge_id("chk_abc_001_0000", "chk_abc_001_0001", "adjacent", "structure")
    assert a == b


def test_generate_edge_id_different_provenance_gives_different_id():
    a = generate_edge_id("chk_abc_001_0000", "10.1234/x", "references", "structure")
    b = generate_edge_id("chk_abc_001_0000", "10.1234/x", "references", "pattern_matcher")
    assert a != b


def test_generate_edge_id_different_type_gives_different_id():
    a = generate_edge_id("chk_abc_001_0000", "chk_abc_001_0001", "adjacent", "structure")
    b = generate_edge_id("chk_abc_001_0000", "chk_abc_001_0001", "parent", "structure")
    assert a != b


def test_generate_edge_id_none_to_ref_treated_as_empty_string():
    """to_ref=None must produce same edge_id as to_ref='' — it's the key formula invariant."""
    a = generate_edge_id("chk_abc_001_0000", None, "references", "structure")
    b = generate_edge_id("chk_abc_001_0000", "", "references", "structure")
    assert a == b


def test_generate_edge_id_external_ref_string():
    """External-ref edges (e.g. DOI or spaCy match) produce valid IDs."""
    edge_id = generate_edge_id("chk_abc_001_0000", "Section 3.2", "references", "spacy_matcher")
    assert re.match(r"^edge_[a-f0-9]{32}$", edge_id)


# =============================================================================
# 3. _pick_winner — confidence + provenance tie-breaks
# =============================================================================

def test_pick_winner_single():
    e = _make_edge(confidence=0.9, provenance="spacy_matcher")
    assert _pick_winner([e]) is e


def test_pick_winner_higher_confidence_wins():
    low = _make_edge(confidence=0.9, provenance="pattern_matcher", to_ref="10.1234/x")
    high = _make_edge(confidence=1.0, provenance="structure", to_ref="10.1234/x")
    assert _pick_winner([low, high]) is high
    assert _pick_winner([high, low]) is high


def test_pick_winner_tie_structure_wins():
    """Same confidence — provenance='structure' must win."""
    a = _make_edge(confidence=0.95, provenance="pattern_matcher", to_ref="10.1234/x")
    b = _make_edge(confidence=0.95, provenance="structure", to_ref="10.1234/x")
    winner = _pick_winner([a, b])
    assert winner.provenance == "structure"


def test_pick_winner_tie_no_structure_stable_sort():
    """Tie, no 'structure' candidate → stable sort by provenance ascending keeps first."""
    a = _make_edge(confidence=0.9, provenance="pattern_matcher", to_ref="10.1234/x")
    b = _make_edge(confidence=0.9, provenance="spacy_matcher", to_ref="10.1234/x")
    # "pattern_matcher" < "spacy_matcher" alphabetically → pattern_matcher wins
    winner = _pick_winner([a, b])
    assert winner.provenance == "pattern_matcher"


def test_pick_winner_three_candidates():
    low = _make_edge(confidence=0.7, provenance="spacy_matcher", to_ref="10.1234/x")
    mid = _make_edge(confidence=0.95, provenance="pattern_matcher", to_ref="10.1234/x")
    high = _make_edge(confidence=1.0, provenance="structure", to_ref="10.1234/x")
    assert _pick_winner([low, mid, high]) is high


# =============================================================================
# 4. extract_pattern_edges — defines + DOI + arXiv
# =============================================================================

def test_pattern_defines_unquoted(caplog):
    """Spec (f): unquoted capitalized term 'Force majeure means'."""
    chunk = _chunk("chk_pm_001", text_norm="Force majeure means an event beyond control.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert len(defines) >= 1
    terms = {e.to_external_ref for e in defines}
    assert "Force majeure" in terms
    for e in defines:
        assert e.provenance == "pattern_matcher"
        assert e.confidence == 0.95
        assert e.to_chunk_id is None
        assert e.evidence_json is None
        assert e.suggested is False
        assert e.active is True


def test_pattern_defines_quoted_ascii():
    """`"Force majeure" means` (ASCII quotes)."""
    chunk = _chunk("chk_pm_002", text_norm='"Force majeure" means an event beyond control.')
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert any(e.to_external_ref == "Force majeure" for e in defines)


def test_pattern_defines_smart_quotes():
    """\u201cForce majeure\u201d means (smart/curly quotes)."""
    text = "\u201cForce majeure\u201d means an event beyond control."
    chunk = _chunk("chk_pm_003", text_norm=text)
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert any(e.to_external_ref == "Force majeure" for e in defines)


def test_pattern_defines_shall_mean_variant():
    chunk = _chunk("chk_pm_004", text_norm='"Force majeure" shall mean an event beyond control.')
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert any(e.to_external_ref == "Force majeure" for e in defines)


def test_pattern_doi_url_form():
    """Spec (d) for pattern_matcher: DOI URL → normalized bare form."""
    chunk = _chunk("chk_pm_005", text_norm="See https://doi.org/10.1234/example for details.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = [e for e in edges if e.edge_type == "references"]
    assert any(e.to_external_ref == "10.1234/example" for e in refs)
    for e in refs:
        assert e.to_chunk_id is None
        assert e.provenance == "pattern_matcher"
        assert e.confidence == 0.95


def test_pattern_arxiv_ref():
    """arXiv:2301.00001 in text → references edge with normalized form."""
    chunk = _chunk("chk_pm_006", text_norm="See arXiv:2301.00001 for background.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = [e for e in edges if e.edge_type == "references"]
    assert any(e.to_external_ref == "arXiv:2301.00001" for e in refs)


def test_pattern_arxiv_version_stripped():
    chunk = _chunk("chk_pm_007", text_norm="See arXiv:2301.00001v2 for background.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = [e for e in edges if e.edge_type == "references"]
    assert any(e.to_external_ref == "arXiv:2301.00001" for e in refs)
    # version must NOT appear in to_external_ref
    assert not any("v2" in (e.to_external_ref or "") for e in refs)


def test_pattern_multiple_refs_same_chunk():
    """Multiple distinct references in one chunk → one edge per ref."""
    text = (
        "See https://doi.org/10.1234/example and arXiv:2301.00001 for context. "
        '"Liability" means the obligation to compensate.'
    )
    chunk = _chunk("chk_pm_008", text_norm=text)
    edges = extract_pattern_edges([chunk], _MockConfig())
    ref_targets = {e.to_external_ref for e in edges if e.edge_type == "references"}
    define_targets = {e.to_external_ref for e in edges if e.edge_type == "defines"}
    assert "10.1234/example" in ref_targets
    assert "arXiv:2301.00001" in ref_targets
    assert "Liability" in define_targets


def test_pattern_empty_text_returns_empty():
    chunk = _chunk("chk_pm_009", text_norm="")
    assert extract_pattern_edges([chunk], _MockConfig()) == []


def test_pattern_no_matches_returns_empty():
    chunk = _chunk("chk_pm_010", text_norm="This text contains no references or definitions.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    assert edges == []


def test_pattern_empty_chunk_list():
    assert extract_pattern_edges([], _MockConfig()) == []


def test_pattern_edge_id_deterministic():
    """Same chunk + same text → same edge_ids across two calls."""
    chunk = _chunk("chk_pm_011", text_norm="Force majeure means an act of God.")
    edges_a = extract_pattern_edges([chunk], _MockConfig())
    edges_b = extract_pattern_edges([chunk], _MockConfig())
    assert {e.edge_id for e in edges_a} == {e.edge_id for e in edges_b}


# =============================================================================
# 5. extract_spacy_edges — structural cross-references
# =============================================================================

def test_spacy_section_ref():
    """Spec (e): 'see Section 3.2' → edge with to_external_ref='Section 3.2'."""
    chunk = _chunk("chk_sp_001", text_norm="Please refer to Section 3.2 for details.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    assert len(edges) >= 1
    ref_texts = {e.to_external_ref for e in edges}
    assert "Section 3.2" in ref_texts
    for e in edges:
        assert e.edge_type == "references"
        assert e.provenance == "spacy_matcher"
        assert e.confidence == 0.9
        assert e.to_chunk_id is None         # invariant: always None in CP-12
        assert e.to_external_ref is not None  # invariant: always set
        assert e.evidence_json is None
        assert e.suggested is False
        assert e.active is True


def test_spacy_appendix_ref():
    chunk = _chunk("chk_sp_002", text_norm="See Appendix A for the full list.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    ref_texts = {e.to_external_ref for e in edges}
    assert "Appendix A" in ref_texts


def test_spacy_figure_ref():
    chunk = _chunk("chk_sp_003", text_norm="As shown in Figure 4, the trend is clear.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    ref_texts = {e.to_external_ref for e in edges}
    assert "Figure 4" in ref_texts


def test_spacy_chapter_ref():
    chunk = _chunk("chk_sp_004", text_norm="Refer to Chapter IV for background.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    ref_texts = {e.to_external_ref for e in edges}
    assert "Chapter IV" in ref_texts


def test_spacy_empty_text_returns_empty():
    chunk = _chunk("chk_sp_005", text_norm="")
    assert extract_spacy_edges([chunk], _MockConfig()) == []


def test_spacy_no_structural_refs_returns_empty():
    chunk = _chunk("chk_sp_006", text_norm="The quick brown fox jumps over the lazy dog.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    # All spaCy patterns require a specific trigger word (section, appendix, figure,
    # chapter, table) as the first token — none appear in this sentence, so the
    # result must be empty regardless of LIKE_NUM behaviour.
    assert edges == []


def test_spacy_graceful_degradation(caplog):
    """Spec (h): if spaCy is unavailable → [] without raising; warning logged."""
    import rag.ingest.edge_extractors.spacy_matcher as spacy_mod

    chunks = [_chunk("chk_sp_deg_01", text_norm="See Section 3.2 for details.")]
    with patch.object(spacy_mod, "_SPACY_AVAILABLE", False), \
         patch.object(spacy_mod, "_nlp", None), \
         patch.object(spacy_mod, "_matcher", None):
        with caplog.at_level(logging.WARNING, logger="rag.ingest.edge_extractors.spacy_matcher"):
            result = extract_spacy_edges(chunks, _MockConfig())

    assert result == []
    warning_texts = [r.message for r in caplog.records]
    assert any("unavailable" in msg.lower() or "spacy" in msg.lower() for msg in warning_texts)


# =============================================================================
# 6. _build_adjacency_edges — section-boundary logic
# =============================================================================

def test_adjacency_spec_case_a():
    """Spec (a): 4 chunks — 0-2 same heading, chunk 3 different → 2 edges."""
    intro = ["Introduction"]
    chunks = [
        _chunk("chk_0", 0, heading_path=intro),
        _chunk("chk_1", 1, heading_path=intro),
        _chunk("chk_2", 2, heading_path=intro),
        _chunk("chk_3", 3, heading_path=["Methods"]),
    ]
    edges = _build_adjacency_edges(chunks, "ckb_test12")
    adj = [e for e in edges if e.edge_type == "adjacent"]
    assert len(adj) == 2
    pairs = {(e.from_chunk_id, e.to_chunk_id) for e in adj}
    assert ("chk_0", "chk_1") in pairs
    assert ("chk_1", "chk_2") in pairs
    # No edge across section boundary
    assert ("chk_2", "chk_3") not in pairs
    for e in adj:
        assert e.confidence == 1.0
        assert e.provenance == "structure"
        assert e.to_external_ref is None
        assert e.suggested is False
        assert e.active is True


def test_adjacency_single_chunk_no_edges():
    chunks = [_chunk("chk_only", 0, heading_path=["Intro"])]
    assert _build_adjacency_edges(chunks, "ckb_test12") == []


def test_adjacency_all_different_headings_no_edges():
    chunks = [
        _chunk("chk_0", 0, heading_path=["Intro"]),
        _chunk("chk_1", 1, heading_path=["Methods"]),
        _chunk("chk_2", 2, heading_path=["Results"]),
    ]
    assert _build_adjacency_edges(chunks, "ckb_test12") == []


def test_adjacency_empty_heading_path_same_section():
    """Root-level chunks with empty heading_path are considered the same 'section'."""
    chunks = [
        _chunk("chk_0", 0, heading_path=[]),
        _chunk("chk_1", 1, heading_path=[]),
    ]
    edges = _build_adjacency_edges(chunks, "ckb_test12")
    assert len(edges) == 1
    assert edges[0].from_chunk_id == "chk_0"
    assert edges[0].to_chunk_id == "chk_1"


def test_adjacency_unidirectional():
    """Adjacent edges are unidirectional: only chunk_i → chunk_i+1."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"]),
        _chunk("chk_1", 1, heading_path=["S"]),
    ]
    edges = _build_adjacency_edges(chunks, "ckb_test12")
    assert len(edges) == 1
    assert edges[0].from_chunk_id == "chk_0"
    assert edges[0].to_chunk_id == "chk_1"
    # No reverse edge
    reverse = [e for e in edges if e.from_chunk_id == "chk_1"]
    assert reverse == []


def test_adjacency_edge_id_uses_generate_edge_id():
    """edge_id must equal generate_edge_id(from, to, 'adjacent', 'structure')."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"]),
        _chunk("chk_1", 1, heading_path=["S"]),
    ]
    edges = _build_adjacency_edges(chunks, "ckb_test12")
    expected_id = generate_edge_id("chk_0", "chk_1", "adjacent", "structure")
    assert edges[0].edge_id == expected_id


# =============================================================================
# 7. _build_parent_edges — anchor-map algorithm
# =============================================================================

def test_parent_spec_case_b():
    """Spec (b): 5-chunk nested heading fixture.

    Chunks 0-1: heading_path=["Section 1"]
    Chunks 2-4: heading_path=["Section 1", "Section 1.1"]

    Expected: chunk 0 is anchor for ["Section 1"].
    Parent edges: chk_0 → chk_2, chk_0 → chk_3, chk_0 → chk_4.
    NO parent edge for chk_1 (parent_key=() → root, no anchor).
    """
    chunks = [
        _chunk("chk_0", 0, heading_path=["Section 1"]),
        _chunk("chk_1", 1, heading_path=["Section 1"]),
        _chunk("chk_2", 2, heading_path=["Section 1", "Section 1.1"]),
        _chunk("chk_3", 3, heading_path=["Section 1", "Section 1.1"]),
        _chunk("chk_4", 4, heading_path=["Section 1", "Section 1.1"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    parent_edges = [(e.from_chunk_id, e.to_chunk_id) for e in edges]

    # chk_0 is the anchor for ["Section 1"]; it parents chk_2, chk_3, chk_4
    assert ("chk_0", "chk_2") in parent_edges
    assert ("chk_0", "chk_3") in parent_edges
    assert ("chk_0", "chk_4") in parent_edges
    # chk_1 has parent_key=() (root) → no anchor → no edge for chk_1
    assert not any(e.to_chunk_id == "chk_1" for e in edges)
    # Self-loop guard: chk_0 is the anchor — no chk_0 → chk_0 edge
    assert ("chk_0", "chk_0") not in parent_edges

    for e in edges:
        assert e.edge_type == "parent"
        assert e.confidence == 1.0
        assert e.provenance == "structure"
        assert e.to_external_ref is None
        assert e.suggested is False
        assert e.active is True


def test_parent_root_chunks_have_no_parent():
    """Root-level chunks (empty heading_path) get no parent edge."""
    chunks = [
        _chunk("chk_0", 0, heading_path=[]),
        _chunk("chk_1", 1, heading_path=[]),
    ]
    assert _build_parent_edges(chunks, "ckb_test12") == []


def test_parent_anchor_is_first_seen():
    """Anchor = first chunk encountered at each heading_path level."""
    chunks = [
        _chunk("chk_A", 0, heading_path=["S1"]),   # anchor for ["S1"]
        _chunk("chk_B", 1, heading_path=["S1"]),   # NOT anchor
        _chunk("chk_C", 2, heading_path=["S1", "S1.1"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    from_ids = {e.from_chunk_id for e in edges}
    assert "chk_A" in from_ids
    # chk_B is not the anchor, so it should not be a parent
    assert "chk_B" not in from_ids


def test_parent_self_loop_guard():
    """Chunk that IS the anchor for its own level must not produce a self-loop."""
    chunks = [
        _chunk("chk_root", 0, heading_path=["S1"]),  # anchor for ["S1"]
        _chunk("chk_child", 1, heading_path=["S1", "S1.1"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    # chk_root is the anchor for ["S1"]; it should parent chk_child but NOT itself
    assert not any(e.from_chunk_id == e.to_chunk_id for e in edges)
    assert any(e.from_chunk_id == "chk_root" and e.to_chunk_id == "chk_child" for e in edges)


def test_parent_missing_intermediate_level_no_edge():
    """If there's no chunk at the parent heading_path level, no edge is emitted."""
    # No chunk has heading_path=["S1"] — only ["S1", "S1.1"] exists
    chunks = [
        _chunk("chk_deep", 0, heading_path=["S1", "S1.1"]),
    ]
    assert _build_parent_edges(chunks, "ckb_test12") == []


def test_parent_edge_id_deterministic():
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"]),
        _chunk("chk_1", 1, heading_path=["S", "S.1"]),
    ]
    edges_a = _build_parent_edges(chunks, "ckb_test12")
    edges_b = _build_parent_edges(chunks, "ckb_test12")
    assert {e.edge_id for e in edges_a} == {e.edge_id for e in edges_b}


def test_parent_immediate_only_no_grandparent():
    """Only immediate parent edge; grandparent traversal is Phase-2 responsibility."""
    chunks = [
        _chunk("chk_top", 0, heading_path=["S1"]),
        _chunk("chk_mid", 1, heading_path=["S1", "S1.1"]),
        _chunk("chk_leaf", 2, heading_path=["S1", "S1.1", "S1.1.1"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    edge_pairs = {(e.from_chunk_id, e.to_chunk_id) for e in edges}
    # immediate parent edges
    assert ("chk_top", "chk_mid") in edge_pairs
    assert ("chk_mid", "chk_leaf") in edge_pairs
    # NO grandparent edge
    assert ("chk_top", "chk_leaf") not in edge_pairs


# =============================================================================
# 8. _build_structure_ref_edges — DOI/arXiv from text_norm
# =============================================================================

def test_structure_ref_doi_url_form():
    """Spec (d): URL-form DOI → bare form, to_chunk_id=None, provenance='structure'."""
    chunk = _chunk(
        "chk_sr_001",
        text_norm="This builds on https://doi.org/10.1234/example from 2020.",
    )
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    assert len(edges) >= 1
    doi_edges = [e for e in edges if e.to_external_ref == "10.1234/example"]
    assert len(doi_edges) == 1
    e = doi_edges[0]
    assert e.to_chunk_id is None
    assert e.edge_type == "references"
    assert e.provenance == "structure"
    assert e.confidence == 1.0
    assert e.evidence_json is None
    assert e.suggested is False
    assert e.active is True


def test_structure_ref_arxiv():
    chunk = _chunk("chk_sr_002", text_norm="See arXiv:2301.00001 for the algorithm.")
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    refs = {e.to_external_ref for e in edges}
    assert "arXiv:2301.00001" in refs


def test_structure_ref_arxiv_version_stripped():
    chunk = _chunk("chk_sr_003", text_norm="Extended from arXiv:2301.00001v2.")
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    refs = {e.to_external_ref for e in edges}
    assert "arXiv:2301.00001" in refs
    assert not any("v2" in (r or "") for r in refs)


def test_structure_ref_no_refs_empty():
    chunk = _chunk("chk_sr_004", text_norm="No references in this paragraph.")
    assert _build_structure_ref_edges([chunk], "ckb_test12") == []


def test_structure_ref_same_doi_twice_deduped_by_build_graph():
    """Same DOI mentioned twice in text_norm → _build_structure_ref_edges emits 2,
    but build_graph's in-memory dedup collapses to 1."""
    text = (
        "See https://doi.org/10.1234/example and also https://doi.org/10.1234/example again."
    )
    chunk = _chunk("chk_sr_005", text_norm=text)
    raw_edges = _build_structure_ref_edges([chunk], "ckb_test12")
    # Both have same edge_id → build_graph dedup fires
    edge_ids = [e.edge_id for e in raw_edges]
    assert len(edge_ids) == 2  # _build_structure_ref_edges does NOT self-dedup
    assert edge_ids[0] == edge_ids[1]  # same ID → collapsed by build_graph


def test_structure_ref_two_different_dois_both_emitted():
    text = (
        "See https://doi.org/10.1234/paper1 and https://doi.org/10.5678/paper2 for background."
    )
    chunk = _chunk("chk_sr_006", text_norm=text)
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    refs = {e.to_external_ref for e in edges}
    assert "10.1234/paper1" in refs
    assert "10.5678/paper2" in refs


# =============================================================================
# 9. build_graph — full integration (adjacency + parent + explicit extractors)
# =============================================================================

def test_build_graph_empty_returns_empty():
    assert build_graph([], _MockConfig()) == []


def test_build_graph_spec_case_a_adjacency():
    """Spec (a): 4 chunks — section boundary breaks chain."""
    intro = ["Introduction"]
    chunks = [
        _chunk("chk_0", 0, heading_path=intro, text_norm="Intro text A."),
        _chunk("chk_1", 1, heading_path=intro, text_norm="Intro text B."),
        _chunk("chk_2", 2, heading_path=intro, text_norm="Intro text C."),
        _chunk("chk_3", 3, heading_path=["Methods"], text_norm="Methods text."),
    ]
    edges = build_graph(chunks, _MockConfig())
    adj = [e for e in edges if e.edge_type == "adjacent"]
    adj_pairs = {(e.from_chunk_id, e.to_chunk_id) for e in adj}
    assert ("chk_0", "chk_1") in adj_pairs
    assert ("chk_1", "chk_2") in adj_pairs
    assert ("chk_2", "chk_3") not in adj_pairs


def test_build_graph_spec_case_b_parent():
    """Spec (b): 5-chunk parent hierarchy."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["Section 1"], text_norm="S1 anchor text."),
        _chunk("chk_1", 1, heading_path=["Section 1"], text_norm="S1 second text."),
        _chunk("chk_2", 2, heading_path=["Section 1", "Section 1.1"], text_norm="S1.1 text."),
        _chunk("chk_3", 3, heading_path=["Section 1", "Section 1.1"], text_norm="S1.1 text 2."),
        _chunk("chk_4", 4, heading_path=["Section 1", "Section 1.1"], text_norm="S1.1 text 3."),
    ]
    edges = build_graph(chunks, _MockConfig())
    parent = [e for e in edges if e.edge_type == "parent"]
    parent_pairs = {(e.from_chunk_id, e.to_chunk_id) for e in parent}
    assert ("chk_0", "chk_2") in parent_pairs
    assert ("chk_0", "chk_3") in parent_pairs
    assert ("chk_0", "chk_4") in parent_pairs
    assert not any(e.to_chunk_id == "chk_1" for e in parent)


def test_build_graph_spec_case_g_adjacency_flag_off():
    """Spec (g): add_adjacency_edges=False → zero adjacent edges; explicit extractors still run."""
    config = _MockConfig(add_adjacency=False, add_parent=True)
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"], text_norm="see Section 3.2 for details. Force majeure means an event."),
        _chunk("chk_1", 1, heading_path=["S"], text_norm="see Section 3.2 as well."),
        _chunk("chk_2", 2, heading_path=["S"], text_norm="more text here."),
    ]
    edges = build_graph(chunks, config)
    adj = [e for e in edges if e.edge_type == "adjacent"]
    assert len(adj) == 0
    # Explicit extractors must still produce edges (non-vacuous assertion)
    explicit = [e for e in edges if e.provenance in ("spacy_matcher", "pattern_matcher")]
    assert len(explicit) > 0, "Explicit extractors should still run when adjacency is disabled"


def test_build_graph_spec_case_g_parent_flag_off():
    """Spec (g): add_parent_edges=False → zero parent edges; explicit extractors still run."""
    config = _MockConfig(add_adjacency=True, add_parent=False)
    chunks = [
        _chunk("chk_0", 0, heading_path=["S1"], text_norm="Force majeure means an event beyond. see Section 3.2."),
        _chunk("chk_1", 1, heading_path=["S1", "S1.1"], text_norm="subsection text here."),
    ]
    edges = build_graph(chunks, config)
    parent = [e for e in edges if e.edge_type == "parent"]
    assert len(parent) == 0
    explicit = [e for e in edges if e.provenance in ("spacy_matcher", "pattern_matcher")]
    assert len(explicit) > 0, "Explicit extractors should still run when parent is disabled"


def test_build_graph_suggested_flag_does_not_gate_explicit_extractors():
    """suggested_edges_enabled=True/False has no effect on explicit extractors."""
    config_a = _MockConfig()
    config_a.runtime["graph"]["suggested_edges_enabled"] = False
    config_b = _MockConfig()
    config_b.runtime["graph"]["suggested_edges_enabled"] = True
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"],
               text_norm="Force majeure means an event. See Section 3.2."),
    ]
    edges_a = build_graph(chunks, config_a)
    edges_b = build_graph(chunks, config_b)
    explicit_a = {e.edge_id for e in edges_a if e.provenance in ("spacy_matcher", "pattern_matcher")}
    explicit_b = {e.edge_id for e in edges_b if e.provenance in ("spacy_matcher", "pattern_matcher")}
    assert explicit_a == explicit_b


def test_build_graph_in_memory_dedup_by_edge_id():
    """Duplicate edge_ids from structure refs (same DOI twice) are collapsed in build_graph."""
    text = (
        "See https://doi.org/10.1234/dedup and also https://doi.org/10.1234/dedup again."
    )
    chunk = _chunk("chk_dedup", 0, heading_path=["S"], text_norm=text)
    edges = build_graph([chunk], _MockConfig())
    structure_doi = [
        e for e in edges
        if e.edge_type == "references" and e.provenance == "structure"
        and e.to_external_ref == "10.1234/dedup"
    ]
    assert len(structure_doi) == 1, "Duplicate edge_id should be collapsed in build_graph"


def test_build_graph_ckb_id_propagates():
    """All emitted edges must carry the ckb_id from doc_chunks."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"], text_norm="text A.", ckb_id="ckb_custom"),
        _chunk("chk_1", 1, heading_path=["S"], text_norm="text B.", ckb_id="ckb_custom"),
    ]
    edges = build_graph(chunks, _MockConfig())
    for e in edges:
        # Adjacency and parent edges take ckb_id from doc_chunks[0].ckb_id
        if e.edge_type in ("adjacent", "parent"):
            assert e.ckb_id == "ckb_custom"


# =============================================================================
# 10. bulk_insert_edges — Python dedup + INSERT OR IGNORE + count accuracy
# =============================================================================

def test_bulk_insert_empty_returns_zero(edge_db):
    assert bulk_insert_edges(edge_db, []) == 0


def test_bulk_insert_single_edge(edge_db):
    edges = [_make_edge(from_chunk_id="chk_A", to_ref="10.1234/x")]
    inserted = bulk_insert_edges(edge_db, edges)
    assert inserted == 1
    row = edge_db.execute("SELECT * FROM edge").fetchone()
    assert row is not None


def test_bulk_insert_spec_case_c_dedup_structure_wins(edge_db):
    """Spec (c): overlapping triple (A, B, 'references') at 0.9 vs 1.0 → 1 row, structure wins."""
    spacy_edge = _make_edge(
        from_chunk_id="chk_A",
        to_ref="10.1234/dedup_c",
        edge_type="references",
        provenance="spacy_matcher",
        confidence=0.9,
        to_external_ref="10.1234/dedup_c",
    )
    structure_edge = _make_edge(
        from_chunk_id="chk_A",
        to_ref="10.1234/dedup_c",
        edge_type="references",
        provenance="structure",
        confidence=1.0,
        to_external_ref="10.1234/dedup_c",
    )
    inserted = bulk_insert_edges(edge_db, [spacy_edge, structure_edge])
    assert inserted == 1

    rows = edge_db.execute("SELECT provenance, confidence FROM edge").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "structure"
    assert rows[0][1] == 1.0


def test_bulk_insert_idempotent_second_call_returns_zero(edge_db):
    """INSERT OR IGNORE on edge_id PK → second call with same edges returns 0."""
    edges = [_make_edge(from_chunk_id="chk_A", to_ref="10.1234/idempotent")]
    first = bulk_insert_edges(edge_db, edges)
    second = bulk_insert_edges(edge_db, edges)
    assert first == 1
    assert second == 0
    count = edge_db.execute("SELECT COUNT(*) FROM edge").fetchone()[0]
    assert count == 1


def test_bulk_insert_two_different_external_refs_both_inserted(edge_db):
    """Two edges with different to_external_ref from same chunk → both must be inserted."""
    e1 = _make_edge(from_chunk_id="chk_A", to_ref="10.1234/paper1", to_external_ref="10.1234/paper1")
    e2 = _make_edge(from_chunk_id="chk_A", to_ref="10.1234/paper2", to_external_ref="10.1234/paper2")
    inserted = bulk_insert_edges(edge_db, [e1, e2])
    assert inserted == 2
    count = edge_db.execute("SELECT COUNT(*) FROM edge").fetchone()[0]
    assert count == 2


def test_bulk_insert_count_delta_is_accurate(edge_db):
    """total_changes delta must reflect actual insertions, not list length."""
    edges = [
        _make_edge(from_chunk_id="chk_A", to_ref="10.1234/delta1", to_external_ref="10.1234/delta1"),
        _make_edge(from_chunk_id="chk_A", to_ref="10.1234/delta2", to_external_ref="10.1234/delta2"),
        _make_edge(from_chunk_id="chk_A", to_ref="10.1234/delta3", to_external_ref="10.1234/delta3"),
    ]
    inserted = bulk_insert_edges(edge_db, edges)
    assert inserted == 3
    # Re-insert same 3 edges → 0
    inserted_again = bulk_insert_edges(edge_db, edges)
    assert inserted_again == 0


def test_bulk_insert_python_dedup_same_triple_different_provenance(edge_db):
    """Same (from, to_external_ref, type) with pattern_matcher(0.95) + structure(1.0) → 1 row."""
    pattern_edge = _make_edge(
        from_chunk_id="chk_X",
        to_ref="arXiv:2301.00001",
        edge_type="references",
        provenance="pattern_matcher",
        confidence=0.95,
        to_external_ref="arXiv:2301.00001",
    )
    structure_edge = _make_edge(
        from_chunk_id="chk_X",
        to_ref="arXiv:2301.00001",
        edge_type="references",
        provenance="structure",
        confidence=1.0,
        to_external_ref="arXiv:2301.00001",
    )
    inserted = bulk_insert_edges(edge_db, [pattern_edge, structure_edge])
    assert inserted == 1
    row = edge_db.execute("SELECT provenance, confidence FROM edge").fetchone()
    assert row[0] == "structure"
    assert row[1] == 1.0


def test_bulk_insert_cross_extractor_doi_dedup_full_pipeline(edge_db):
    """Integration: same DOI extracted by both graph_builder (structure) and pattern_matcher.

    After bulk_insert_edges, exactly 1 row exists and structure/confidence=1.0 wins.
    This validates the to_external_ref normalization contract between the two modules.
    """
    chunk = _chunk("chk_cross", 0, heading_path=["S"],
                   text_norm="See https://doi.org/10.1234/cross for details.")
    config = _MockConfig()

    all_edges = build_graph([chunk], config)
    structure_refs = [
        e for e in all_edges
        if e.edge_type == "references" and e.to_external_ref == "10.1234/cross"
        and e.provenance == "structure"
    ]
    pattern_refs = [
        e for e in all_edges
        if e.edge_type == "references" and e.to_external_ref == "10.1234/cross"
        and e.provenance == "pattern_matcher"
    ]
    # Both extractors must produce edges with the SAME normalized to_external_ref
    assert len(structure_refs) >= 1
    assert len(pattern_refs) >= 1

    inserted = bulk_insert_edges(edge_db, all_edges)
    cross_rows = edge_db.execute(
        "SELECT provenance, confidence FROM edge WHERE to_external_ref = '10.1234/cross'"
    ).fetchall()
    assert len(cross_rows) == 1, "Cross-extractor dedup must collapse to a single row"
    assert cross_rows[0][0] == "structure"
    assert cross_rows[0][1] == 1.0


# =============================================================================
# 11. EdgeRecord field defaults + invariants for all CP-12 edge types
# =============================================================================

def test_edge_record_adjacency_defaults():
    """Adjacent edges: to_external_ref=None, evidence_json=None, suggested=False, active=True."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"]),
        _chunk("chk_1", 1, heading_path=["S"]),
    ]
    edges = _build_adjacency_edges(chunks, "ckb_test12")
    assert len(edges) == 1
    e = edges[0]
    assert e.to_external_ref is None
    assert e.evidence_json is None
    assert e.suggested is False
    assert e.active is True
    assert e.edge_type == "adjacent"
    assert e.confidence == 1.0
    assert e.provenance == "structure"
    # created_at is a valid ISO datetime string
    datetime.fromisoformat(e.created_at)


def test_edge_record_parent_defaults():
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"]),
        _chunk("chk_1", 1, heading_path=["S", "S.1"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    assert len(edges) == 1
    e = edges[0]
    assert e.to_external_ref is None
    assert e.to_chunk_id == "chk_1"
    assert e.evidence_json is None
    assert e.suggested is False
    assert e.active is True
    assert e.edge_type == "parent"
    assert e.confidence == 1.0
    datetime.fromisoformat(e.created_at)


def test_edge_record_external_ref_defaults():
    """All external-ref edges: to_chunk_id=None, to_external_ref set, evidence_json=None."""
    chunk = _chunk("chk_ext", 0, text_norm="Force majeure means an event beyond control.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert len(defines) >= 1
    for e in defines:
        assert e.to_chunk_id is None
        assert e.to_external_ref is not None
        assert e.to_external_ref != ""
        assert e.evidence_json is None
        assert e.suggested is False
        assert e.active is True
        datetime.fromisoformat(e.created_at)


def test_edge_record_ckb_id_set_on_all_types():
    """ckb_id must be set correctly on all edge types from build_graph."""
    chunks = [
        _chunk("chk_0", 0, heading_path=["S"],
               text_norm="See Section 3.2. Force majeure means an act. See https://doi.org/10.1234/z.",
               ckb_id="ckb_check"),
        _chunk("chk_1", 1, heading_path=["S"], text_norm="another chunk.", ckb_id="ckb_check"),
    ]
    edges = build_graph(chunks, _MockConfig())
    # All structure edges from graph_builder use doc_chunks[0].ckb_id
    structure_edges = [e for e in edges if e.edge_type in ("adjacent", "parent")]
    for e in structure_edges:
        assert e.ckb_id == "ckb_check"


# =============================================================================
# 12. Gap-filling tests — coverage for all audit-identified gaps
# =============================================================================

# --- Gap 2 + 3: doi: prefix and bare DOI through extract_pattern_edges ---

def test_pattern_doi_prefix_form():
    """doi: prefix form → normalized bare DOI via extract_pattern_edges."""
    chunk = _chunk("chk_pm_doi_pfx", text_norm="See doi:10.1234/prefixtest for details.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = [e for e in edges if e.edge_type == "references"]
    assert any(e.to_external_ref == "10.1234/prefixtest" for e in refs), (
        "doi: prefix form not extracted by extract_pattern_edges"
    )
    for e in refs:
        assert e.provenance == "pattern_matcher"
        assert e.confidence == 0.95
        assert e.to_chunk_id is None


def test_pattern_bare_doi():
    """Bare DOI (no scheme/prefix) → normalized form via extract_pattern_edges."""
    chunk = _chunk("chk_pm_bare", text_norm="This work cites 10.5678/bare-doi-test in its references.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = [e for e in edges if e.edge_type == "references"]
    assert any(e.to_external_ref == "10.5678/bare-doi-test" for e in refs), (
        "Bare DOI not extracted by extract_pattern_edges"
    )


def test_structure_ref_doi_prefix_form():
    """doi: prefix form → normalized bare DOI via _build_structure_ref_edges."""
    chunk = _chunk("chk_sr_pfx", text_norm="Extended from doi:10.1234/prefixtest work.")
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    refs = {e.to_external_ref for e in edges}
    assert "10.1234/prefixtest" in refs, (
        "doi: prefix form not extracted by _build_structure_ref_edges"
    )


def test_structure_ref_bare_doi():
    """Bare DOI (no scheme/prefix) → normalized form via _build_structure_ref_edges."""
    chunk = _chunk("chk_sr_bare2", text_norm="See 10.5678/bare-doi-test for the algorithm.")
    edges = _build_structure_ref_edges([chunk], "ckb_test12")
    refs = {e.to_external_ref for e in edges}
    assert "10.5678/bare-doi-test" in refs, (
        "Bare DOI not extracted by _build_structure_ref_edges"
    )


# --- Gap 4: bulk_insert_edges dedup key uses to_chunk_id when set ---

def test_bulk_insert_dedup_key_uses_to_chunk_id(edge_db):
    """Dedup key uses to_chunk_id (not to_external_ref) when to_chunk_id is set.

    Two edges with the same (from_chunk_id, to_chunk_id, edge_type) but different
    provenance and confidence → Python dedup collapses to 1 row; structure/1.0 wins.
    This exercises the `to_chunk_id is not None` branch of the dedup key in
    bulk_insert_edges — the path used by all adjacent and parent edges.
    """
    edge_a = EdgeRecord(
        edge_id=generate_edge_id("chk_from_adj", "chk_to_adj", "adjacent", "structure"),
        ckb_id="ckb_test12",
        from_chunk_id="chk_from_adj",
        to_chunk_id="chk_to_adj",
        to_external_ref=None,
        edge_type="adjacent",
        suggested=False,
        active=True,
        confidence=1.0,
        provenance="structure",
        evidence_json=None,
        created_at=datetime.utcnow().isoformat(),
    )
    edge_b = EdgeRecord(
        edge_id=generate_edge_id("chk_from_adj", "chk_to_adj", "adjacent", "pattern_matcher"),
        ckb_id="ckb_test12",
        from_chunk_id="chk_from_adj",
        to_chunk_id="chk_to_adj",
        to_external_ref=None,
        edge_type="adjacent",
        suggested=False,
        active=True,
        confidence=0.8,
        provenance="pattern_matcher",
        evidence_json=None,
        created_at=datetime.utcnow().isoformat(),
    )
    inserted = bulk_insert_edges(edge_db, [edge_a, edge_b])
    assert inserted == 1, "Two edges with same (from, to_chunk_id, type) must collapse to 1"
    rows = edge_db.execute(
        "SELECT provenance, confidence FROM edge WHERE edge_type='adjacent'"
    ).fetchall()
    assert len(rows) == 1
    assert rows[0][0] == "structure"
    assert rows[0][1] == 1.0


# --- Gap 5: TABLE_REF spaCy pattern ---

def test_spacy_table_ref():
    """'Table 3' → edge with to_external_ref='Table 3' from spacy_matcher."""
    chunk = _chunk("chk_sp_tbl", text_norm="As summarized in Table 3, the results are consistent.")
    edges = extract_spacy_edges([chunk], _MockConfig())
    ref_texts = {e.to_external_ref for e in edges}
    assert "Table 3" in ref_texts, "TABLE_REF spaCy pattern did not fire for 'Table 3'"
    tbl_edges = [e for e in edges if e.to_external_ref == "Table 3"]
    for e in tbl_edges:
        assert e.edge_type == "references"
        assert e.provenance == "spacy_matcher"
        assert e.confidence == 0.9


# --- Gap 6: build_graph sorts by chunk_index internally ---

def test_build_graph_unsorted_chunk_order():
    """build_graph must sort by chunk_index; reversed input must produce identical edges."""
    intro = ["Introduction"]
    chunks_forward = [
        _chunk("chk_ord_0", 0, heading_path=intro, text_norm="text A."),
        _chunk("chk_ord_1", 1, heading_path=intro, text_norm="text B."),
        _chunk("chk_ord_2", 2, heading_path=intro, text_norm="text C."),
    ]
    chunks_reversed = list(reversed(chunks_forward))
    edges_fwd = build_graph(chunks_forward, _MockConfig())
    edges_rev = build_graph(chunks_reversed, _MockConfig())
    adj_fwd = {(e.from_chunk_id, e.to_chunk_id) for e in edges_fwd if e.edge_type == "adjacent"}
    adj_rev = {(e.from_chunk_id, e.to_chunk_id) for e in edges_rev if e.edge_type == "adjacent"}
    assert ("chk_ord_0", "chk_ord_1") in adj_fwd
    assert ("chk_ord_1", "chk_ord_2") in adj_fwd
    assert adj_fwd == adj_rev, (
        "build_graph produced different adjacent edges depending on input order — "
        "internal sort by chunk_index is broken or missing"
    )


def test_build_graph_unsorted_parent_order():
    """build_graph sort invariant also holds for parent edges."""
    chunks_forward = [
        _chunk("chk_par_0", 0, heading_path=["S1"], text_norm="anchor."),
        _chunk("chk_par_1", 1, heading_path=["S1", "S1.1"], text_norm="child."),
    ]
    chunks_reversed = list(reversed(chunks_forward))
    edges_fwd = build_graph(chunks_forward, _MockConfig())
    edges_rev = build_graph(chunks_reversed, _MockConfig())
    par_fwd = {(e.from_chunk_id, e.to_chunk_id) for e in edges_fwd if e.edge_type == "parent"}
    par_rev = {(e.from_chunk_id, e.to_chunk_id) for e in edges_rev if e.edge_type == "parent"}
    assert par_fwd == par_rev, (
        "build_graph produced different parent edges depending on input order"
    )
    assert ("chk_par_0", "chk_par_1") in par_fwd


# --- Gap 7: both add_adjacency=False and add_parent=False simultaneously ---

def test_build_graph_both_flags_off():
    """Both add_adjacency=False and add_parent=False → zero structure edges;
    explicit extractors (spaCy + pattern_matcher) still run.
    """
    config = _MockConfig(add_adjacency=False, add_parent=False)
    chunks = [
        _chunk("chk_both_0", 0, heading_path=["S1"],
               text_norm="Force majeure means an event. see Section 3.2."),
        _chunk("chk_both_1", 1, heading_path=["S1", "S1.1"], text_norm="subsection text."),
    ]
    edges = build_graph(chunks, config)
    assert len([e for e in edges if e.edge_type == "adjacent"]) == 0, (
        "adjacent edges emitted despite add_adjacency_edges=False"
    )
    assert len([e for e in edges if e.edge_type == "parent"]) == 0, (
        "parent edges emitted despite add_parent_edges=False"
    )
    explicit = [e for e in edges if e.provenance in ("spacy_matcher", "pattern_matcher")]
    assert len(explicit) > 0, (
        "Explicit extractors must still run when both structure flags are off"
    )


# --- Gap 8: _pick_winner tie-break is input-order-independent ---

def test_pick_winner_tie_no_structure_both_orders():
    """Alphabetic tie-break produces the same winner regardless of input list order."""
    a = _make_edge(confidence=0.9, provenance="pattern_matcher", to_ref="10.1234/x")
    b = _make_edge(confidence=0.9, provenance="spacy_matcher", to_ref="10.1234/x")
    # [a, b] order
    assert _pick_winner([a, b]).provenance == "pattern_matcher"
    # [b, a] order — must produce the same winner (not dependent on stable sort)
    assert _pick_winner([b, a]).provenance == "pattern_matcher"


# --- Gap 9: extract_spacy_edges edge-ID determinism ---

def test_spacy_edge_id_deterministic():
    """Same chunk + same text → identical edge_id set across two calls."""
    chunk = _chunk("chk_sp_det", text_norm="Please refer to Section 3.2 for details.")
    edges_a = extract_spacy_edges([chunk], _MockConfig())
    edges_b = extract_spacy_edges([chunk], _MockConfig())
    assert len(edges_a) >= 1, "Expected at least one spaCy edge"
    assert {e.edge_id for e in edges_a} == {e.edge_id for e in edges_b}


# --- Gap 10: multiple spaCy refs in same chunk ---

def test_spacy_multiple_refs_same_chunk():
    """Multiple structural patterns in one chunk → one edge per distinct match."""
    chunk = _chunk(
        "chk_sp_multi",
        text_norm="Refer to Section 3.2 and Appendix A and Figure 4 for full details.",
    )
    edges = extract_spacy_edges([chunk], _MockConfig())
    ref_texts = {e.to_external_ref for e in edges}
    assert "Section 3.2" in ref_texts
    assert "Appendix A" in ref_texts
    assert "Figure 4" in ref_texts
    for e in edges:
        assert e.from_chunk_id == "chk_sp_multi"
        assert e.provenance == "spacy_matcher"


# --- Gap 11: empty chunk list for extract_spacy_edges ---

def test_spacy_empty_chunk_list():
    """extract_spacy_edges([]) must return [] without raising."""
    assert extract_spacy_edges([], _MockConfig()) == []


# --- Gap 12: parent edge when S1 chunks have a root-level anchor ---

def test_parent_s1_chunks_with_root_anchor():
    """S1-level chunks get a parent edge to the root anchor when one exists.

    If a chunk with heading_path=[] comes before S1 chunks, it becomes anchor[()] —
    the parent-key target for all heading_path=['S1'] chunks.
    """
    chunks = [
        _chunk("chk_root_anc", 0, heading_path=[]),       # anchor[()]
        _chunk("chk_s1_a", 1, heading_path=["S1"]),       # parent_key=() → chk_root_anc
        _chunk("chk_s1_b", 2, heading_path=["S1"]),       # parent_key=() → chk_root_anc
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    edge_pairs = {(e.from_chunk_id, e.to_chunk_id) for e in edges}
    assert ("chk_root_anc", "chk_s1_a") in edge_pairs
    assert ("chk_root_anc", "chk_s1_b") in edge_pairs
    # chk_root_anc is root-level (hp=[]) → no parent edge emitted FOR it
    assert not any(e.to_chunk_id == "chk_root_anc" for e in edges)
    for e in edges:
        assert e.edge_type == "parent"
        assert e.provenance == "structure"


# --- Gap 13: multiple sub-sections (siblings) under same parent ---

def test_parent_multiple_sibling_subsections():
    """S1.1 and S1.2 chunks are both parented by the S1 anchor (different sub-paths)."""
    chunks = [
        _chunk("chk_s1",   0, heading_path=["S1"]),
        _chunk("chk_s1_1", 1, heading_path=["S1", "S1.1"]),
        _chunk("chk_s1_2", 2, heading_path=["S1", "S1.2"]),
    ]
    edges = _build_parent_edges(chunks, "ckb_test12")
    edge_pairs = {(e.from_chunk_id, e.to_chunk_id) for e in edges}
    assert ("chk_s1", "chk_s1_1") in edge_pairs, "S1 must parent S1.1 chunk"
    assert ("chk_s1", "chk_s1_2") in edge_pairs, "S1 must parent S1.2 chunk"
    # No cross-sibling edges
    assert ("chk_s1_1", "chk_s1_2") not in edge_pairs
    assert ("chk_s1_2", "chk_s1_1") not in edge_pairs


# --- Gap 14: ckb_id on explicit extractor edges (spaCy + pattern_matcher) ---

def test_edge_record_ckb_id_on_explicit_extractor_edges():
    """ckb_id on spaCy and pattern_matcher edges comes from chunk.ckb_id, not
    doc_chunks[0].ckb_id — verify it is propagated correctly.
    """
    chunk = _chunk(
        "chk_ckb_ext",
        text_norm="Force majeure means an event. See Section 3.2.",
        ckb_id="ckb_ext_check",
    )
    pattern_edges = extract_pattern_edges([chunk], _MockConfig())
    spacy_edges = extract_spacy_edges([chunk], _MockConfig())
    assert len(pattern_edges) >= 1, "Expected at least one pattern_matcher edge"
    assert len(spacy_edges) >= 1, "Expected at least one spacy_matcher edge"
    for e in pattern_edges:
        assert e.ckb_id == "ckb_ext_check", (
            f"pattern_matcher edge has wrong ckb_id: {e.ckb_id!r}"
        )
    for e in spacy_edges:
        assert e.ckb_id == "ckb_ext_check", (
            f"spacy_matcher edge has wrong ckb_id: {e.ckb_id!r}"
        )


# =============================================================================
# 13. Production-critical gap coverage
#     Sections A–D expose confirmed bugs; E–G fill coverage gaps.
# =============================================================================

# --- A. normalize_doi_arxiv: URL query params and fragments must be stripped ---

def test_normalize_doi_url_query_params_stripped():
    """Regression: normalize_doi_arxiv strips URL query params from DOI URLs.

    _DOI_RE captures characters including '?' and '=', so
    'https://doi.org/10.1234/x?locale=en' is captured whole by the regex.
    normalize_doi_arxiv handles this via .split("?")[0] before rstrip.

    Without this, the same paper cited with and without tracking params would
    produce two different canonical forms → edge dedup would break silently.
    """
    assert normalize_doi_arxiv("https://doi.org/10.1234/example?locale=en") == "10.1234/example"
    assert normalize_doi_arxiv("https://doi.org/10.1234/example?key=val&foo=bar") == "10.1234/example"
    assert normalize_doi_arxiv("doi:10.1234/example?key=val") == "10.1234/example"


def test_normalize_doi_url_fragment_stripped():
    """Regression: normalize_doi_arxiv strips URL fragments from DOI URLs.

    'https://doi.org/10.1234/example#section2' must normalise to '10.1234/example'.
    normalize_doi_arxiv handles this via .split("#")[0] before rstrip.
    """
    assert normalize_doi_arxiv("https://doi.org/10.1234/example#section2") == "10.1234/example"
    assert normalize_doi_arxiv("doi:10.1234/example#anchor") == "10.1234/example"


# --- B. _DEFINES_RE: false positives for common sentence starters (KNOWN LIMITATION) ---

def test_defines_regex_known_false_positive_documents_existing_bug():
    """Documents a known false positive in _DEFINES_RE's unquoted branch.

    'This means X' → the regex captures 'This' as a defined term because
    [a-zA-Z\\s\\-] includes spaces, so the lazy quantifier extends until
    '\\s+means?' can match: T + lazy{2,80}? = 'This', then ' means'.

    This produces a bogus defines edge (to_external_ref='This') for any
    sentence of the form '<Capitalised-word> means ...' — extremely common
    in legal and academic prose ('This means', 'Agreement means', etc.).

    IMPORTANT: This test asserts the false positive CURRENTLY EXISTS to make
    the broken behaviour visible in CI.  If this test starts FAILING it means
    the regex has been fixed (word-count guard, stop-word list, or minimum-
    token-length check).  In that case: change the assertion to
    `assert defines == []` and rename the test to reflect the fix.
    """
    chunk = _chunk("chk_fp_001", text_norm="This means the obligation applies.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    terms = {e.to_external_ref for e in defines}
    # Asserts the bug is present. Flip to `assert defines == []` when fixed.
    assert "This" in terms, (
        "False positive gone — update this test: change assertion to "
        "`assert defines == []` and rename to test_defines_no_false_positive_*."
    )


def test_defines_no_false_positive_lowercase_sentence_starter():
    """Sentences starting with a lowercase word followed by 'means' must NOT fire.

    The unquoted branch requires [A-Z] as first char, so lowercase-initial
    phrases ('the term means', 'it means') are correctly skipped.
    """
    chunk = _chunk("chk_fp_002", text_norm="the term means something in context.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    defines = [e for e in edges if e.edge_type == "defines"]
    assert defines == [], "Lowercase-initial phrases must not match the unquoted defines pattern"


# --- C. Coverage gap: _pick_winner when structure has LOWER confidence ---

def test_pick_winner_structure_lower_confidence_loses():
    """Structure does NOT win when its confidence is strictly lower.

    The sort key is (-confidence, structure_first, provenance), so a
    structure edge at 0.7 loses to a pattern_matcher edge at 0.95.
    """
    weak_structure = _make_edge(confidence=0.7, provenance="structure", to_ref="10.1234/x")
    strong_pattern = _make_edge(confidence=0.95, provenance="pattern_matcher", to_ref="10.1234/x")
    winner = _pick_winner([weak_structure, strong_pattern])
    assert winner.provenance == "pattern_matcher"
    assert winner.confidence == 0.95


def test_pick_winner_structure_lower_confidence_loses_order_independent():
    """Same result regardless of list order."""
    weak = _make_edge(confidence=0.7, provenance="structure", to_ref="10.1234/x")
    strong = _make_edge(confidence=0.95, provenance="spacy_matcher", to_ref="10.1234/x")
    assert _pick_winner([weak, strong]).provenance == "spacy_matcher"
    assert _pick_winner([strong, weak]).provenance == "spacy_matcher"


# --- D. Coverage gap: 4-digit arXiv IDs (pre-2015 new-format papers) ---

def test_normalize_arxiv_four_digit_id():
    """arXiv IDs with 4 digits after the dot (\\d{4,5} supports it but not tested)."""
    assert normalize_doi_arxiv("arXiv:1401.0001") == "arXiv:1401.0001"
    assert normalize_doi_arxiv("arXiv:1401.0001v3") == "arXiv:1401.0001"
    assert normalize_doi_arxiv("arxiv:0912.0001v1") == "arXiv:0912.0001"


def test_pattern_arxiv_four_digit_id_extracted():
    """_ARXIV_RE must capture arXiv:XXXX.YYYY (4-digit suffix)."""
    chunk = _chunk("chk_arxiv4", text_norm="Based on arXiv:1401.0001 by Smith et al.")
    edges = extract_pattern_edges([chunk], _MockConfig())
    refs = {e.to_external_ref for e in edges if e.edge_type == "references"}
    assert "arXiv:1401.0001" in refs


# --- E. Coverage gap: extract_pattern_edges same DOI twice in one chunk ---

def test_pattern_doi_same_doi_twice_produces_duplicate_edge_ids():
    """extract_pattern_edges does NOT self-dedup: same DOI twice → 2 EdgeRecords,
    both with identical edge_id.  build_graph's in-memory dedup collapses them;
    direct callers of extract_pattern_edges must be aware of duplicates.
    """
    text = "See https://doi.org/10.1234/dedup and also https://doi.org/10.1234/dedup again."
    chunk = _chunk("chk_pm_dbl", text_norm=text)
    edges = extract_pattern_edges([chunk], _MockConfig())
    doi_edges = [e for e in edges if e.to_external_ref == "10.1234/dedup"]
    assert len(doi_edges) == 2, (
        "extract_pattern_edges should emit one edge per regex match, "
        "not self-deduplicate — dedup is the caller's responsibility"
    )
    assert doi_edges[0].edge_id == doi_edges[1].edge_id, (
        "Both matches of the same DOI must produce the same deterministic edge_id"
    )


# --- F. Coverage gap: arXiv URL form not extracted (known limitation, documented) ---

def test_arxiv_url_form_not_extracted_known_gap():
    """KNOWN GAP: 'https://arxiv.org/abs/2301.00001' is NOT extracted.

    _ARXIV_RE requires the 'arxiv:' colon prefix; URL-form arXiv links are
    common in academic text but silently ignored.  This test documents the
    current behaviour so the gap is explicit and visible in CI output.

    If this assertion starts FAILING, the URL form has been added — update
    the test to assert the edge IS extracted with the correct canonical form.
    """
    chunk = _chunk(
        "chk_arxiv_url",
        text_norm="Full algorithm in https://arxiv.org/abs/2301.00001 (Smith 2023).",
    )
    pm_edges = extract_pattern_edges([chunk], _MockConfig())
    sr_edges = _build_structure_ref_edges([chunk], "ckb_test12")
    all_refs = {e.to_external_ref for e in pm_edges + sr_edges}
    assert not any("2301.00001" in (r or "") for r in all_refs), (
        "KNOWN GAP: arXiv URL form (https://arxiv.org/abs/) is not extracted. "
        "Academic documents frequently use this format. "
        "If this fails, update to assert the edge IS extracted correctly."
    )
