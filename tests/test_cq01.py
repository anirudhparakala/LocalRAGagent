"""CQ-01 tests: Accumulator heading-boundary flush and target_chars mid-stream flush."""

import pytest

from rag.config import CKBConfig
from rag.models.elements import DocumentElement
from rag.ingest.chunker import chunk_document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(target_tokens=512, max_tokens=800, min_tokens=120, chars_per_token=4) -> CKBConfig:
    """Build a CKBConfig with custom chunking params."""
    return CKBConfig(
        config_version="phase1_v1",
        runtime={
            "chunking": {
                "target_tokens": target_tokens,
                "max_tokens": max_tokens,
                "min_tokens": min_tokens,
                "overlap_tokens": 64,
                "overlap_policy": "minimal",
            },
            "token_estimation": {"chars_per_token": chars_per_token},
        },
    )


def _para(text: str, idx: int = 0) -> DocumentElement:
    return DocumentElement(
        element_id=idx,
        element_type="NarrativeText",
        text=text,
        metadata={},
        page_number=None,
        parent_id=None,
    )


def _heading(text: str, level: int, idx: int = 0) -> DocumentElement:
    return DocumentElement(
        element_id=idx,
        element_type="Header",
        text=text,
        metadata={"heading_level": level},
        page_number=None,
        parent_id=None,
    )


def _title(text: str, idx: int = 0) -> DocumentElement:
    return DocumentElement(
        element_id=idx,
        element_type="Title",
        text=text,
        metadata={},
        page_number=None,
        parent_id=None,
    )


# ---------------------------------------------------------------------------
# T01a: Two sections — each section's paragraphs must stay in their own heading
# ---------------------------------------------------------------------------

def test_t01a_section_heading_flush():
    """Paragraphs from Section A must NOT bleed into Section B chunks."""
    config = _make_config()
    p_a1 = "A" * 200
    p_a2 = "B" * 200
    p_b1 = "C" * 200
    p_b2 = "D" * 200

    elements = [
        _heading("Section A", 2, 0),
        _para(p_a1, 1),
        _para(p_a2, 2),
        _heading("Section B", 2, 3),
        _para(p_b1, 4),
        _para(p_b2, 5),
    ]

    chunks = chunk_document(elements, "doc1", "ckb1", config, url_final="http://x.com")
    assert len(chunks) >= 2, "At least 2 chunks expected"

    a_chunks = [c for c in chunks if c.heading_path == ["Section A"]]
    b_chunks = [c for c in chunks if c.heading_path == ["Section B"]]

    assert a_chunks, "At least one chunk with heading Section A"
    assert b_chunks, "At least one chunk with heading Section B"

    for c in a_chunks:
        assert p_b1[:10] not in c.text_norm, "Section B text must not appear in Section A chunk"
    for c in b_chunks:
        assert p_a1[:10] not in c.text_norm, "Section A text must not appear in Section B chunk"


# ---------------------------------------------------------------------------
# T01b: title → h2 → paragraph has correct heading_path
# ---------------------------------------------------------------------------

def test_t01b_title_then_heading_flush():
    """After title + h2, the paragraph's heading_path should be ['Sub'], not []."""
    config = _make_config()
    elements = [
        _title("Document Title", 0),
        _heading("Sub", 2, 1),
        _para("Some paragraph text here.", 2),
    ]

    chunks = chunk_document(elements, "doc2", "ckb1", config, url_final="http://x.com")
    assert len(chunks) >= 1
    para_chunks = [c for c in chunks if c.chunk_type == "paragraph"]
    assert para_chunks, "At least one paragraph chunk"
    for c in para_chunks:
        # Title sets path=["Document Title"], heading "Sub" at level 2 appends → ["Document Title", "Sub"]
        assert "Sub" in c.heading_path, f"'Sub' missing from heading_path: {c.heading_path}"
        assert c.heading_path != [], "heading_path must not be empty"


# ---------------------------------------------------------------------------
# T01c: 8 paras × 200 chars; target_tokens=200 → at least 2 chunks
# ---------------------------------------------------------------------------

def test_t01c_midstream_flush_produces_multiple_chunks():
    """8 × 200-char paragraphs with target_tokens=200 must produce ≥2 chunks."""
    # target_chars=800, min_chars=480, max_chars=3200 (chars_per_token=4)
    config = _make_config(target_tokens=200, max_tokens=800, min_tokens=120, chars_per_token=4)
    para_text = "X" * 200

    elements = [_para(para_text, i) for i in range(8)]
    chunks = chunk_document(elements, "doc3", "ckb1", config, url_final="http://x.com")

    assert len(chunks) >= 2, f"Expected ≥2 chunks; got {len(chunks)}"
    # All chunks must be within max_chars
    max_chars = 800 * 4
    for c in chunks:
        assert len(c.text_norm) <= max_chars, f"Chunk exceeds max_chars: {len(c.text_norm)}"


# ---------------------------------------------------------------------------
# T01d: 2 paras × 200 chars (400 total < min_chars=480) → 1 chunk
# ---------------------------------------------------------------------------

def test_t01d_no_midstream_flush_when_below_min():
    """2 × 200-char paragraphs must stay in 1 chunk when total < min_chars."""
    # min_chars=480 (120 × 4), target_chars=800, max_chars=3200
    config = _make_config(target_tokens=200, max_tokens=800, min_tokens=120, chars_per_token=4)

    elements = [_para("Y" * 200, i) for i in range(2)]
    chunks = chunk_document(elements, "doc4", "ckb1", config, url_final="http://x.com")

    para_chunks = [c for c in chunks if c.chunk_type == "paragraph"]
    assert len(para_chunks) == 1, f"Expected 1 paragraph chunk; got {len(para_chunks)}"


# ---------------------------------------------------------------------------
# T01e: h2 "A", 1 para, h2 "B", 1 para → 2 chunks with correct heading_path
# ---------------------------------------------------------------------------

def test_t01e_single_para_per_section_correct_heading():
    """Each section's single paragraph must carry that section's heading_path."""
    config = _make_config()
    elements = [
        _heading("A", 2, 0),
        _para("Para under A " * 15, 1),
        _heading("B", 2, 2),
        _para("Para under B " * 15, 3),
    ]

    chunks = chunk_document(elements, "doc5", "ckb1", config, url_final="http://x.com")
    para_chunks = [c for c in chunks if c.chunk_type == "paragraph"]
    assert len(para_chunks) >= 2, f"Expected ≥2 paragraph chunks; got {len(para_chunks)}"

    a_chunks = [c for c in para_chunks if c.heading_path == ["A"]]
    b_chunks = [c for c in para_chunks if c.heading_path == ["B"]]
    assert a_chunks, "Section A paragraph missing"
    assert b_chunks, "Section B paragraph missing"


# ---------------------------------------------------------------------------
# T01f: 2 sections × 5 paras × 200 chars; target_chars=600 → ≥2 chunks each
# ---------------------------------------------------------------------------

def test_t01f_midstream_flush_respects_section_boundary():
    """With small target_chars, each section must produce ≥2 chunks with correct heading."""
    # target_tokens=150 → target_chars=600, min_tokens=120 → min_chars=480
    config = _make_config(target_tokens=150, max_tokens=800, min_tokens=120, chars_per_token=4)

    elements = [
        _heading("A", 2, 0),
        *[_para("A" * 200, i + 1) for i in range(5)],
        _heading("B", 2, 6),
        *[_para("B" * 200, i + 7) for i in range(5)],
    ]

    chunks = chunk_document(elements, "doc6", "ckb1", config, url_final="http://x.com")
    a_chunks = [c for c in chunks if c.heading_path == ["A"]]
    b_chunks = [c for c in chunks if c.heading_path == ["B"]]

    assert len(a_chunks) >= 2, f"Expected ≥2 Section A chunks; got {len(a_chunks)}"
    assert len(b_chunks) >= 2, f"Expected ≥2 Section B chunks; got {len(b_chunks)}"

    for c in a_chunks:
        assert c.heading_path == ["A"]
    for c in b_chunks:
        assert c.heading_path == ["B"]
