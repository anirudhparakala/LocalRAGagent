"""CQ-02 tests: Small-chunk merging for list_item and table_row."""

import copy
import pytest

from rag.config import CKBConfig
from rag.models.chunk import ChunkRecord
from rag.ingest.chunker import _merge_small_chunks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config() -> CKBConfig:
    return CKBConfig(
        config_version="phase1_v1",
        runtime={
            "chunking": {
                "target_tokens": 512,
                "max_tokens": 800,
                "min_tokens": 120,
                "overlap_tokens": 64,
            },
            "token_estimation": {"chars_per_token": 4},
        },
    )


def _make_chunk(
    text: str,
    chunk_type: str = "list_item",
    heading_path=None,
    element_index_start: int = 0,
    element_index_end: int = 0,
    table_id=None,
) -> ChunkRecord:
    meta = {"citation_anchors": {}}
    if table_id is not None:
        meta["table_id"] = table_id

    return ChunkRecord(
        chunk_id="",
        doc_id="doc1",
        ckb_id="ckb1",
        chunk_index=-1,
        active=True,
        heading_path=heading_path if heading_path is not None else ["Section"],
        chunk_type=chunk_type,
        page=None,
        element_index_start=element_index_start,
        element_index_end=element_index_end,
        start_offset=None,
        end_offset=None,
        text_raw=text,
        text_norm=text,
        token_estimate=0,
        metadata_json=meta,
    )


# ---------------------------------------------------------------------------
# T02a: 10 list_item chunks × 48 chars → ≤2 result chunks
# ---------------------------------------------------------------------------

def test_t02a_list_items_merged():
    min_chars = 480
    max_chars = 3200
    chunks = [_make_chunk("x" * 48, "list_item") for _ in range(10)]
    result = _merge_small_chunks(chunks, min_chars, max_chars)

    assert len(result) <= 2, f"Expected ≤2 chunks; got {len(result)}"
    for r in result:
        assert r.chunk_type == "list_item"
        assert len(r.text_norm) <= max_chars
    # merged results should have merged_count key
    merged = [r for r in result if "merged_count" in r.metadata_json]
    assert merged, "Expected at least one chunk with merged_count"


# ---------------------------------------------------------------------------
# T02b: 5 list_items heading A + 5 list_items heading B → 2 result chunks
# ---------------------------------------------------------------------------

def test_t02b_no_cross_heading_merge():
    min_chars = 480
    max_chars = 3200
    chunks_a = [_make_chunk("a" * 40, "list_item", heading_path=["A"]) for _ in range(5)]
    chunks_b = [_make_chunk("b" * 40, "list_item", heading_path=["B"]) for _ in range(5)]
    result = _merge_small_chunks(chunks_a + chunks_b, min_chars, max_chars)

    assert len(result) == 2, f"Expected 2 chunks (one per heading); got {len(result)}"
    assert result[0].heading_path == ["A"]
    assert result[1].heading_path == ["B"]


# ---------------------------------------------------------------------------
# T02c: list_item then table_row → 2 separate chunks (type mismatch)
# ---------------------------------------------------------------------------

def test_t02c_type_mismatch_no_merge():
    min_chars = 480
    max_chars = 3200
    chunks = [
        _make_chunk("a" * 40, "list_item"),
        _make_chunk("b" * 40, "table_row"),
    ]
    result = _merge_small_chunks(chunks, min_chars, max_chars)
    assert len(result) == 2, "Type mismatch must prevent merge"


# ---------------------------------------------------------------------------
# T02d: large list_item then small → first emitted as-is, second emitted as-is
# ---------------------------------------------------------------------------

def test_t02d_large_chunk_not_merge_source():
    min_chars = 480
    max_chars = 3200
    chunks = [
        _make_chunk("x" * 600, "list_item"),  # >= min_chars
        _make_chunk("y" * 40, "list_item"),   # small
    ]
    result = _merge_small_chunks(chunks, min_chars, max_chars)
    assert len(result) == 2
    assert len(result[0].text_norm) == 600
    assert len(result[1].text_norm) == 40


# ---------------------------------------------------------------------------
# T02e: 5 table_row from table A (element_index_start=1) + 5 from table B (=2) → 2 chunks
# ---------------------------------------------------------------------------

def test_t02e_cross_table_no_merge_by_element_index():
    min_chars = 480
    max_chars = 3200
    chunks_a = [_make_chunk("a" * 40, "table_row", element_index_start=1, element_index_end=1)
                for _ in range(5)]
    chunks_b = [_make_chunk("b" * 40, "table_row", element_index_start=2, element_index_end=2)
                for _ in range(5)]
    result = _merge_small_chunks(chunks_a + chunks_b, min_chars, max_chars)
    assert len(result) == 2, f"Expected 2 table groups; got {len(result)}"


# ---------------------------------------------------------------------------
# T02f: 5 table_row with table_id="t1" + 5 with table_id="t2" → 2 chunks
# ---------------------------------------------------------------------------

def test_t02f_cross_table_no_merge_by_table_id():
    min_chars = 480
    max_chars = 3200
    chunks_a = [_make_chunk("a" * 40, "table_row", element_index_start=0, table_id="t1")
                for _ in range(5)]
    chunks_b = [_make_chunk("b" * 40, "table_row", element_index_start=0, table_id="t2")
                for _ in range(5)]
    result = _merge_small_chunks(chunks_a + chunks_b, min_chars, max_chars)
    assert len(result) == 2, f"Expected 2 table groups (by table_id); got {len(result)}"


# ---------------------------------------------------------------------------
# T02g: 10 list_item × 100 chars; max_chars=350 → none exceed max_chars
# ---------------------------------------------------------------------------

def test_t02g_respects_max_chars():
    min_chars = 480
    max_chars = 350
    chunks = [_make_chunk("x" * 100, "list_item") for _ in range(10)]
    result = _merge_small_chunks(chunks, min_chars, max_chars)

    for r in result:
        assert len(r.text_norm) <= max_chars, f"Chunk exceeds max_chars: {len(r.text_norm)}"


# ---------------------------------------------------------------------------
# T02h: 1 list_item → passed through unchanged
# ---------------------------------------------------------------------------

def test_t02h_single_chunk_unchanged():
    min_chars = 480
    max_chars = 3200
    chunks = [_make_chunk("a" * 40, "list_item")]
    result = _merge_small_chunks(chunks, min_chars, max_chars)
    assert len(result) == 1
    assert result[0].text_norm == "a" * 40
    assert "merged_count" not in result[0].metadata_json


# ---------------------------------------------------------------------------
# Extra: non-eligible types pass through unchanged
# ---------------------------------------------------------------------------

def test_non_eligible_types_pass_through():
    min_chars = 480
    max_chars = 3200
    chunks = [
        _make_chunk("p" * 40, "paragraph"),
        _make_chunk("c" * 40, "code"),
        _make_chunk("li" * 20, "list_item"),
    ]
    result = _merge_small_chunks(chunks, min_chars, max_chars)
    # paragraph and code are not eligible, list_item passes through as-is (no pair)
    assert len(result) == 3
    assert result[0].chunk_type == "paragraph"
    assert result[1].chunk_type == "code"
    assert result[2].chunk_type == "list_item"
