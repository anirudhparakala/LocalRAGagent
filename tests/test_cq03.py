"""CQ-03 tests: HTML table key-value formatting from text_as_html."""

import pytest

from rag.config import CKBConfig
from rag.models.elements import DocumentElement
from rag.ingest.chunker import chunk_document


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


def _table_elem(plain_text: str, text_as_html: str = None, idx: int = 0) -> DocumentElement:
    metadata = {}
    if text_as_html is not None:
        metadata["text_as_html"] = text_as_html
    return DocumentElement(
        element_id=idx,
        element_type="Table",
        text=plain_text,
        metadata=metadata,
        page_number=None,
        parent_id=None,
    )


# ---------------------------------------------------------------------------
# T03a: Simple table with <th> headers → "Name: Alice | Age: 30"
# ---------------------------------------------------------------------------

def test_t03a_header_row_key_value():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    html = "<table><tr><th>Name</th><th>Age</th></tr><tr><td>Alice</td><td>30</td></tr></table>"
    elements = [_table_elem("Name Age\nAlice 30", text_as_html=html)]

    chunks = chunk_document(elements, "doc1", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    assert len(row_chunks) == 1
    assert row_chunks[0].text_norm == "Name: Alice | Age: 30"


# ---------------------------------------------------------------------------
# T03b: Table with no <th> → "Alice | 30"
# ---------------------------------------------------------------------------

def test_t03b_no_headers_pipe_separated():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    html = "<table><tr><td>Alice</td><td>30</td></tr></table>"
    elements = [_table_elem("Alice 30", text_as_html=html)]

    chunks = chunk_document(elements, "doc2", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    assert len(row_chunks) == 1
    assert row_chunks[0].text_norm == "Alice | 30"


# ---------------------------------------------------------------------------
# T03c: No text_as_html → falls back to line-split (no exception)
# ---------------------------------------------------------------------------

def test_t03c_no_html_fallback():
    config = _make_config()
    elements = [_table_elem("Row1\nRow2\nRow3")]

    chunks = chunk_document(elements, "doc3", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    # Line-split fallback produces 3 rows; CQ-02 then merges them (each 4 chars << min_chars=480)
    # into 1 merged chunk. Assert content is preserved.
    assert len(row_chunks) >= 1
    combined = "\n".join(c.text_norm for c in row_chunks)
    assert "Row1" in combined
    assert "Row2" in combined
    assert "Row3" in combined


# ---------------------------------------------------------------------------
# T03d: text_as_html with no <table> tag → falls through, no exception
# ---------------------------------------------------------------------------

def test_t03d_no_table_tag_fallback():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    html = "<div>not a table</div>"
    elements = [_table_elem("Row1\nRow2", text_as_html=html)]

    # Should not raise; falls through to line-split
    chunks = chunk_document(elements, "doc4", "ckb1", config, url_final="http://x.com")
    assert chunks  # at least something returned


# ---------------------------------------------------------------------------
# T03e: Caption detection + HTML extraction path
# ---------------------------------------------------------------------------

def test_t03e_caption_plus_html_rows():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    html = "<table><tr><th>Result</th></tr><tr><td>Pass</td></tr></table>"
    plain = "Table 1: Results\nResult\nPass"
    elements = [_table_elem(plain, text_as_html=html)]

    chunks = chunk_document(elements, "doc5", "ckb1", config, url_final="http://x.com")
    caption_chunks = [c for c in chunks if c.chunk_type == "table_caption"]
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]

    assert caption_chunks, "Expected a table_caption chunk"
    assert row_chunks, "Expected at least one table_row chunk"
    assert row_chunks[0].text_norm == "Result: Pass"


# ---------------------------------------------------------------------------
# T03f: 5 data rows, 3 headers → 5 table_row chunks with key-value format
# ---------------------------------------------------------------------------

def test_t03f_multiple_data_rows():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    rows_html = "".join(
        f"<tr><td>r{i}c1</td><td>r{i}c2</td><td>r{i}c3</td></tr>"
        for i in range(5)
    )
    html = f"<table><tr><th>H1</th><th>H2</th><th>H3</th></tr>{rows_html}</table>"
    elements = [_table_elem("plain text", text_as_html=html)]

    chunks = chunk_document(elements, "doc6", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    # CQ-02 merges the 5 small rows (~32 chars each << min_chars=480) into 1 merged chunk.
    # Assert all 5 rows' content is present in the combined text.
    assert len(row_chunks) >= 1
    combined = "\n".join(c.text_norm for c in row_chunks)
    for i in range(5):
        assert f"H1: r{i}c1" in combined
        assert f"H2: r{i}c2" in combined
        assert f"H3: r{i}c3" in combined


# ---------------------------------------------------------------------------
# T03g: Row with fewer cells than headers → missing cells padded with ""
# ---------------------------------------------------------------------------

def test_t03g_fewer_cells_padded():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()
    html = (
        "<table><tr><th>H1</th><th>H2</th><th>H3</th></tr>"
        "<tr><td>v1</td></tr></table>"
    )
    elements = [_table_elem("plain", text_as_html=html)]

    chunks = chunk_document(elements, "doc7", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    assert len(row_chunks) == 1
    assert "H1: v1" in row_chunks[0].text_norm
    assert "H2:" in row_chunks[0].text_norm
    assert "H3:" in row_chunks[0].text_norm


# ---------------------------------------------------------------------------
# T03h: Row text exceeds max_chars → truncated
# ---------------------------------------------------------------------------

def test_t03h_row_text_truncated():
    pytest.importorskip("bs4", reason="beautifulsoup4 required for CQ-03")
    config = _make_config()  # max_chars = 800*4 = 3200
    # Create a row that will exceed max_chars after formatting
    long_val = "V" * 4000
    html = f"<table><tr><th>Header</th></tr><tr><td>{long_val}</td></tr></table>"
    elements = [_table_elem("plain", text_as_html=html)]

    max_chars = 800 * 4  # from config
    chunks = chunk_document(elements, "doc8", "ckb1", config, url_final="http://x.com")
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]
    assert row_chunks
    assert len(row_chunks[0].text_norm) <= max_chars
    assert row_chunks[0].metadata_json.get("truncated") is True
