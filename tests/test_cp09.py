"""Test suite for CP-09 — PDF pipeline + GROBID + table handling.

Tests:
1. PDF parsers (unstructured, pymupdf, pdfplumber text fallback)
2. PDF rescue ladder with viability gating
3. GROBID conditional trigger (paper pre-signals)
4. Table extraction from PDFs (pdfplumber)
5. Multi-row header normalization
6. Table chunking (caption + row chunks)
7. Content type detection cascade (headers, magic bytes, extension)
8. Table persistence to JSON
9. Integration with pipeline.py
10. Time budget enforcement
11. Viability thresholds
12. Edge cases (malformed PDFs, empty tables, missing headers)
"""

import pytest
import tempfile
import shutil
import sqlite3
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from io import BytesIO

# reportlab for creating test PDFs
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table as RLTable, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

from rag.config import load_ckb_config
from rag.ingest.parse_pdf import (
    parse_pdf_unstructured,
    parse_pdf_pymupdf,
    extract_tables_pdfplumber,
    parse_pdf_grobid,
    _extract_table_headers,
    _has_paper_presignals,
    check_grobid_available,
    GrobidError,
    TableStructure,
)
from rag.ingest.rescue_pdf import pdf_rescue_ladder
from rag.ingest.rescue_html import _check_viability
from rag.ingest.table_handler import (
    extract_and_chunk_tables,
    persist_tables_json,
    _is_row_key,
)
from rag.ingest.pipeline import _detect_content_type
from rag.models.elements import DocumentElement
from rag.models.fetch import FetchResult
from rag.models.ids import generate_doc_id
from rag.db.connection import get_db
from rag.db import schema
from rag.db.ops_source import insert_source
from rag.db.ops_ingest_run import upsert_ckb, insert_ingest_run


# ============================================================================
# Fixtures — PDF generation
# ============================================================================

@pytest.fixture
def config():
    """Load real CKB config for testing."""
    return load_ckb_config()


@pytest.fixture
def temp_cache_dir():
    """Create temporary cache directory."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def simple_text_pdf():
    """Generate a simple text-heavy PDF (no tables, no paper signals).

    Should pass at step 1 (unstructured).
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Simple Document Title", styles['Title']))
    story.append(Spacer(1, 0.2 * inch))

    # Add enough content to pass viability (>1000 chars)
    for i in range(8):
        para_text = (
            f"This is paragraph {i+1} with substantial content about various topics. "
            "Machine learning and artificial intelligence are transforming industries. "
            "Data science combines statistical analysis with domain expertise to extract insights. "
            "Natural language processing enables computers to understand human language. "
            "Computer vision allows machines to interpret visual information from the world. "
        )
        story.append(Paragraph(para_text, styles['Normal']))
        story.append(Spacer(1, 0.1 * inch))

    doc.build(story)
    return buffer.getvalue()


@pytest.fixture
def pdf_with_tables():
    """Generate PDF with 2 tables (one simple, one multi-row header).

    Tests table extraction and chunking.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title and intro
    story.append(Paragraph("Document with Tables", styles['Title']))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "This document contains multiple tables to test table extraction. "
        "The first table shows quarterly results. The second shows employee data. "
        "Both tables have different header structures to test normalization. "
        * 10,  # Repeat to meet viability
        styles['Normal']
    ))
    story.append(Spacer(1, 0.3 * inch))

    # Table 1: Simple single-row header
    story.append(Paragraph("Table 1: Quarterly Revenue", styles['Heading2']))
    table1_data = [
        ['Quarter', 'Revenue', 'Profit', 'Growth'],
        ['Q1 2024', '$1.2M', '$400K', '15%'],
        ['Q2 2024', '$1.5M', '$500K', '25%'],
        ['Q3 2024', '$1.8M', '$650K', '20%'],
    ]
    table1 = RLTable(table1_data)
    table1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    story.append(table1)
    story.append(Spacer(1, 0.3 * inch))

    # Table 2: Employee data (simple header)
    story.append(Paragraph("Table 2: Employee Information", styles['Heading2']))
    table2_data = [
        ['Name', 'Department', 'Salary', 'Start_Date'],
        ['Alice Smith', 'Engineering', '$120K', '2020-01-15'],
        ['Bob Jones', 'Marketing', '$95K', '2021-03-10'],
        ['Carol White', 'Sales', '$105K', '2019-07-22'],
        ['David Brown', 'Engineering', '$130K', '2018-11-05'],
    ]
    table2 = RLTable(table2_data)
    table2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    story.append(table2)

    # Add more text to ensure viability
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "Additional content to ensure document meets minimum length requirements. " * 20,
        styles['Normal']
    ))

    doc.build(story)
    return buffer.getvalue()


@pytest.fixture
def paper_with_signals():
    """Generate PDF with paper pre-signals (Abstract, DOI, References).

    Should trigger GROBID if available.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Paper title
    story.append(Paragraph("Neural Networks for Time Series Forecasting", styles['Title']))
    story.append(Spacer(1, 0.1 * inch))

    # Authors (with DOI in metadata-like text)
    story.append(Paragraph("John Doe, Jane Smith", styles['Normal']))
    story.append(Paragraph("DOI: 10.1234/example.2024.001", styles['Normal']))
    story.append(Spacer(1, 0.2 * inch))

    # Abstract section
    story.append(Paragraph("Abstract", styles['Heading1']))
    story.append(Paragraph(
        "This paper presents a novel approach to time series forecasting using deep neural networks. "
        "We demonstrate improved accuracy over traditional methods on benchmark datasets. "
        "Our model achieves state-of-the-art performance with reduced computational requirements. "
        "The proposed architecture combines attention mechanisms with recurrent layers for enhanced prediction. "
        * 3,
        styles['Normal']
    ))
    story.append(Spacer(1, 0.2 * inch))

    # Introduction
    story.append(Paragraph("1. Introduction", styles['Heading1']))
    story.append(Paragraph(
        "Time series forecasting is a critical task in many domains including finance, weather prediction, "
        "and resource planning. Recent advances in deep learning have shown promise for this task. "
        "This work builds on these foundations to develop an improved forecasting system. "
        * 5,
        styles['Normal']
    ))
    story.append(Spacer(1, 0.2 * inch))

    # Methods
    story.append(Paragraph("2. Methods", styles['Heading1']))
    story.append(Paragraph(
        "We propose a hybrid architecture combining LSTM and Transformer components. "
        "The model was trained on 10 years of historical data with careful hyperparameter tuning. "
        "We used cross-validation to ensure robust performance across different time periods. "
        * 5,
        styles['Normal']
    ))
    story.append(Spacer(1, 0.2 * inch))

    # Results
    story.append(Paragraph("3. Results", styles['Heading1']))
    story.append(Paragraph(
        "Our model achieves 15% lower error compared to baseline methods. "
        "The improvements are consistent across multiple evaluation metrics. "
        "Statistical significance was confirmed through bootstrap testing. "
        * 5,
        styles['Normal']
    ))
    story.append(Spacer(1, 0.2 * inch))

    # References section
    story.append(PageBreak())
    story.append(Paragraph("References", styles['Heading1']))
    story.append(Paragraph("[1] Smith et al. (2023). Deep Learning for Forecasting. Journal of ML.", styles['Normal']))
    story.append(Paragraph("[2] Jones et al. (2022). Attention Mechanisms in RNNs. NeurIPS.", styles['Normal']))
    story.append(Paragraph("[3] Brown et al. (2021). Time Series Analysis. ICML.", styles['Normal']))

    doc.build(story)
    return buffer.getvalue()


@pytest.fixture
def corrupted_pdf():
    """Generate a corrupted/minimal PDF that will fail all parsers."""
    # Just PDF header with no valid structure
    return b'%PDF-1.4\n%\xE2\xE3\xCF\xD3\ntrash data here'


@pytest.fixture
def empty_table_pdf():
    """Generate PDF with empty/malformed tables."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Document with Empty Table", styles['Title']))
    story.append(Spacer(1, 0.2 * inch))

    # Empty table (header only, no data)
    table_data = [['Col1', 'Col2', 'Col3']]
    table = RLTable(table_data)
    table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    story.append(table)

    # Add text to meet viability
    story.append(Paragraph(
        "Additional content to ensure document is viable. " * 100,
        styles['Normal']
    ))

    doc.build(story)
    return buffer.getvalue()


# ============================================================================
# Unit tests — PDF parsers
# ============================================================================

def _make_mock_partition_module():
    """Build a fake unstructured.partition.pdf module for tests.

    Injects into sys.modules so the lazy import inside parse_pdf_unstructured
    gets the mock rather than trying to load the real (missing) inference deps.
    """
    import sys

    class _FakeMeta:
        page_number = 1
        coordinates = None

    class _FakeElem:
        def __init__(self, text, cls_name="NarrativeText"):
            self._text = text
            self._cls_name = cls_name
            self.metadata = _FakeMeta()
        def __str__(self):
            return self._text
        def __class_getitem__(cls, item):
            return cls

    # Make type(elem).__name__ work
    TitleElem = type("Title", (_FakeElem,), {})
    NarrElem = type("NarrativeText", (_FakeElem,), {})

    _long = (
        "Machine learning and artificial intelligence are transforming industries globally. "
        "Deep learning models have achieved remarkable success in computer vision and NLP tasks. "
        "Data science combines statistical analysis, domain expertise, and machine learning to "
        "extract insights from large datasets. Organizations leverage these insights for decisions. "
    ) * 4  # ~320 chars × 4 = ~1280 chars — comfortably above 1000-char viability threshold

    def fake_partition_pdf(file, strategy="fast"):
        return [
            TitleElem("Test Document Title"),
            NarrElem(_long),
            NarrElem(_long),
            NarrElem(_long),
        ]

    mock_mod = MagicMock()
    mock_mod.partition_pdf = fake_partition_pdf

    # Patch the full unstructured chain so the import resolves
    sys.modules.setdefault('unstructured', MagicMock())
    sys.modules.setdefault('unstructured.partition', MagicMock())
    sys.modules['unstructured.partition.pdf'] = mock_mod
    return mock_mod


def test_parse_pdf_unstructured(simple_text_pdf, config):
    """Test Unstructured PDF parser extracts elements with page numbers."""
    import sys
    _make_mock_partition_module()

    elements = parse_pdf_unstructured(simple_text_pdf, config)

    assert len(elements) > 0, "Should extract at least one element"
    for elem in elements:
        assert isinstance(elem, DocumentElement)
        assert elem.text, "Element should have text"
        assert elem.element_id is not None

    # Should have page numbers (fake meta sets page_number=1)
    page_numbers = [e.page_number for e in elements if e.page_number is not None]
    assert len(page_numbers) > 0, "Should have page numbers from Unstructured"


def test_parse_pdf_pymupdf(simple_text_pdf, config):
    """Test PyMuPDF parser extracts blocks with bounding boxes."""
    elements = parse_pdf_pymupdf(simple_text_pdf, config)

    assert len(elements) > 0, "Should extract at least one element"

    # Check page numbers
    for elem in elements:
        assert elem.page_number is not None, "PyMuPDF should set page numbers"
        assert elem.page_number >= 1

    # Check bounding boxes
    bbox_count = sum(1 for e in elements if e.metadata.get("bbox"))
    assert bbox_count > 0, "Should have bounding boxes"

    # Check element types (PyMuPDF uses heading detection)
    types = {e.element_type for e in elements}
    assert types.issubset({"Header", "NarrativeText"}), \
        f"PyMuPDF should only produce Header/NarrativeText, got: {types}"


def test_extract_tables_pdfplumber(pdf_with_tables, config):
    """Test pdfplumber table extraction with header detection."""
    doc_id_suffix = "test01"
    tables = extract_tables_pdfplumber(pdf_with_tables, config, doc_id_suffix)

    assert len(tables) >= 2, f"Should extract at least 2 tables, got {len(tables)}"

    # Check Table 1 (Quarterly Revenue)
    table1 = tables[0]
    assert isinstance(table1, TableStructure)
    assert table1.table_id == f"tbl_{doc_id_suffix}_0000"
    assert table1.page == 1
    assert len(table1.headers) == 4  # Quarter, Revenue, Profit, Growth
    assert len(table1.rows) >= 3  # At least 3 data rows
    assert table1.header_mapping_confidence >= 0.8, \
        f"Simple header should have high confidence, got {table1.header_mapping_confidence}"

    # Check headers are normalized
    assert "Quarter" in table1.headers or "quarter" in [h.lower() for h in table1.headers]

    # Check Table 2 (Employee data)
    table2 = tables[1]
    assert table2.table_id == f"tbl_{doc_id_suffix}_0001"
    assert len(table2.headers) == 4  # Name, Department, Salary, Start_Date
    assert len(table2.rows) >= 4  # At least 4 employees


def test_extract_table_headers_perfect():
    """Test header extraction with perfect single-row header."""
    table_data = [
        ['Name', 'Age', 'City'],
        ['Alice', '25', 'NYC'],
        ['Bob', '30', 'LA'],
    ]

    headers, rows, confidence = _extract_table_headers(table_data)

    assert headers == ['Name', 'Age', 'City']
    assert len(rows) == 2
    assert confidence == 1.0, "Perfect header should have confidence 1.0"


def test_extract_table_headers_with_empty_cells():
    """Test header extraction when some header cells are empty."""
    table_data = [
        ['Name', '', 'City'],
        ['Alice', '25', 'NYC'],
        ['Bob', '30', 'LA'],
    ]

    headers, rows, confidence = _extract_table_headers(table_data)

    assert len(headers) == 3
    assert headers[1].startswith('Col_'), "Empty header should be filled with Col_N"
    assert confidence == 0.8, "Partial header should have confidence 0.8"


def test_extract_table_headers_fallback():
    """Test header extraction fallback to column indices."""
    table_data = [
        ['', '', ''],  # All empty
        ['Alice', '25', 'NYC'],
        ['Bob', '30', 'LA'],
    ]

    headers, rows, confidence = _extract_table_headers(table_data)

    assert all(h.startswith('Col_') for h in headers), "Should fall back to Col_N"
    assert len(rows) == 3, "Should include all rows as data"
    assert confidence == 0.4, "Fallback should have confidence 0.4"


def test_extract_table_headers_multi_row(config):
    """Multi-row header: group-label row becomes canonical keys in key:value chunks.

    Spec contract (§15): table rows are emitted as "Header: value | Header: value".
    When pdfplumber encounters a two-row header, the *first* row (group labels) is
    the canonical header row.  The sub-header row is NOT merged into the headers —
    it becomes the first data row and is chunked with the group labels as its keys.

    This test covers both levels:
    1. _extract_table_headers correctness (header/row split, confidence)
    2. extract_and_chunk_tables: group labels appear as keys, sub-header values
       appear as values — NOT as keys.  A regression that swaps key/value roles
       or silently drops the sub-header row will fail here.
    """
    table_data = [
        ['Product', 'Sales', 'Sales', 'Costs', 'Costs'],   # group row — all filled
        ['',        'Q1',    'Q2',    'Q1',    'Q2'],       # sub-header row
        ['WidgetA', '100',   '120',   '80',    '85'],
        ['WidgetB', '200',   '210',   '150',   '160'],
    ]

    headers, rows, confidence = _extract_table_headers(table_data)

    assert confidence == 1.0
    assert headers == ['Product', 'Sales', 'Sales', 'Costs', 'Costs']
    assert len(rows) == 3  # sub-header row + 2 data rows
    assert rows[0] == ['', 'Q1', 'Q2', 'Q1', 'Q2']

    # ---- downstream chunking contract ----------------------------------------
    table_struct = TableStructure(
        table_index=0,
        table_id="tbl_multi_0000",
        page=1,
        caption=None,
        headers=headers,
        rows=rows,
        header_mapping_confidence=confidence,
        raw_html=None,
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table_struct],
        doc_id="doc_multi",
        ckb_id="ckb_test",
        heading_path=["Results"],
        url_final="http://example.com/paper.pdf",
        title="Test Paper",
        config=config,
        chunk_index_start=0,
    )

    assert len(chunks) == 3, "One chunk per data row (sub-header + 2 data rows)"
    assert all(c.chunk_type == "table_row" for c in chunks)

    # Sub-header row chunked with GROUP labels as keys
    sub_hdr_text = chunks[0].text_norm
    # Group labels must be keys
    assert "Sales:" in sub_hdr_text, (
        "Group label 'Sales' must be the chunk key, not the sub-header value"
    )
    assert "Costs:" in sub_hdr_text
    # Sub-header values (Q1, Q2) must appear as values, NEVER as keys
    assert "Q1:" not in sub_hdr_text, (
        "Sub-header value 'Q1' must not become a key — group labels are canonical"
    )
    assert "Q2:" not in sub_hdr_text

    # Data rows use group labels as keys and actual data as values
    widget_a_text = chunks[1].text_norm
    assert "Product: WidgetA" in widget_a_text
    assert "Sales: 100" in widget_a_text
    assert "Costs: 80" in widget_a_text

    # Confidence propagates from TableStructure to every row chunk's metadata
    for chunk in chunks:
        assert chunk.metadata_json["header_mapping_confidence"] == 1.0, (
            "Confidence 1.0 must propagate from TableStructure to each row chunk"
        )


def test_parse_pdf_grobid_success(paper_with_signals, config):
    """Test GROBID parser with mocked API response."""
    # Mock GROBID response (TEI XML)
    mock_tei = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div type="abstract">
        <head>Abstract</head>
        <p>This is the abstract content with significant text.</p>
      </div>
      <div type="introduction">
        <head>Introduction</head>
        <p>This is the introduction with more content.</p>
      </div>
    </body>
  </text>
</TEI>"""

    with patch('httpx.Client') as mock_client:
        mock_response = Mock()
        mock_response.content = mock_tei.encode('utf-8')
        mock_response.raise_for_status = Mock()
        mock_client.return_value.__enter__.return_value.post.return_value = mock_response

        elements = parse_pdf_grobid(paper_with_signals, config)

    assert len(elements) > 0, "GROBID should extract elements"

    # Check for Title elements (section headings)
    titles = [e for e in elements if e.element_type == "Title"]
    assert len(titles) >= 2, "Should have Abstract and Introduction headings"

    # Check for paragraph elements
    paragraphs = [e for e in elements if e.element_type == "NarrativeText"]
    assert len(paragraphs) >= 2, "Should have content paragraphs"


def test_parse_pdf_grobid_failure(simple_text_pdf, config):
    """Test GROBID parser handles API failure gracefully."""
    with patch('httpx.Client') as mock_client:
        mock_client.return_value.__enter__.return_value.post.side_effect = \
            Exception("Connection refused")

        with pytest.raises(GrobidError, match="GROBID API request failed"):
            parse_pdf_grobid(simple_text_pdf, config)


# ============================================================================
# Unit tests — Paper pre-signals
# ============================================================================

def test_has_paper_presignals_positive(paper_with_signals):
    """Test paper pre-signal detection on paper PDF."""
    result = _has_paper_presignals(paper_with_signals)
    assert result is True, "Should detect paper signals (Abstract + DOI + References)"


def test_has_paper_presignals_negative(simple_text_pdf):
    """Test paper pre-signal detection on non-paper PDF."""
    result = _has_paper_presignals(simple_text_pdf)
    assert result is False, "Should NOT detect paper signals on regular document"


def test_check_grobid_available_when_enabled(config):
    """Test GROBID availability check when service is running."""
    with patch('httpx.Client') as mock_client:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_client.return_value.__enter__.return_value.get.return_value = mock_response

        result = check_grobid_available(config)
        assert result is True


def test_check_grobid_available_when_down(config):
    """Test GROBID availability check when service is down."""
    with patch('httpx.Client') as mock_client:
        mock_client.return_value.__enter__.return_value.get.side_effect = \
            Exception("Connection refused")

        result = check_grobid_available(config)
        assert result is False


# ============================================================================
# Integration tests — PDF rescue ladder
# ============================================================================

def test_pdf_rescue_ladder_step1_success(simple_text_pdf, config):
    """Test PDF rescue ladder succeeds at step 1 with mocked Unstructured."""
    _make_mock_partition_module()

    result = pdf_rescue_ladder(
        raw_bytes=simple_text_pdf,
        source_id="src_test01",
        ckb_id="ckb_test",
        config=config,
        grobid_available=False,
        elapsed_time=0.0
    )

    assert result.viable is True, "Should be viable"
    assert result.step_succeeded == 1, "Should succeed at step 1 (unstructured)"
    assert result.parser_used == "unstructured_pdf"
    assert len(result.elements) > 0
    assert result.rendered_used is False, "PDF never uses rendered"
    assert result.time_budget_hit is False


def test_pdf_rescue_ladder_with_tables(pdf_with_tables, config):
    """Test PDF rescue ladder populates table_structures from pdfplumber."""
    result = pdf_rescue_ladder(
        raw_bytes=pdf_with_tables,
        source_id="src_test02",
        ckb_id="ckb_test",
        config=config,
        grobid_available=False,
        elapsed_time=0.0
    )

    assert result.viable is True
    assert len(result.table_structures) >= 2, \
        f"Should extract 2+ tables, got {len(result.table_structures)}"

    # Table augmentation should work regardless of which parser won
    for table in result.table_structures:
        assert isinstance(table, TableStructure)
        assert table.table_id.startswith("tbl_")


def test_pdf_rescue_ladder_grobid_conditional(paper_with_signals, config):
    """Test GROBID conditional triggers on paper pre-signals."""
    # Mock GROBID to return viable output
    mock_tei = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div><head>Abstract</head>
        <p>""" + ("Content " * 200) + """</p>
      </div>
    </body>
  </text>
</TEI>"""

    with patch('httpx.Client') as mock_client:
        mock_response = Mock()
        mock_response.content = mock_tei.encode('utf-8')
        mock_response.raise_for_status = Mock()
        mock_client.return_value.__enter__.return_value.post.return_value = mock_response

        result = pdf_rescue_ladder(
            raw_bytes=paper_with_signals,
            source_id="src_paper01",
            ckb_id="ckb_test",
            config=config,
            grobid_available=True,
            elapsed_time=0.0
        )

    # GROBID should be tried and succeed
    assert result.parser_used == "grobid", \
        f"Should use GROBID for paper, got {result.parser_used}"
    assert result.step_succeeded == 1


def test_pdf_rescue_ladder_grobid_fallthrough(paper_with_signals, config):
    """Test GROBID failure falls through to standard ladder (pymupdf or pdfplumber)."""
    # Mock unstructured so the module-level collection doesn't fail,
    # but have it raise so the ladder falls through to PyMuPDF.
    _make_mock_partition_module()

    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured') as mock_unst, \
         patch('httpx.Client') as mock_client:
        # Both GROBID and Unstructured fail → ladder should hit PyMuPDF
        mock_client.return_value.__enter__.return_value.post.side_effect = \
            Exception("GROBID timeout")
        mock_unst.side_effect = Exception("unstructured unavailable")

        result = pdf_rescue_ladder(
            raw_bytes=paper_with_signals,
            source_id="src_paper02",
            ckb_id="ckb_test",
            config=config,
            grobid_available=True,
            elapsed_time=0.0
        )

    # Should fall through to PyMuPDF or pdfplumber
    assert result.viable is True
    assert result.parser_used in ["pymupdf", "pdfplumber"], \
        f"Should fall back to PyMuPDF/pdfplumber, got {result.parser_used}"


def test_pdf_rescue_ladder_grobid_skipped_when_unavailable(paper_with_signals, config):
    """GROBID is never called when grobid_available=False, even on a paper with signals.

    Spec contract: when grobid_available=False the ladder must skip the GROBID
    conditional entirely and fall through to the standard steps.  This test
    deliberately forces Unstructured (step 1) to fail so that the ladder must
    reach PyMuPDF (step 2) using the *real* PyMuPDF parser on real PDF bytes —
    no synthetic unstructured mock that guarantees a pass regardless of the PDF.

    Assertions are against the spec contract, not the implementation internals:
    - parse_pdf_grobid is never invoked (call-count assertion)
    - The ladder reaches step 2 and parser_used == "pymupdf" (step identity)
    - result.elements contain text from the actual paper fixture (content check)
    """
    with patch('rag.ingest.rescue_pdf.parse_pdf_grobid') as mock_grobid, \
         patch('rag.ingest.rescue_pdf.parse_pdf_unstructured',
               side_effect=Exception("unstructured unavailable")):

        result = pdf_rescue_ladder(
            raw_bytes=paper_with_signals,
            source_id="src_paper03",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0,
        )

    # Contract 1: GROBID must never be attempted regardless of pre-signals
    mock_grobid.assert_not_called()

    # Contract 2: Standard ladder must produce viable output via the real PyMuPDF parser
    assert result.viable is True, "PyMuPDF must parse a valid paper PDF as viable"
    assert result.step_succeeded == 2, (
        f"Unstructured forced to fail → expected step 2 (PyMuPDF), got step {result.step_succeeded}"
    )
    assert result.parser_used == "pymupdf", (
        f"parser_used must be 'pymupdf', got: {result.parser_used}"
    )

    # Contract 3: Elements must contain actual content from the paper fixture,
    # not empty or synthetic data.  The fixture PDF contains "Introduction",
    # "Abstract", and "Neural Networks" — at least one must appear in extracted text.
    full_text = " ".join(e.text for e in result.elements)
    assert any(kw in full_text for kw in ("Introduction", "Abstract", "Neural", "Methods")), (
        f"PyMuPDF must extract real paper content from the fixture PDF. "
        f"Got {len(result.elements)} elements, text[:200]: {full_text[:200]!r}"
    )


def test_pdf_rescue_ladder_all_fail_viability(corrupted_pdf, config):
    """Test rescue ladder when all parsers fail viability."""
    # The unstructured mock is global in sys.modules so we must also patch it at the
    # rescue_pdf call site. PyMuPDF/pdfplumber will naturally fail/return nothing on
    # truly corrupt bytes; unstructured must also be made to fail.
    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured', side_effect=Exception("parse failed")):
        result = pdf_rescue_ladder(
            raw_bytes=corrupted_pdf,
            source_id="src_corrupt",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0
        )

    assert result.viable is False, "Corrupted PDF should not be viable"
    assert result.step_succeeded >= 0


def test_pdf_rescue_ladder_time_budget_exhausted(simple_text_pdf, config):
    """Test rescue ladder respects time budget."""
    # Start with 119s already elapsed (1s margin)
    result = pdf_rescue_ladder(
        raw_bytes=simple_text_pdf,
        source_id="src_timeout",
        ckb_id="ckb_test",
        config=config,
        grobid_available=False,
        elapsed_time=119.0
    )

    assert result.time_budget_hit is True, "Should hit time budget"
    assert result.step_succeeded == 0, "Should not complete any step"


# ============================================================================
# Unit tests — Table handling
# ============================================================================

def test_extract_and_chunk_tables(pdf_with_tables, config, temp_cache_dir):
    """Test table chunking produces caption + row chunks."""
    # Extract tables first
    doc_id_suffix = "test03"
    tables = extract_tables_pdfplumber(pdf_with_tables, config, doc_id_suffix)

    doc_id = generate_doc_id("src_test03", 1)

    # Chunk tables
    chunks = extract_and_chunk_tables(
        table_structures=tables,
        doc_id=doc_id,
        ckb_id="ckb_test",
        heading_path=["Section", "Tables"],
        url_final="http://example.com/doc.pdf",
        title="Test Document",
        config=config,
        chunk_index_start=0
    )

    assert len(chunks) > 0, "Should produce chunks"

    # Check chunk types
    caption_chunks = [c for c in chunks if c.chunk_type == "table_caption"]
    row_chunks = [c for c in chunks if c.chunk_type == "table_row"]

    # May or may not have captions depending on pdfplumber extraction
    assert len(row_chunks) >= 6, \
        f"Should have at least 6 row chunks (3 + 4 rows), got {len(row_chunks)}"

    # Check row chunk structure
    for chunk in row_chunks:
        assert chunk.text_norm, "Row chunk should have text"
        assert ":" in chunk.text_norm, "Row should be key:value format"
        assert "|" in chunk.text_norm, "Row should have | separator"

        # Check metadata
        assert "table_id" in chunk.metadata_json
        assert "row_id" in chunk.metadata_json
        assert "header_mapping_confidence" in chunk.metadata_json
        assert chunk.metadata_json["header_mapping_confidence"] >= 0.0
        assert chunk.metadata_json["header_mapping_confidence"] <= 1.0


def test_persist_tables_json(pdf_with_tables, config, temp_cache_dir):
    """Test table persistence to JSON file."""
    doc_id_suffix = "test04"
    tables = extract_tables_pdfplumber(pdf_with_tables, config, doc_id_suffix)

    doc_id = "doc_test04"
    ckb_id = "ckb_test"

    persist_tables_json(
        tables=tables,
        doc_id=doc_id,
        ckb_id=ckb_id,
        cache_root=temp_cache_dir
    )

    # Check file exists
    tables_path = Path(temp_cache_dir) / ckb_id / "parsed" / doc_id / "tables.json"
    assert tables_path.exists(), f"Tables JSON should exist at {tables_path}"

    # Check content
    import json
    with open(tables_path, 'r') as f:
        data = json.load(f)

    assert isinstance(data, list)
    assert len(data) >= 2

    for table_dict in data:
        assert "table_id" in table_dict
        assert "headers" in table_dict
        assert "rows" in table_dict
        assert "header_mapping_confidence" in table_dict


def test_is_row_key():
    """Test row key heuristic."""
    assert _is_row_key("Product_A") is True
    assert _is_row_key("Alice Smith") is True
    assert _is_row_key("12345") is False  # Too numeric
    assert _is_row_key("") is False
    assert _is_row_key("Item-042") is True  # Mixed


def test_table_chunk_truncation(config):
    """Test table row truncation when exceeding max_chars."""
    # Create a table with very long row
    long_value = "X" * 5000
    table = TableStructure(
        table_index=0,
        table_id="tbl_test_0000",
        page=1,
        caption=None,
        headers=["Col1", "Col2"],
        rows=[[long_value, "short"]],
        header_mapping_confidence=1.0,
        raw_html=None
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table],
        doc_id="doc_test",
        ckb_id="ckb_test",
        heading_path=[],
        url_final="http://example.com",
        title="Test",
        config=config,
        chunk_index_start=0
    )

    row_chunk = chunks[0]

    # Should be truncated
    max_tokens = config.runtime.get("chunking", {}).get("max_tokens", 800)
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
    max_chars = max_tokens * chars_per_token

    assert len(row_chunk.text_norm) <= max_chars, "Should truncate long rows"
    assert row_chunk.metadata_json.get("truncated") is True


# ============================================================================
# Integration tests — Content type detection
# ============================================================================

def test_detect_content_type_pdf_header():
    """Test content type detection via Content-Type header."""
    fetch_result = FetchResult(
        url_final="http://example.com/doc",
        status_code=200,
        headers={"content-type": "application/pdf"},
        content_bytes=b"random data",
        content_hash="abc123"
    )

    content_type = _detect_content_type(fetch_result, "http://example.com/doc")
    assert content_type == "pdf"


def test_detect_content_type_html_header():
    """Test content type detection via HTML header."""
    fetch_result = FetchResult(
        url_final="http://example.com/page",
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        content_bytes=b"<html></html>",
        content_hash="abc123"
    )

    content_type = _detect_content_type(fetch_result, "http://example.com/page")
    assert content_type == "html"


def test_detect_content_type_magic_bytes():
    """Test content type detection via PDF magic bytes."""
    fetch_result = FetchResult(
        url_final="http://example.com/doc",
        status_code=200,
        headers={},
        content_bytes=b"%PDF-1.4\n%header data",
        content_hash="abc123"
    )

    content_type = _detect_content_type(fetch_result, "http://example.com/doc")
    assert content_type == "pdf"


def test_detect_content_type_url_extension():
    """Test content type detection via URL extension."""
    fetch_result = FetchResult(
        url_final="http://example.com/file.pdf",
        status_code=200,
        headers={},
        content_bytes=b"random",
        content_hash="abc123"
    )

    content_type = _detect_content_type(fetch_result, "http://example.com/file.pdf")
    assert content_type == "pdf"


def test_detect_content_type_default_html():
    """Test content type detection defaults to HTML."""
    fetch_result = FetchResult(
        url_final="http://example.com/page",
        status_code=200,
        headers={},
        content_bytes=b"random content",
        content_hash="abc123"
    )

    content_type = _detect_content_type(fetch_result, "http://example.com/page")
    assert content_type == "html", "Should default to HTML"


# ============================================================================
# Integration tests — Full pipeline
# ============================================================================

def test_pipeline_integration_pdf_routing(simple_text_pdf, config, temp_cache_dir):
    """Test pipeline.process_source routes PDF to pdf_rescue_ladder."""
    from rag.ingest.pipeline import process_source
    from rag.index.qdrant_store import QdrantStore

    # Setup DB
    db_path = Path(temp_cache_dir) / "test.db"
    conn = get_db(str(db_path))
    schema.create_all_tables(conn)

    # Setup CKB and ingest run (pattern from test_cp08.py)
    ckb_id = "ckb_test"
    ingest_run_id = "run_cp09_pdf"
    upsert_ckb(conn, ckb_id, "Test CKB", "building")
    insert_ingest_run(conn, ingest_run_id, ckb_id, status="running")

    # Insert source (returns generated source_id)
    source_id = insert_source(
        conn, ckb_id, ingest_run_id,
        "http://example.com/doc.pdf",
        "http://example.com/doc.pdf",
        "example.com"
    )
    conn.commit()

    # Mock Qdrant store
    mock_qdrant = Mock(spec=QdrantStore)
    mock_qdrant.upsert_chunks = Mock()

    # Mock fetcher to return our PDF
    import hashlib
    pdf_hash = hashlib.sha256(simple_text_pdf).hexdigest()
    with patch('rag.ingest.pipeline.basic_fetch') as mock_fetch:
        mock_fetch.return_value = FetchResult(
            url_final="http://example.com/doc.pdf",
            status_code=200,
            headers={"content-type": "application/pdf"},
            content_bytes=simple_text_pdf,
            content_hash=pdf_hash
        )

        with patch('rag.ingest.pipeline.cache_fetch_result'), \
             patch('rag.ingest.pipeline.embed_chunks') as mock_embed:

            mock_embed.return_value = []

            result = process_source(
                conn=conn,
                source_id=source_id,
                ckb_id=ckb_id,
                ingest_run_id=ingest_run_id,
                url="http://example.com/doc.pdf",
                config=config,
                qdrant_store=mock_qdrant,
                playwright_available=False,
                grobid_available=False
            )

    # "done" or "degraded" are both valid successes; "degraded" = quality tier DEGRADED
    assert result.status in ("done", "degraded"), \
        f"Should succeed, got {result.status}: {result.error_reason}"
    assert result.doc_id is not None
    assert result.chunk_count > 0, "Should produce chunks"

    conn.close()


def test_pipeline_integration_pdf_with_tables(pdf_with_tables, config, temp_cache_dir):
    """Test pipeline produces table chunks from PDF."""
    from rag.ingest.pipeline import process_source
    from rag.index.qdrant_store import QdrantStore
    from rag.db.ops_chunk import get_chunks_by_doc

    # Setup DB
    db_path = Path(temp_cache_dir) / "test.db"
    conn = get_db(str(db_path))
    schema.create_all_tables(conn)

    # Setup CKB and ingest run
    ckb_id = "ckb_test"
    ingest_run_id = "run_cp09_tables"
    upsert_ckb(conn, ckb_id, "Test CKB", "building")
    insert_ingest_run(conn, ingest_run_id, ckb_id, status="running")

    # Insert source (returns generated source_id)
    source_id = insert_source(
        conn, ckb_id, ingest_run_id,
        "http://example.com/tables.pdf",
        "http://example.com/tables.pdf",
        "example.com"
    )
    conn.commit()

    # Mock Qdrant
    mock_qdrant = Mock(spec=QdrantStore)
    mock_qdrant.upsert_chunks = Mock()

    import hashlib
    pdf_hash = hashlib.sha256(pdf_with_tables).hexdigest()
    with patch('rag.ingest.pipeline.basic_fetch') as mock_fetch:
        mock_fetch.return_value = FetchResult(
            url_final="http://example.com/tables.pdf",
            status_code=200,
            headers={"content-type": "application/pdf"},
            content_bytes=pdf_with_tables,
            content_hash=pdf_hash
        )

        with patch('rag.ingest.pipeline.cache_fetch_result'), \
             patch('rag.ingest.pipeline.embed_chunks') as mock_embed:

            mock_embed.return_value = []

            result = process_source(
                conn=conn,
                source_id=source_id,
                ckb_id=ckb_id,
                ingest_run_id=ingest_run_id,
                url="http://example.com/tables.pdf",
                config=config,
                qdrant_store=mock_qdrant,
                playwright_available=False,
                grobid_available=False
            )

    assert result.status in ("done", "degraded"), \
        f"Should succeed, got {result.status}: {result.error_reason}"

    # Check for table chunks in DB
    chunks = get_chunks_by_doc(conn, result.doc_id)
    table_chunks = [c for c in chunks if c.get("chunk_type") in ["table_caption", "table_row"]]
    assert len(table_chunks) > 0, "Should produce table chunks"

    conn.close()


def test_empty_table_handling(empty_table_pdf, config):
    """Test handling of empty tables (header only, no data rows).

    The implementation skips any table with fewer than 2 rows (header + at least
    one data row).  A header-only table therefore produces zero TableStructures.
    """
    doc_id_suffix = "empty01"
    tables = extract_tables_pdfplumber(empty_table_pdf, config, doc_id_suffix)

    assert len(tables) == 0, (
        "Header-only table must be filtered out: "
        "extract_tables_pdfplumber requires ≥ header + 1 data row"
    )


# ============================================================================
# Edge cases and error handling
# ============================================================================

def test_table_extraction_parser_exception(config):
    """extract_tables_pdfplumber must raise pdfminer.PDFSyntaxError on non-PDF bytes.

    The spec contract: the function raises on unrecoverable parse failure so the
    caller (rescue_pdf) can log a warning and continue the ladder.

    We assert pdfplumber.utils.exceptions.PdfminerException — the wrapper class
    pdfplumber raises around all pdfminer errors.  This is more specific than the
    base Exception, which would also pass for coding bugs like TypeError or
    AttributeError inside our code.
    """
    from pdfplumber.utils.exceptions import PdfminerException

    invalid_bytes = b"not a pdf"

    with pytest.raises(PdfminerException):
        extract_tables_pdfplumber(invalid_bytes, config, "test")


def test_pdf_rescue_ladder_empty_pdf(config):
    """Test rescue ladder with truly empty PDF (no content)."""
    minimal_pdf = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Count 0/Kids[]>>endobj
xref
0 3
0000000000 65535 f
0000000009 00000 n
0000000052 00000 n
trailer<</Size 3/Root 1 0 R>>
startxref
102
%%EOF"""

    # Patch unstructured at the rescue_pdf call site (sys.modules mock is global and
    # would otherwise return good fake content regardless of actual PDF bytes).
    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured', side_effect=Exception("no content")):
        result = pdf_rescue_ladder(
            raw_bytes=minimal_pdf,
            source_id="src_empty",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0
        )

    # Should fail viability — empty PDF yields no text
    assert result.viable is False


def test_table_chunking_with_no_tables(config):
    """Test table chunking with empty table list."""
    chunks = extract_and_chunk_tables(
        table_structures=[],
        doc_id="doc_test",
        ckb_id="ckb_test",
        heading_path=[],
        url_final="http://example.com",
        title="Test",
        config=config,
        chunk_index_start=0
    )

    assert chunks == [], "Empty table list should produce no chunks"


def test_persist_tables_json_with_empty_list(temp_cache_dir):
    """Test persist_tables_json with empty list (should do nothing)."""
    persist_tables_json(
        tables=[],
        doc_id="doc_test",
        ckb_id="ckb_test",
        cache_root=temp_cache_dir
    )

    # Should not create file
    tables_path = Path(temp_cache_dir) / "ckb_test" / "parsed" / "doc_test" / "tables.json"
    assert not tables_path.exists(), "Should not create file for empty table list"


# ============================================================================
# Gap 1 — Step 3 (pdfplumber text fallback) exercised
# ============================================================================

def test_pdf_rescue_ladder_step3_pdfplumber_fallback(simple_text_pdf, config):
    """Step 3 fires when both Unstructured and PyMuPDF fail.

    Both steps 1 and 2 are forced to raise so the ladder must reach step 3
    (pdfplumber page.extract_text() fallback).  The fixture PDF is a valid
    ReportLab-generated file that pdfplumber can parse without errors, so
    step 3 must succeed and return viable output.
    """
    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured',
               side_effect=Exception("unstructured unavailable")), \
         patch('rag.ingest.rescue_pdf.parse_pdf_pymupdf',
               side_effect=Exception("pymupdf unavailable")):

        result = pdf_rescue_ladder(
            raw_bytes=simple_text_pdf,
            source_id="src_step3",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0,
        )

    assert result.step_succeeded == 3, (
        f"Both steps 1 and 2 forced to fail — expected step 3, got step {result.step_succeeded}"
    )
    assert result.parser_used == "pdfplumber", (
        f"Expected parser_used='pdfplumber', got {result.parser_used!r}"
    )
    assert result.viable is True, "pdfplumber must parse the valid fixture PDF as viable"
    assert len(result.elements) > 0, "pdfplumber step 3 must produce at least one element"
    # Step 3 produces only NarrativeText (one element per page)
    assert all(e.element_type == "NarrativeText" for e in result.elements), (
        "pdfplumber text fallback must emit NarrativeText elements only"
    )
    assert result.rendered_used is False


# ============================================================================
# Gap 2 — Alpha-ratio gate in _check_viability
# ============================================================================

def test_check_viability_alpha_ratio_gate():
    """_check_viability has two gates: length AND alpha_ratio >= 0.50.

    A string that is long enough (>= 1000 chars) but consists almost entirely
    of digits/symbols must fail the alpha gate and return False.
    Conversely, a string that passes both gates must return True.
    """
    # --- fails alpha gate (only digits) ---
    numeric_text = "1234567890 " * 100          # 1100 chars, 0 alpha chars → ratio = 0.0
    assert len(numeric_text) >= 1000
    assert _check_viability(numeric_text, min_chars=1000, alpha_min=0.50) is False, (
        "All-digit text above length threshold must still fail alpha-ratio gate"
    )

    # --- borderline: just below alpha threshold ---
    # Build 1200-char string where 48% are alpha (below 0.50)
    alpha_part = "a" * 576          # 576 alpha chars
    symbol_part = "1" * 624         # 624 non-alpha
    borderline_text = alpha_part + symbol_part
    assert len(borderline_text) == 1200
    assert _check_viability(borderline_text, min_chars=1000, alpha_min=0.50) is False, (
        "48% alpha ratio must fail the 50% alpha gate"
    )

    # --- passes both gates ---
    good_text = "Machine learning is transforming industries. " * 30  # >1000 chars, high alpha
    assert len(good_text) >= 1000
    assert _check_viability(good_text, min_chars=1000, alpha_min=0.50) is True


def test_pdf_rescue_ladder_alpha_ratio_failure(simple_text_pdf, config):
    """Rescue ladder returns viable=False when all parsers yield symbol-heavy text.

    Parsers are mocked to return elements whose concatenated text is long enough
    (>= 1000 chars) but alpha_ratio < 0.50.  The ladder must fail viability at
    every step and return viable=False.
    """
    # Long numeric string: well over 1000 chars, zero alpha chars
    long_numeric = "0123456789 " * 200   # 2200 chars, alpha_ratio ≈ 0

    def _make_numeric_elements():
        return [
            DocumentElement(
                element_id=0,
                element_type="NarrativeText",
                text=long_numeric,
                metadata={},
                page_number=1,
                parent_id=None,
            )
        ]

    # pdfplumber is imported lazily inside step 3, so patch at the pdfplumber module level.
    mock_page = MagicMock()
    mock_page.extract_text.return_value = long_numeric
    mock_pdf_ctx = MagicMock()
    mock_pdf_ctx.__enter__.return_value.pages = [mock_page]

    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured',
               return_value=_make_numeric_elements()), \
         patch('rag.ingest.rescue_pdf.parse_pdf_pymupdf',
               return_value=_make_numeric_elements()), \
         patch('pdfplumber.open', return_value=mock_pdf_ctx):

        result = pdf_rescue_ladder(
            raw_bytes=simple_text_pdf,
            source_id="src_alphatest",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0,
        )

    assert result.viable is False, (
        "All parsers return long numeric text — alpha gate must reject every step"
    )


# ============================================================================
# Gap 3 — GROBID TEI element mapping beyond paragraph/title
# ============================================================================

def test_parse_pdf_grobid_figure_formula_footnote(paper_with_signals, config):
    """parse_pdf_grobid maps <figure>, <formula>, <note type='foot'> to the
    correct element_types: FigureCaption, Formula, Footer.

    A regression that breaks any of those branches is invisible if only
    Title and NarrativeText are asserted.
    """
    mock_tei = """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <text>
    <body>
      <div>
        <head>Introduction</head>
        <p>Body paragraph with substantive content about the topic.</p>
        <figure>
          <figDesc>Figure 1: Neural network architecture diagram showing layers.</figDesc>
        </figure>
        <formula xml:id="f1">E = mc^2 + \\sum_{{i}} w_i x_i</formula>
      </div>
      <div>
        <head>Methods</head>
        <p>Detailed methodology paragraph describing the approach used.</p>
        <note type="foot">1. Footnote referencing prior work in this area.</note>
      </div>
    </body>
  </text>
</TEI>"""

    with patch('httpx.Client') as mock_client:
        mock_response = Mock()
        mock_response.content = mock_tei.encode('utf-8')
        mock_response.raise_for_status = Mock()
        mock_client.return_value.__enter__.return_value.post.return_value = mock_response

        elements = parse_pdf_grobid(paper_with_signals, config)

    elem_types = {e.element_type for e in elements}

    # Section headings
    assert "Title" in elem_types, "TEI <head> must map to Title"
    # Paragraphs
    assert "NarrativeText" in elem_types, "TEI <p> must map to NarrativeText"
    # Figure caption
    assert "FigureCaption" in elem_types, (
        "TEI <figure><figDesc> must map to FigureCaption; "
        f"got element_types: {elem_types}"
    )
    # Formula
    assert "Formula" in elem_types, (
        "TEI <formula> must map to Formula; "
        f"got element_types: {elem_types}"
    )
    # Footnote
    assert "Footer" in elem_types, (
        "TEI <note type='foot'> must map to Footer; "
        f"got element_types: {elem_types}"
    )

    # Spot-check that metadata carries the right grobid_element key
    figures = [e for e in elements if e.element_type == "FigureCaption"]
    assert figures[0].metadata.get("grobid_element") == "figure"

    formulas = [e for e in elements if e.element_type == "Formula"]
    assert formulas[0].metadata.get("grobid_element") == "formula"

    footnotes = [e for e in elements if e.element_type == "Footer"]
    assert footnotes[0].metadata.get("grobid_element") == "footnote"


# ============================================================================
# Gap 4 — _has_paper_presignals with exactly 1 signal
# ============================================================================

@pytest.fixture
def abstract_only_pdf():
    """PDF with 'Abstract' heading but no DOI and no paper-subject metadata.

    Exactly 1 pre-signal (abstract present).  _has_paper_presignals requires
    ≥2 signals, so this PDF must return False.
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Quarterly Business Report", styles['Title']),
        Spacer(1, 0.2 * inch),
        Paragraph("Abstract", styles['Heading1']),
        Paragraph(
            "This report summarizes the quarterly performance metrics. "
            "Revenue increased significantly across all business units. "
            "Customer satisfaction scores reached a new company record. "
            * 5,
            styles['Normal']
        ),
        Paragraph("Introduction", styles['Heading1']),
        Paragraph(
            "This document presents the analysis of our quarterly results. "
            "All figures are reported in US dollars unless otherwise noted. "
            * 5,
            styles['Normal']
        ),
    ]
    doc.build(story)
    return buffer.getvalue()


def test_has_paper_presignals_exactly_one_signal(abstract_only_pdf):
    """Exactly 1 signal (Abstract present, no DOI, no paper metadata) → False.

    The spec says ≥2 signals → True.  A document with only the Abstract
    keyword must not be mistaken for a research paper.
    """
    result = _has_paper_presignals(abstract_only_pdf)
    assert result is False, (
        "Exactly 1 pre-signal (Abstract only) must return False — "
        "GROBID must not be triggered without ≥2 signals"
    )


def test_has_paper_presignals_two_signals_required(paper_with_signals):
    """Confirm the positive control still has ≥2 signals."""
    assert _has_paper_presignals(paper_with_signals) is True


# ============================================================================
# Gap 5 — Content type detection with conflicting signals
# ============================================================================

def test_detect_content_type_header_beats_magic_bytes():
    """HTTP Content-Type header takes priority over PDF magic bytes.

    A response carrying Content-Type: text/html that contains %PDF- magic
    bytes must resolve to 'html' — the header cascade position 1 beats
    magic bytes at position 2.
    """
    fetch_result = FetchResult(
        url_final="http://example.com/report",
        status_code=200,
        headers={"content-type": "text/html; charset=utf-8"},
        content_bytes=b"%PDF-1.4\nActual PDF content here",
        content_hash="abc123",
    )
    content_type = _detect_content_type(fetch_result, "http://example.com/report")
    assert content_type == "html", (
        "Content-Type: text/html header must beat %PDF- magic bytes "
        f"(got {content_type!r})"
    )


def test_detect_content_type_header_beats_pdf_extension():
    """HTTP Content-Type: text/html header beats .pdf URL extension."""
    fetch_result = FetchResult(
        url_final="http://example.com/file.pdf",
        status_code=200,
        headers={"content-type": "text/html"},
        content_bytes=b"<html><body>Dynamic content</body></html>",
        content_hash="abc123",
    )
    content_type = _detect_content_type(fetch_result, "http://example.com/file.pdf")
    assert content_type == "html", (
        "Content-Type: text/html must beat .pdf extension "
        f"(got {content_type!r})"
    )


def test_detect_content_type_magic_beats_html_extension():
    """PDF magic bytes beat an .html URL extension (position 2 > position 3)."""
    fetch_result = FetchResult(
        url_final="http://example.com/page.html",
        status_code=200,
        headers={},                           # No Content-Type header
        content_bytes=b"%PDF-1.6\nembedded pdf stream",
        content_hash="abc123",
    )
    content_type = _detect_content_type(fetch_result, "http://example.com/page.html")
    assert content_type == "pdf", (
        "%PDF- magic bytes must beat .html extension "
        f"(got {content_type!r})"
    )


# ============================================================================
# Gap 6 — Row/header length mismatch in table chunking
# ============================================================================

def test_table_chunk_short_row_padded(config):
    """A row shorter than the header list is right-padded with empty strings.

    The produced chunk must contain all header keys.  Missing values appear
    as 'Header: ' (empty value) — the separator and key must still be present.
    """
    table = TableStructure(
        table_index=0,
        table_id="tbl_mismatch_0000",
        page=1,
        caption=None,
        headers=["Product", "Q1", "Q2", "Q3"],
        rows=[["WidgetA", "100", "120"]],      # 3 cells, 4 headers → missing Q3
        header_mapping_confidence=1.0,
        raw_html=None,
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table],
        doc_id="doc_pad",
        ckb_id="ckb_test",
        heading_path=[],
        url_final="http://example.com",
        title="Test",
        config=config,
        chunk_index_start=0,
    )

    assert len(chunks) == 1
    row_text = chunks[0].text_norm
    # All four headers must appear as keys
    for header in ["Product", "Q1", "Q2", "Q3"]:
        assert f"{header}:" in row_text, (
            f"Padded row must include key '{header}:' even when cell is missing. "
            f"Got: {row_text!r}"
        )
    # The missing Q3 value appears as empty — key present, value empty
    assert "Q3: " in row_text or "Q3:" in row_text


def test_table_chunk_long_row_truncated_to_headers(config):
    """A row longer than the header list is truncated to the header count.

    Extra cells beyond len(headers) must be silently dropped.  The chunk
    must contain exactly len(headers) key-value pairs.
    """
    table = TableStructure(
        table_index=0,
        table_id="tbl_mismatch_0001",
        page=1,
        caption=None,
        headers=["Name", "Score"],
        rows=[["Alice", "95", "extra_col_A", "extra_col_B"]],  # 4 cells, 2 headers
        header_mapping_confidence=1.0,
        raw_html=None,
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table],
        doc_id="doc_trunc",
        ckb_id="ckb_test",
        heading_path=[],
        url_final="http://example.com",
        title="Test",
        config=config,
        chunk_index_start=0,
    )

    assert len(chunks) == 1
    row_text = chunks[0].text_norm
    assert "Name: Alice" in row_text
    assert "Score: 95" in row_text
    # Excess values must NOT appear as keys
    assert "extra_col_A" not in row_text, (
        "Extra cells beyond header count must be dropped"
    )
    assert "extra_col_B" not in row_text


# ============================================================================
# Gap 7 — Chunk index continuity with non-zero chunk_index_start
# ============================================================================

def test_table_chunk_index_continuity_nonzero_start(config):
    """Table chunks use chunk_index_start as their first index, not zero.

    When the pipeline has already emitted N text chunks, it calls
    extract_and_chunk_tables(chunk_index_start=N).  The first table chunk
    must have chunk_index == N, the second N+1, etc.
    """
    START = 47

    table = TableStructure(
        table_index=0,
        table_id="tbl_idx_0000",
        page=1,
        caption="Table 1: Results",          # emits a caption chunk first
        headers=["Metric", "Value"],
        rows=[["Accuracy", "0.92"], ["F1", "0.89"], ["AUC", "0.95"]],
        header_mapping_confidence=1.0,
        raw_html=None,
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table],
        doc_id="doc_idx",
        ckb_id="ckb_test",
        heading_path=["Results"],
        url_final="http://example.com/paper.pdf",
        title="Test Paper",
        config=config,
        chunk_index_start=START,
    )

    # caption chunk + 3 row chunks = 4 total
    assert len(chunks) == 4, f"Expected 4 chunks (1 caption + 3 rows), got {len(chunks)}"

    for expected_idx, chunk in enumerate(chunks, start=START):
        assert chunk.chunk_index == expected_idx, (
            f"chunk #{expected_idx - START}: expected chunk_index={expected_idx}, "
            f"got {chunk.chunk_index}"
        )

    # First chunk must be caption, rest must be rows
    assert chunks[0].chunk_type == "table_caption"
    assert all(c.chunk_type == "table_row" for c in chunks[1:])


def test_table_chunk_index_zero_start_unchanged(config):
    """Baseline: chunk_index_start=0 produces indices 0, 1, 2, ... (no regression)."""
    table = TableStructure(
        table_index=0,
        table_id="tbl_idx_0001",
        page=1,
        caption=None,
        headers=["Col"],
        rows=[["A"], ["B"]],
        header_mapping_confidence=1.0,
        raw_html=None,
    )

    chunks = extract_and_chunk_tables(
        table_structures=[table],
        doc_id="doc_zerostart",
        ckb_id="ckb_test",
        heading_path=[],
        url_final="http://example.com",
        title="Test",
        config=config,
        chunk_index_start=0,
    )

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# ============================================================================
# Gap 8 — Table augmentation fires when step 2 or step 3 wins
# ============================================================================

def test_table_augmentation_when_step2_wins(pdf_with_tables, config):
    """pdfplumber table augmentation runs even when step 2 (PyMuPDF) wins.

    Force step 1 to fail; let the real PyMuPDF parser run on the fixture PDF.
    The table_structures list must be non-empty because pdfplumber is always
    invoked after a viable step wins.
    """
    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured',
               side_effect=Exception("unstructured unavailable")):

        result = pdf_rescue_ladder(
            raw_bytes=pdf_with_tables,
            source_id="src_step2_tables",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0,
        )

    assert result.viable is True
    assert result.step_succeeded == 2, (
        f"Step 1 forced to fail — expected step 2 (PyMuPDF), got {result.step_succeeded}"
    )
    assert result.parser_used == "pymupdf"
    assert len(result.table_structures) >= 1, (
        "Table augmentation must populate table_structures when step 2 wins; "
        f"got {len(result.table_structures)} tables"
    )
    for ts in result.table_structures:
        assert isinstance(ts, TableStructure)


def test_table_augmentation_when_step3_wins(pdf_with_tables, config):
    """pdfplumber table augmentation runs even when step 3 (pdfplumber text) wins.

    Force both step 1 and step 2 to raise so the ladder reaches step 3.
    The same PDF is used for step 3 text extraction and table augmentation,
    so table_structures must be populated after step 3 succeeds.
    """
    with patch('rag.ingest.rescue_pdf.parse_pdf_unstructured',
               side_effect=Exception("unstructured unavailable")), \
         patch('rag.ingest.rescue_pdf.parse_pdf_pymupdf',
               side_effect=Exception("pymupdf unavailable")):

        result = pdf_rescue_ladder(
            raw_bytes=pdf_with_tables,
            source_id="src_step3_tables",
            ckb_id="ckb_test",
            config=config,
            grobid_available=False,
            elapsed_time=0.0,
        )

    assert result.viable is True
    assert result.step_succeeded == 3, (
        f"Steps 1+2 forced to fail — expected step 3 (pdfplumber), got {result.step_succeeded}"
    )
    assert result.parser_used == "pdfplumber"
    assert len(result.table_structures) >= 1, (
        "Table augmentation must populate table_structures when step 3 wins; "
        f"got {len(result.table_structures)} tables"
    )
    for ts in result.table_structures:
        assert isinstance(ts, TableStructure)


# ============================================================================
# Gap 1 — detect_doc_type() on PDF-derived elements
# ============================================================================

def _paper_elements():
    """Elements with Abstract + References headings (2 paper signals)."""
    return [
        DocumentElement(
            element_id=0, element_type="Title", text="Abstract",
            metadata={}, page_number=1, parent_id=None,
        ),
        DocumentElement(
            element_id=1, element_type="NarrativeText",
            text=(
                "This paper presents a novel approach to deep learning for time series. "
                "We demonstrate state-of-the-art results on multiple benchmark datasets. "
            ) * 6,
            metadata={}, page_number=1, parent_id=None,
        ),
        DocumentElement(
            element_id=2, element_type="Title", text="References",
            metadata={}, page_number=3, parent_id=None,
        ),
        DocumentElement(
            element_id=3, element_type="NarrativeText",
            text="[1] Smith et al. Deep Learning for Forecasting. NeurIPS 2023.",
            metadata={}, page_number=3, parent_id=None,
        ),
    ]


def test_detect_doc_type_paper_from_pdf_elements(config):
    """detect_doc_type() returns 'paper' when Abstract + References headings are present.

    _is_paper() requires ≥2 of {Abstract heading, References heading, DOI}.
    Abstract + References = 2 signals → must classify as 'paper'.
    This is the primary post-parse doc_type path for non-GROBID PDF parsers.
    """
    from rag.ingest.doc_type import detect_doc_type

    elements = _paper_elements()
    text_norm = " ".join(e.text for e in elements)

    result = detect_doc_type(elements, text_norm, parser_used="unstructured_pdf")

    assert result == "paper", (
        "Elements with Abstract + References headings must be classified as 'paper'; "
        f"got {result!r}"
    )


def test_detect_doc_type_grobid_shortcut_ignores_element_content(config):
    """parser_used='grobid' returns 'paper' immediately, regardless of element content.

    The grobid shortcut bypasses _is_paper() entirely.  Even plain NarrativeText
    elements with zero paper signals must produce 'paper' when parser_used='grobid'.
    A regression here would cause GROBID-parsed docs to be mislabelled.
    """
    from rag.ingest.doc_type import detect_doc_type

    elements = [
        DocumentElement(
            element_id=0, element_type="NarrativeText",
            text="Generic text with no academic signals whatsoever. No abstract, no references.",
            metadata={}, page_number=1, parent_id=None,
        ),
    ]
    text_norm = elements[0].text

    result = detect_doc_type(elements, text_norm, parser_used="grobid")

    assert result == "paper", (
        "parser_used='grobid' must return 'paper' unconditionally via shortcut; "
        f"got {result!r}"
    )


def test_detect_doc_type_non_paper_pdf_elements(config):
    """Plain business-report PDF elements with no paper signals must NOT be 'paper'.

    No 'Abstract' heading, no 'References' heading, no DOI → 0 paper signals.
    Result must be any label other than 'paper'.
    """
    from rag.ingest.doc_type import detect_doc_type

    para_text = (
        "This quarter showed strong revenue growth across all business units. "
        "Customer satisfaction metrics improved significantly year-over-year. "
        "Operational efficiency gains drove margin expansion in all segments. "
    )
    elements = [
        DocumentElement(
            element_id=0, element_type="Title", text="Company Quarterly Report",
            metadata={}, page_number=1, parent_id=None,
        ),
    ] + [
        DocumentElement(
            element_id=i + 1, element_type="NarrativeText", text=para_text,
            metadata={}, page_number=1, parent_id=None,
        )
        for i in range(5)
    ]
    text_norm = " ".join(e.text for e in elements)

    result = detect_doc_type(elements, text_norm, parser_used="pymupdf")

    assert result != "paper", (
        "Business report with no Abstract/References/DOI must not be 'paper'; "
        f"got {result!r}"
    )


# ============================================================================
# Gap 2 — evaluate_quality() uses correct f_parse for every PDF parser
# ============================================================================

def _viable_text() -> str:
    """Long, alpha-rich text that passes all viability gates."""
    return (
        "Machine learning and artificial intelligence are transforming industries globally. "
        "Deep learning models achieve remarkable accuracy on complex benchmark tasks. "
        "Natural language processing enables computers to understand human language. "
        "Computer vision allows machines to interpret visual information from images. "
    ) * 8  # ~1440 chars, high alpha ratio, no repeated short lines


def _viable_elements():
    """Minimal element list with structural diversity for quality scoring."""
    return [
        DocumentElement(
            element_id=0, element_type="Title", text="Test Document",
            metadata={}, page_number=1, parent_id=None,
        ),
        DocumentElement(
            element_id=1, element_type="NarrativeText", text=_viable_text(),
            metadata={}, page_number=1, parent_id=None,
        ),
    ]


@pytest.mark.parametrize("parser_used,expected_f_parse", [
    ("unstructured_pdf", 0.70),  # _PARSER_USED_TO_CONFIG_KEY → "unstructured"
    ("pymupdf",          0.60),  # → "pymupdf"
    ("pdfplumber",       0.55),  # → "pdfplumber"
    ("grobid",           0.95),  # → "grobid"
])
def test_evaluate_quality_pdf_parser_confidence(config, parser_used, expected_f_parse):
    """evaluate_quality() resolves PDF parser_used names to the correct f_parse values.

    _PARSER_USED_TO_CONFIG_KEY translates each PDF parser string to a key in
    parser_confidence_map.  A missing or wrong mapping silently falls back to 0.50,
    lowering quality scores for every PDF document without any visible error.
    """
    from rag.ingest.quality import evaluate_quality

    text = _viable_text()
    elements = _viable_elements()

    result = evaluate_quality(text, text, elements, parser_used, config)

    assert result.tier != "FAILED", (
        f"Viable text must not produce FAILED tier (parser_used={parser_used!r}, "
        f"tier={result.tier})"
    )
    assert result.signals["f_parse"] == pytest.approx(expected_f_parse, abs=1e-9), (
        f"parser_used={parser_used!r} must produce f_parse={expected_f_parse}; "
        f"got {result.signals['f_parse']!r}"
    )


def test_evaluate_quality_unknown_parser_fallback(config):
    """An unknown parser_used string falls back to f_parse=0.50, not zero or one.

    parser_confidence_map.get(config_key, 0.50) is the fallback.
    This must not crash, and must produce the neutral 0.50 midpoint so that
    unknown parsers are not silently penalised or rewarded.
    """
    from rag.ingest.quality import evaluate_quality

    text = _viable_text()
    elements = _viable_elements()

    result = evaluate_quality(text, text, elements, "totally_unknown_parser_xyz", config)

    assert result.tier != "FAILED"
    assert result.signals["f_parse"] == pytest.approx(0.50, abs=1e-9), (
        "Unknown parser must produce f_parse=0.50 fallback; "
        f"got {result.signals['f_parse']!r}"
    )


# ============================================================================
# Gap 3 — chunk_document() delegates to table_handler via table_structures param
# ============================================================================

def test_chunk_document_delegates_table_structures_appended_last(config):
    """chunk_document() appends structured table chunks after text chunks (Step 5).

    When a non-empty table_structures list is passed, the chunker must call
    extract_and_chunk_tables() and extend the result.  Chunk indices must be
    contiguous 0..N-1 across both text and table chunks, with table chunks
    appearing after text chunks.
    """
    from rag.ingest.chunker import chunk_document

    body_text = (
        "This document describes quarterly results across multiple product lines. "
        "Revenue increased significantly in all regions during the reporting period. "
    ) * 12

    elements = [
        DocumentElement(
            element_id=0, element_type="Title", text="Quarterly Results",
            metadata={}, page_number=1, parent_id=None,
        ),
        DocumentElement(
            element_id=1, element_type="NarrativeText", text=body_text,
            metadata={}, page_number=1, parent_id=None,
        ),
    ]

    table = TableStructure(
        table_index=0,
        table_id="tbl_deltest_0000",
        page=1,
        caption="Table 1: Revenue by Region",
        headers=["Region", "Q1", "Q2"],
        rows=[["North", "1.2M", "1.5M"], ["South", "0.9M", "1.1M"]],
        header_mapping_confidence=1.0,
        raw_html=None,
    )

    chunks = chunk_document(
        elements=elements,
        doc_id="doc_deltest",
        ckb_id="ckb_test",
        config=config,
        doc_type="other",
        url_final="http://example.com/report.pdf",
        title="Quarterly Results",
        table_structures=[table],
    )

    assert len(chunks) > 0

    # Indices must be contiguous 0..N-1
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks))), (
        f"Chunk indices must be contiguous 0..N-1; got {indices}"
    )

    # Table chunks (caption + 2 rows) must be present
    table_chunks = [c for c in chunks if c.chunk_type in ("table_caption", "table_row")]
    assert len(table_chunks) >= 3, (
        "Must produce ≥3 table chunks (1 caption + 2 rows); "
        f"got {len(table_chunks)} table chunks out of {len(chunks)} total"
    )

    # Table chunks must come AFTER text chunks (Step 5 appends last)
    text_chunks = [c for c in chunks if c.chunk_type not in ("table_caption", "table_row")]
    if text_chunks and table_chunks:
        last_text_idx = max(c.chunk_index for c in text_chunks)
        first_table_idx = min(c.chunk_index for c in table_chunks)
        assert first_table_idx > last_text_idx, (
            "Table chunks must be appended after all text chunks; "
            f"last text index={last_text_idx}, first table index={first_table_idx}"
        )


def test_chunk_document_none_table_structures_produces_no_table_chunks(config):
    """table_structures=None must not produce any table chunks (no spurious delegation).

    Regression guard: if the delegation check ever fires on None, it would
    emit empty or erroneous table chunks on HTML documents.
    """
    from rag.ingest.chunker import chunk_document

    elements = [
        DocumentElement(
            element_id=0, element_type="NarrativeText",
            text="This is a plain text document with no tables whatsoever. " * 20,
            metadata={}, page_number=1, parent_id=None,
        ),
    ]

    chunks = chunk_document(
        elements=elements,
        doc_id="doc_notables",
        ckb_id="ckb_test",
        config=config,
        url_final="http://example.com/plain.pdf",
        title="Plain Doc",
        table_structures=None,
    )

    table_chunks = [c for c in chunks if c.chunk_type in ("table_caption", "table_row")]
    assert len(table_chunks) == 0, (
        f"table_structures=None must produce zero table chunks; got {len(table_chunks)}"
    )


# ============================================================================
# Gap 4 — parse_pdf_unstructured on real PDF bytes (no sys.modules mock)
# ============================================================================

def test_parse_pdf_unstructured_real_bytes(simple_text_pdf, config, monkeypatch):
    """parse_pdf_unstructured produces valid DocumentElements from real PDF bytes.

    Clears the sys.modules mock that _make_mock_partition_module() injects so
    the real Unstructured library is used.  Skips if unstructured[pdf] is not
    installed in this environment.

    Asserts the real parser contract:
    - ≥1 DocumentElement with non-empty text
    - page_number populated from real Unstructured metadata
    - Extracted text contains content from the fixture PDF
    """
    import sys
    import importlib

    # Remove any mock entries injected by earlier tests
    for key in list(sys.modules.keys()):
        if "unstructured" in key:
            monkeypatch.delitem(sys.modules, key, raising=False)

    # Skip if the real library is not installed
    try:
        importlib.import_module("unstructured.partition.pdf")
    except Exception:
        pytest.skip("unstructured[pdf] not installed — skipping real-bytes test")

    elements = parse_pdf_unstructured(simple_text_pdf, config)

    assert len(elements) > 0, (
        "Real Unstructured must extract ≥1 element from the fixture PDF"
    )

    for elem in elements:
        assert isinstance(elem, DocumentElement)
        assert elem.text, "Every element must have non-empty text"
        assert elem.element_id is not None

    # Real Unstructured must populate page_number from metadata
    paged = [e for e in elements if e.page_number is not None]
    assert len(paged) > 0, (
        "Real Unstructured must set page_number on ≥1 element"
    )

    # Fixture PDF contains these phrases — at least one must appear
    full_text = " ".join(e.text for e in elements)
    assert any(
        kw in full_text
        for kw in ("Simple", "Machine", "learning", "artificial", "intelligence", "Data")
    ), (
        "Real Unstructured must extract fixture content. "
        f"Got {len(elements)} elements, first 300 chars: {full_text[:300]!r}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
