"""Tests for PQ-01: PDF rescue ladder reorder + column-aware PyMuPDF.

Uses in-memory PDF bytes (via fitz) or mocked parsers. No Ollama/Qdrant required.
"""
import pytest
from unittest.mock import patch, MagicMock
import fitz  # PyMuPDF

from rag.config import CKBConfig


def _make_config(extra_budgets=None):
    budgets = {
        "per_source_total_budget_s": 120,
        "unstructured_pdf_min_budget_s": 30,
    }
    if extra_budgets:
        budgets.update(extra_budgets)
    return CKBConfig(config_version="phase1_v1", runtime={
        "budgets": budgets,
        "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
        "optional_services": {"grobid": {"enabled": False}},
    })


def _make_text_pdf(text: str) -> bytes:
    """Create a minimal single-page text-based PDF in memory."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), text, fontsize=12)
    buf = doc.tobytes()
    doc.close()
    return buf


class TestLadderOrder:
    def test_pymupdf_is_step1(self):
        """PyMuPDF must be tried first for text-based PDFs."""
        pdf_bytes = _make_text_pdf(
            "This is a long enough document with lots of alphabetic content. " * 20
        )
        config = _make_config()

        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        result = pdf_rescue_ladder(
            raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
            config=config, grobid_available=False, elapsed_time=0.0
        )
        assert result.viable is True
        assert result.parser_used == "pymupdf"
        assert result.step_succeeded == 1

    def test_pdfplumber_is_step2_when_pymupdf_fails(self):
        """pdfplumber must be tried second (step_succeeded=2)."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        config = _make_config()
        pdf_bytes = _make_text_pdf(
            "Enough content for pdfplumber to extract. " * 30
        )

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]):
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=0.0
            )
        assert result.viable is True
        assert result.parser_used == "pdfplumber"
        assert result.step_succeeded == 2

    def test_unstructured_is_step3(self):
        """Unstructured must be tried third (step_succeeded=3)."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        from rag.models.elements import DocumentElement
        config = _make_config()
        pdf_bytes = _make_text_pdf("x")

        mock_elements = [DocumentElement(
            element_id=0, element_type="NarrativeText",
            text="Sufficient content with alphabetic words. " * 30, metadata={}, page_number=1
        )]

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]), \
             patch("rag.ingest.rescue_pdf.parse_pdf_unstructured", return_value=mock_elements):
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=0.0
            )
        assert result.viable is True
        assert result.parser_used == "unstructured_pdf"
        assert result.step_succeeded == 3

    def test_budget_guard_skips_unstructured(self):
        """With <30s remaining, Step 3 (Unstructured) is skipped."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        config = _make_config()
        pdf_bytes = _make_text_pdf("x")

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]), \
             patch("rag.ingest.rescue_pdf.parse_pdf_unstructured") as mock_unstructured:
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=100.0
            )
        mock_unstructured.assert_not_called()
        assert result.time_budget_hit is True


class TestColumnAwarePyMuPDF:
    def test_single_column_order_unchanged(self):
        """Full-width blocks (single-column) must not trigger multi-column reorder."""
        from rag.ingest.parse_pdf import parse_pdf_pymupdf

        config = CKBConfig(config_version="phase1_v1", runtime={})
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4
        for i in range(5):
            page.insert_text((50, 100 + i * 60), f"Section {i} content text block.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        elements = parse_pdf_pymupdf(pdf_bytes, config)
        texts = [e.text for e in elements if e.text]
        assert len(texts) >= 4, "Single-column PDF should produce multiple elements"
        all_text = " ".join(texts)
        assert all_text.index("Section 0") < all_text.index("Section 4"), \
            "Single-column: top-to-bottom order must be preserved"

    def test_two_column_left_before_right(self):
        """Left-column blocks must appear before right-column blocks in output."""
        from rag.ingest.parse_pdf import parse_pdf_pymupdf

        config = CKBConfig(config_version="phase1_v1", runtime={})
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4, width=595 pts
        for i in range(4):
            page.insert_text((50, 100 + i * 60), f"LEFT_COL_{i} content text here.", fontsize=10)
        for i in range(4):
            page.insert_text((310, 110 + i * 60), f"RIGHT_COL_{i} content text here.", fontsize=10)
        pdf_bytes = doc.tobytes()
        doc.close()

        elements = parse_pdf_pymupdf(pdf_bytes, config)
        texts = [e.text for e in elements if e.text]
        all_text = " ".join(texts)

        left_positions = [all_text.index(f"LEFT_COL_{i}") for i in range(4) if f"LEFT_COL_{i}" in all_text]
        right_positions = [all_text.index(f"RIGHT_COL_{i}") for i in range(4) if f"RIGHT_COL_{i}" in all_text]

        assert left_positions, "Left column blocks must be present in output"
        assert right_positions, "Right column blocks must be present in output"
        assert max(left_positions) < min(right_positions), \
            "All left-column blocks must appear before all right-column blocks"
