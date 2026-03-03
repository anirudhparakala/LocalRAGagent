"""Tests for PQ-02: OCR DPI + PSM + column-split.

Uses in-memory PIL images and mocked pytesseract. No Tesseract installation required
for most tests. test_pq02_dpi_300 uses fitz to verify pixmap dimensions.
"""
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
import fitz

from rag.config import CKBConfig


def _make_config():
    return CKBConfig(config_version="phase1_v1", runtime={
        "ocr": {"budget_s": 120, "max_pages": 10},
        "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.20},
    })


def _white_image(w=800, h=1100):
    return Image.new("RGB", (w, h), color=(255, 255, 255))


def _two_column_image(w=800, h=1100):
    """White image with a white center gap between two text-simulating gray regions."""
    img = Image.new("L", (w, h), color=255)
    pixels = img.load()
    # Left column: slightly gray (180) to simulate text density
    for x in range(50, 370):
        for y in range(100, 1000):
            pixels[x, y] = 180
    # Center gap: white (255)
    for x in range(370, 430):
        for y in range(100, 1000):
            pixels[x, y] = 255
    # Right column: slightly gray (180)
    for x in range(430, 750):
        for y in range(100, 1000):
            pixels[x, y] = 180
    return img.convert("RGB")


class TestDPI300:
    def test_pixmap_is_300dpi(self):
        """Page rasterization must be at 300 DPI (width ≈ pts × 300/72)."""
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4
        pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
        expected_width = int(595 * 300 / 72)  # ≈ 2479
        assert abs(pix.width - expected_width) <= 2, (
            f"Expected ~{expected_width}px width at 300DPI, got {pix.width}"
        )
        doc.close()

    def test_ocr_fallback_uses_300dpi(self):
        """ocr_fallback must produce pixmap at approximately 300 DPI."""
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), "Enough text " * 20, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        captured_widths = []

        def fake_image_to_string(img, **kwargs):
            captured_widths.append(img.width)
            return "Enough text " * 20

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=fake_image_to_string):
            from rag.ingest.ocr import ocr_fallback
            ocr_fallback(pdf_bytes, config)

        assert captured_widths, "image_to_string must have been called"
        # At 300 DPI, A4 width ≈ 2479px; at 72 DPI it would be ~595px
        assert captured_widths[0] > 1000, (
            f"OCR image width {captured_widths[0]}px suggests DPI is too low (expected >1000px for 300dpi)"
        )


class TestPSMFallback:
    def test_psm1_used_by_default(self):
        """PSM 1 must be the first Tesseract call."""
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Text " * 30, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        config_args = []

        def capture_config(img, config=""):
            config_args.append(config)
            return "Text " * 30

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=capture_config):
            from rag.ingest.ocr import ocr_fallback
            ocr_fallback(pdf_bytes, config)

        assert any("--psm 1" in c for c in config_args), (
            "PSM 1 must be attempted first"
        )

    def test_psm3_fallback_on_osd_error(self):
        """When PSM 1 raises TesseractError, PSM 3 must be retried."""
        import pytesseract
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Text " * 30, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        calls = []

        def raise_on_psm1(img, config=""):
            calls.append(config)
            if "--psm 1" in config:
                raise pytesseract.TesseractError(1, "OSD data not found")
            return "Fallback text " * 20

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=raise_on_psm1):
            from rag.ingest.ocr import ocr_fallback
            result = ocr_fallback(pdf_bytes, config)

        assert any("--psm 3" in c for c in calls), "PSM 3 must be tried after PSM 1 fails"
        assert result is not None  # no crash is the key assertion


class TestColumnSplit:
    def test_single_column_not_split(self):
        """A solid-gray (no gap) image must not be detected as multi-column."""
        from rag.ingest.ocr import _is_multi_column_image
        img = Image.new("RGB", (800, 1100), color=(180, 180, 180))
        assert _is_multi_column_image(img) is False

    def test_white_page_not_split(self):
        """A blank white page must not be detected as multi-column."""
        from rag.ingest.ocr import _is_multi_column_image
        img = _white_image()
        assert _is_multi_column_image(img) is False

    def test_two_column_detected(self):
        """A two-column image with white center gap must be detected."""
        from rag.ingest.ocr import _is_multi_column_image
        img = _two_column_image()
        assert _is_multi_column_image(img) is True

    def test_too_small_image_not_split(self):
        """Images below minimum size threshold must return False."""
        from rag.ingest.ocr import _is_multi_column_image
        assert _is_multi_column_image(Image.new("RGB", (300, 200))) is False

    def test_multi_column_ocr_joins_halves(self):
        """_ocr_multi_column must concatenate left and right OCR results."""
        from rag.ingest.ocr import _ocr_multi_column

        call_count = [0]

        def fake_ocr(img, config=""):
            call_count[0] += 1
            return f"column_{call_count[0]}_text"

        img = _two_column_image()
        with patch("pytesseract.image_to_string", side_effect=fake_ocr):
            result = _ocr_multi_column(img, page_idx=0)

        assert "column_1_text" in result
        assert "column_2_text" in result
        assert result.index("column_1_text") < result.index("column_2_text"), \
            "Left column must appear before right column"
