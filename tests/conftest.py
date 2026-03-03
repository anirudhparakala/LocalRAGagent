"""Shared pytest fixtures for the RAG test suite.

This module is auto-discovered by pytest. Fixtures here are available
in all test files without explicit import.
"""

from pathlib import Path

import pytest


@pytest.fixture(scope="session", autouse=True)
def minimal_scanned_pdf():
    """Create a minimal blank single-page PDF for OCR tests.

    Generated once per test session; the file is never committed to the repo.
    PyMuPDF rasterizes for real; pytesseract is mocked per individual test so
    Tesseract does not need to be installed in the CI environment.

    Returns:
        pathlib.Path to tests/fixtures/minimal_scanned.pdf
    """
    fixtures_dir = Path(__file__).parent / "fixtures"
    fixtures_dir.mkdir(exist_ok=True)
    out = fixtures_dir / "minimal_scanned.pdf"
    if not out.exists():
        import fitz  # PyMuPDF

        doc = fitz.open()
        doc.new_page()
        doc.save(str(out))
        doc.close()
    return out
