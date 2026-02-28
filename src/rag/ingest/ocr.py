"""OCR fallback for near-empty PDFs.

Per CP-13 / PHASE1_CKB_BUILD_SPEC.md §10.
"""

import time
from dataclasses import dataclass

import fitz
from PIL import Image
import pytesseract


@dataclass
class OCRResult:
    """Result of OCR fallback processing.

    Attributes:
        text: Full OCR-extracted text (concatenated across pages)
        pages_processed: Number of pages OCR was run on
        viable: True if text passes viability thresholds after OCR
        ocr_time_ms: Wall-clock time for OCR execution
        quality_signals: Signals to merge into doc.quality_signals_json
                         (keys: ocr_char_count, ocr_alpha_ratio)
    """
    text: str
    pages_processed: int
    viable: bool
    ocr_time_ms: int
    quality_signals: dict


class OCRTimeoutError(Exception):
    """Raised by ocr_fallback() when OCR exceeds config.runtime["ocr"]["budget_s"] time cap."""


class OCRError(Exception):
    """Raised by ocr_fallback() when Tesseract process errors (non-timeout failure)."""


def ocr_fallback(raw_bytes: bytes, config) -> OCRResult:
    """Run Tesseract OCR on PDF bytes with page cap and time cap.

    Rasterizes each page with PyMuPDF, feeds to pytesseract, concatenates
    results. Checks budget after each page.

    Args:
        raw_bytes: PDF file bytes
        config: CKBConfig with runtime.ocr settings

    Returns:
        OCRResult with extracted text and viability flag

    Raises:
        OCRTimeoutError: If OCR exceeds budget_s time limit
        OCRError: If Tesseract process fails (including TesseractNotFoundError)
    """
    budget_s = config.runtime["ocr"]["budget_s"]
    max_pages = config.runtime["ocr"]["max_pages"]
    start = time.time()
    pages_processed = 0
    page_texts = []

    doc = fitz.open(stream=raw_bytes, filetype="pdf")
    for i in range(min(doc.page_count, max_pages)):
        if (time.time() - start) >= budget_s:
            raise OCRTimeoutError(
                f"OCR exceeded {budget_s}s budget after {pages_processed} pages"
            )
        page = doc[i]
        pix = page.get_pixmap()
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        try:
            page_text = pytesseract.image_to_string(image)
        except Exception as exc:
            if isinstance(exc, OCRTimeoutError):
                raise
            raise OCRError(f"Tesseract failed on page {i}: {exc}") from exc
        page_texts.append(page_text)
        pages_processed += 1

    text = "\n".join(page_texts)
    ocr_time_ms = int((time.time() - start) * 1000)
    alpha_chars = sum(1 for c in text if c.isalpha())
    alpha_ratio = alpha_chars / max(1, len(text))
    viable = (
        len(text) >= config.runtime["viability"]["viable_min_chars"]
        and alpha_ratio >= config.runtime["viability"]["alpha_min_ratio"]
    )
    return OCRResult(
        text=text,
        pages_processed=pages_processed,
        viable=viable,
        ocr_time_ms=ocr_time_ms,
        quality_signals={
            "ocr_char_count": len(text),
            "ocr_alpha_ratio": round(alpha_ratio, 4),
        },
    )
