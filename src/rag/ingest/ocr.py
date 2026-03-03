"""OCR fallback for near-empty PDFs.

Per CP-13 / PHASE1_CKB_BUILD_SPEC.md §10 + spec_patch_pdf_quality.md PQ-02.
"""

import logging
import time
from dataclasses import dataclass

import fitz
from PIL import Image
import pytesseract

logger = logging.getLogger(__name__)

try:
    import numpy as _np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False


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


def _find_gap_col(image: Image.Image):
    """Find the white-gap column index for multi-column detection.

    Args:
        image: PIL Image (RGB or L)

    Returns:
        Absolute x-coordinate of the gap column, or None if not multi-column.
    """
    w, h = image.size
    if w < 400 or h < 300:
        return None

    gray = image.convert("L")
    top = int(h * 0.20)
    bottom = int(h * 0.80)
    center_region = gray.crop((0, top, w, bottom))
    cr_h = center_region.height

    col_start = int(w * 0.30)
    col_end = int(w * 0.70)
    n_cols = col_end - col_start
    if n_cols <= 0:
        return None

    if _NUMPY_AVAILABLE:
        arr = _np.array(center_region)[:, col_start:col_end]
        col_means = arr.mean(axis=0).tolist()
    else:
        pixels = center_region.load()
        col_means = []
        for x in range(col_start, col_end):
            total = sum(pixels[x, y] for y in range(cr_h))
            col_means.append(total / cr_h)

    # Find the BRIGHTEST column in the center range — a white gap has high brightness
    max_idx = max(range(len(col_means)), key=lambda i: col_means[i])
    max_brightness = col_means[max_idx]
    max_col_x = col_start + max_idx  # absolute x in original image

    # 40-pixel band around the brightest column
    band_start = max(0, max_idx - 20)
    band_end = min(len(col_means), max_idx + 20)
    band_vals = col_means[band_start:band_end]
    band_mean = sum(band_vals) / len(band_vals) if band_vals else 0.0

    # Surrounding columns (outside the band) must be DARKER — filters blank-white pages
    # where there is no contrast between gap and text columns.
    non_band = col_means[:band_start] + col_means[band_end:]
    non_band_mean = sum(non_band) / len(non_band) if non_band else 255.0

    if max_brightness > 200 and band_mean > 210 and non_band_mean < 220:
        return max_col_x
    return None


def _is_multi_column_image(image: Image.Image) -> bool:
    """Detect if a PIL image has a two-column layout with a white center gap.

    Args:
        image: PIL Image

    Returns:
        True if a white center gap consistent with two-column layout is detected.
    """
    return _find_gap_col(image) is not None


def _ocr_multi_column(image: Image.Image, page_idx: int) -> str:
    """OCR a two-column image by splitting at the detected center gap.

    Each column half is OCR'd with PSM 6 (uniform block). Results are
    concatenated: left column text + newline + right column text.

    Args:
        image: PIL Image of the full page
        page_idx: Page index (0-based) for logging

    Returns:
        Concatenated OCR text from left and right columns.
    """
    gap_col = _find_gap_col(image)
    if gap_col is None:
        gap_col = image.width // 2

    left_half = image.crop((0, 0, gap_col, image.height))
    right_half = image.crop((gap_col, 0, image.width, image.height))

    logger.debug("OCR page %d: multi_column=True, gap_col=%d", page_idx, gap_col)

    left_text = pytesseract.image_to_string(left_half, config="--psm 6")
    right_text = pytesseract.image_to_string(right_half, config="--psm 6")

    return left_text.strip() + "\n" + right_text.strip()


def ocr_fallback(raw_bytes: bytes, config) -> OCRResult:
    """Run Tesseract OCR on PDF bytes with page cap and time cap.

    Rasterizes each page at 300 DPI with PyMuPDF, feeds to pytesseract.
    Uses PSM 1 (auto+OSD) with fallback to PSM 3 on OSD error.
    Splits two-column pages before OCR to avoid interleaving.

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
        # PQ-02: rasterize at 300 DPI (was default 72 DPI)
        pix = page.get_pixmap(matrix=fitz.Matrix(300 / 72, 300 / 72))
        image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        def _tesseract_call(img) -> str:
            """Try PSM 1 (OSD-aware), fall back to PSM 3 on OSD data error."""
            try:
                result = pytesseract.image_to_string(img, config="--psm 1")
                logger.debug("OCR: using PSM 1")
                return result
            except (pytesseract.TesseractError, OSError) as e:
                logger.debug("OCR PSM 1 failed on page %d, retrying with PSM 3: %s", i, e)
                return pytesseract.image_to_string(img, config="--psm 3")

        try:
            if _is_multi_column_image(image):
                page_text = _ocr_multi_column(image, i)
            else:
                page_text = _tesseract_call(image)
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
