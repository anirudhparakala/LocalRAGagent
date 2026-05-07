"""PDF rescue ladder with 3-step viability gating + GROBID conditional + table augmentation.

Per PHASE1_CKB_BUILD_SPEC.md §7.2 + spec_patch_pdf_quality.md PQ-01.

Step order (PQ-01):
- GROBID (conditional, unchanged position)
- Step 1: PyMuPDF
- Step 2: pdfplumber text extraction
- Step 3: Unstructured (with budget guard)
- Table augmentation: pymupdf4llm table extraction (runs after viable step found)
"""

import logging
import time
from typing import Any

from .rescue_html import RescueResult, _extract_text_norm, _check_viability, _check_time_budget
from .parse_pdf import (
    parse_pdf_unstructured,
    parse_pdf_pymupdf,
    parse_pdf_grobid,
    extract_tables_pymupdf4llm,
    GrobidError,
    _has_paper_presignals,
)
from .normalize import normalize_text

logger = logging.getLogger(__name__)


def pdf_rescue_ladder(
    raw_bytes: bytes,
    source_id: str,
    ckb_id: str,
    config: Any,
    grobid_available: bool,
    elapsed_time: float,
) -> RescueResult:
    """Execute PDF rescue ladder with viability gating.

    Steps (PQ-01 reorder):
    - GROBID (conditional): if grobid_available AND _has_paper_presignals()
    - Step 1: PyMuPDF → viability check
    - Step 2: pdfplumber text fallback → viability check
    - Step 3: Unstructured (with budget guard) → viability check
    - Table augmentation: pymupdf4llm table extraction (runs after viable step found)

    Args:
        raw_bytes: Raw PDF bytes
        source_id: Source identifier
        ckb_id: CKB identifier
        config: CKBConfig object
        grobid_available: Whether GROBID is available (checked at ingest start)
        elapsed_time: Time already spent on this source (seconds)

    Returns:
        RescueResult with step succeeded, parser used, elements, viability, table_structures
    """
    # Get config values
    budgets = config.runtime.get('budgets', {})
    viability = config.runtime.get('viability', {})
    per_source_budget_s = budgets.get('per_source_total_budget_s', 120)
    unstructured_pdf_min_budget_s = budgets.get('unstructured_pdf_min_budget_s', 30)  # PQ-01
    viable_min_chars = viability.get('viable_min_chars', 1000)
    alpha_min_ratio = viability.get('alpha_min_ratio', 0.50)
    boiler_dom = viability.get('boilerplate_dominance_ratio', 0.60)

    # CB02-M9: live budget tracking — elapsed_time is stale (captured before ladder entry)
    ladder_start = time.time()

    def _elapsed() -> float:
        """Total source elapsed time: before ladder + within ladder."""
        return elapsed_time + (time.time() - ladder_start)

    time_budget_hit = False
    best_result = None
    table_structures = []

    # Generate doc_id_suffix for table_id generation (need source_id)
    doc_id_suffix = source_id[-6:] if len(source_id) >= 6 else source_id

    # -----------------------------------------------------------------------
    # GROBID conditional (unchanged — stays at top)
    # -----------------------------------------------------------------------
    if grobid_available and _has_paper_presignals(raw_bytes):
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("GROBID: Paper pre-signals detected, trying GROBID")
            try:
                elements = parse_pdf_grobid(raw_bytes, config)
                text_norm = _extract_text_norm(elements)
                viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

                if viable:
                    logger.info("PDF rescue ladder: GROBID succeeded")
                    try:
                        table_structures = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
                    except Exception as e:
                        logger.warning("table extraction failed: %s", e)
                        table_structures = []

                    result = RescueResult(
                        step_succeeded=1,
                        parser_used='grobid',
                        elements=elements,
                        viable=True,
                        rendered_used=False,
                        time_budget_hit=False
                    )
                    result.table_structures = table_structures
                    return result
                else:
                    logger.debug("GROBID: Not viable, falling through")
            except GrobidError as e:
                logger.warning("GROBID parsing failed: %s", e)
        else:
            time_budget_hit = True

    # -----------------------------------------------------------------------
    # Step 1: PyMuPDF (was Step 2)
    # -----------------------------------------------------------------------
    if not time_budget_hit and _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 1: PyMuPDF")
        try:
            elements = parse_pdf_pymupdf(raw_bytes, config)
            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

            if viable:
                logger.info("PDF rescue ladder: Step 1 succeeded (pymupdf)")
                try:
                    table_structures = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
                except Exception as e:
                    logger.warning("table extraction failed: %s", e)
                    table_structures = []

                result = RescueResult(
                    step_succeeded=1,
                    parser_used='pymupdf',
                    elements=elements,
                    viable=True,
                    rendered_used=False,
                    time_budget_hit=False
                )
                result.table_structures = table_structures
                return result
            else:
                best_result = RescueResult(
                    step_succeeded=1,
                    parser_used='pymupdf',
                    elements=elements,
                    viable=False,
                    rendered_used=False,
                    time_budget_hit=False
                )
                logger.debug("Step 1: Not viable (text_len=%d)", len(text_norm))

        except Exception as e:
            logger.debug("Step 1 failed: %s", e)
    elif not time_budget_hit:
        time_budget_hit = True
        logger.warning("Time budget exhausted before Step 1 (PyMuPDF)")

    # -----------------------------------------------------------------------
    # Step 2: pdfplumber text extraction (was Step 3)
    # -----------------------------------------------------------------------
    if not time_budget_hit and _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 2: pdfplumber text fallback")
        try:
            import pdfplumber
            from io import BytesIO
            from ..models.elements import DocumentElement

            pdf_file = BytesIO(raw_bytes)
            elements = []
            elem_id = 0

            with pdfplumber.open(pdf_file) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text()
                    if page_text:
                        elements.append(DocumentElement(
                            element_id=elem_id,
                            element_type="NarrativeText",
                            text=page_text.strip(),
                            metadata={},
                            page_number=page_num,
                            parent_id=None
                        ))
                        elem_id += 1

            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

            if viable:
                logger.info("PDF rescue ladder: Step 2 succeeded (pdfplumber)")
                try:
                    table_structures = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
                except Exception as e:
                    logger.warning("table extraction failed: %s", e)
                    table_structures = []

                result = RescueResult(
                    step_succeeded=2,
                    parser_used='pdfplumber',
                    elements=elements,
                    viable=True,
                    rendered_used=False,
                    time_budget_hit=False
                )
                result.table_structures = table_structures
                return result
            else:
                if not best_result or len(elements) > len(best_result.elements):
                    best_result = RescueResult(
                        step_succeeded=2,
                        parser_used='pdfplumber',
                        elements=elements,
                        viable=False,
                        rendered_used=False,
                        time_budget_hit=False
                    )
                logger.debug("Step 2: Not viable (text_len=%d)", len(text_norm))

        except Exception as e:
            logger.debug("Step 2 failed: %s", e)
    elif not time_budget_hit:
        time_budget_hit = True

    # -----------------------------------------------------------------------
    # Step 3: Unstructured (was Step 1) — with budget guard
    # -----------------------------------------------------------------------
    remaining = per_source_budget_s - _elapsed()
    if not time_budget_hit and remaining >= unstructured_pdf_min_budget_s:
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("Step 3: Unstructured PDF (%.1fs remaining)", remaining)
            try:
                elements = parse_pdf_unstructured(raw_bytes, config)
                text_norm = _extract_text_norm(elements)
                viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

                if viable:
                    logger.info("PDF rescue ladder: Step 3 succeeded (unstructured_pdf)")
                    try:
                        table_structures = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)
                    except Exception as e:
                        logger.warning("table extraction failed: %s", e)
                        table_structures = []

                    result = RescueResult(
                        step_succeeded=3,
                        parser_used='unstructured_pdf',
                        elements=elements,
                        viable=True,
                        rendered_used=False,
                        time_budget_hit=False
                    )
                    result.table_structures = table_structures
                    return result
                else:
                    if not best_result or len(elements) > len(best_result.elements):
                        best_result = RescueResult(
                            step_succeeded=3,
                            parser_used='unstructured_pdf',
                            elements=elements,
                            viable=False,
                            rendered_used=False,
                            time_budget_hit=False
                        )
                    logger.debug("Step 3: Not viable (text_len=%d)", len(text_norm))

            except Exception as e:
                logger.debug("Step 3 failed: %s", e)
        else:
            time_budget_hit = True
    elif not time_budget_hit:
        # Budget guard fired — not enough remaining budget for Unstructured
        logger.warning(
            "Skipping Unstructured PDF step: only %.1fs remaining (min=%.1fs)",
            remaining, unstructured_pdf_min_budget_s
        )
        time_budget_hit = True

    # All steps exhausted
    if best_result:
        best_result.time_budget_hit = time_budget_hit
        logger.warning(
            "PDF rescue ladder: All steps failed viability, returning best attempt (step %d, %s)",
            best_result.step_succeeded,
            best_result.parser_used
        )
        return best_result
    else:
        # No parsable output at all
        logger.error("PDF rescue ladder: All steps failed completely")
        return RescueResult(
            step_succeeded=0,
            parser_used='none',
            elements=[],
            viable=False,
            rendered_used=False,
            time_budget_hit=time_budget_hit
        )
