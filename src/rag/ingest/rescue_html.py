"""HTML rescue ladder with 5-step viability gating.

Per PHASE1_CKB_BUILD_SPEC.md §7.1.
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Any, Optional

from ..models.elements import DocumentElement
from .parse_html import parse_html, parse_html_trafilatura
from .fetcher import rendered_fetch, RenderError, RenderTimeoutError, RenderCrashError
from .spa_detect import detect_spa
from .cache import cache_rendered_result

logger = logging.getLogger(__name__)


@dataclass
class RescueResult:
    """Result of HTML rescue ladder.

    Attributes:
        step_succeeded: 1–5 per §7.1, or 0 if all failed
        parser_used: Parser identifier (unstructured, trafilatura, unstructured_rendered, trafilatura_rendered)
        elements: List of DocumentElement (empty if all steps failed)
        viable: True if viability passed at any step
        rendered_used: True if Playwright rendered fetch was triggered
        time_budget_hit: True if per-source budget was hit during ladder
        table_structures: List of TableStructure (PDF only, empty for HTML)
    """
    step_succeeded: int
    parser_used: str
    elements: List[DocumentElement]
    viable: bool
    rendered_used: bool
    time_budget_hit: bool
    table_structures: list = None

    def __post_init__(self):
        if self.table_structures is None:
            self.table_structures = []


def html_rescue_ladder(
    url: str,
    raw_bytes: bytes,
    source_id: str,
    ckb_id: str,
    config: Any,
    playwright_available: bool,
    elapsed_time: float
) -> RescueResult:
    """Execute 5-step HTML rescue ladder with viability gating.

    Steps (§7.1):
    1. Unstructured on raw_bytes → viability check
    2. trafilatura on raw_bytes → viability check
    3. SPA detection → rendered_fetch (if SPA detected and playwright_available)
    4. Unstructured on rendered_bytes → viability check
    5. trafilatura on rendered_bytes → viability check

    Stops at first viable output. Returns best viable result or final attempt.

    Args:
        url: Source URL
        raw_bytes: Raw HTML bytes from basic fetch
        source_id: Source identifier
        ckb_id: CKB identifier
        config: CKBConfig object
        playwright_available: Whether Playwright is available (checked once at ingest start)
        elapsed_time: Time already spent on this source (seconds)

    Returns:
        RescueResult with step succeeded, parser used, elements, viability
    """
    # Get config values
    budgets = config.runtime.get('budgets', {})
    viability = config.runtime.get('viability', {})
    per_source_budget_s = budgets.get('per_source_total_budget_s', 120)
    viable_min_chars = viability.get('viable_min_chars', 1000)
    alpha_min_ratio = viability.get('alpha_min_ratio', 0.50)
    boiler_dom = viability.get('boilerplate_dominance_ratio', 0.60)

    # CB02-A: live budget tracking — elapsed_time is stale (captured before ladder entry)
    ladder_start = time.time()

    def _elapsed() -> float:
        """Total source elapsed time: before ladder + within ladder."""
        return elapsed_time + (time.time() - ladder_start)

    time_budget_hit = False
    best_result = None
    rendered_bytes: Optional[bytes] = None
    rendered_used = False

    # Step 1: Unstructured on raw_bytes
    if _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 1: Unstructured on raw bytes")
        try:
            elements = parse_html(raw_bytes, config)
            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

            if viable:
                logger.info("Rescue ladder: Step 1 succeeded (unstructured)")
                return RescueResult(
                    step_succeeded=1,
                    parser_used='unstructured',
                    elements=elements,
                    viable=True,
                    rendered_used=False,
                    time_budget_hit=False
                )
            else:
                # Store as best attempt so far
                best_result = RescueResult(
                    step_succeeded=1,
                    parser_used='unstructured',
                    elements=elements,
                    viable=False,
                    rendered_used=False,
                    time_budget_hit=False
                )
                logger.debug("Step 1: Not viable (text_len=%d)", len(text_norm))

        except Exception as e:
            logger.debug("Step 1 failed: %s", e)
    else:
        time_budget_hit = True
        logger.warning("Time budget exhausted before step 1")

    # Step 2: trafilatura on raw_bytes
    if not time_budget_hit and _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 2: trafilatura on raw bytes")
        try:
            elements = parse_html_trafilatura(raw_bytes, config)
            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

            if viable:
                logger.info("Rescue ladder: Step 2 succeeded (trafilatura)")
                return RescueResult(
                    step_succeeded=2,
                    parser_used='trafilatura',
                    elements=elements,
                    viable=True,
                    rendered_used=False,
                    time_budget_hit=False
                )
            else:
                # Update best result if this is better
                if not best_result or len(elements) > len(best_result.elements):
                    best_result = RescueResult(
                        step_succeeded=2,
                        parser_used='trafilatura',
                        elements=elements,
                        viable=False,
                        rendered_used=False,
                        time_budget_hit=False
                    )
                logger.debug("Step 2: Not viable (text_len=%d)", len(text_norm))

        except Exception as e:
            logger.debug("Step 2 failed: %s", e)
    else:
        time_budget_hit = True

    # Step 3 trigger: SPA detection
    best_text_length = len(_extract_text_norm(best_result.elements)) if best_result else 0
    spa_detected = detect_spa(raw_bytes, best_text_length, config)

    if spa_detected and playwright_available and not time_budget_hit:
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("Step 3 trigger: SPA detected, attempting rendered fetch")
            try:
                fetch_result = rendered_fetch(url, config)
                rendered_bytes = fetch_result.content_bytes
                rendered_used = True

                # Cache rendered result
                cache_rendered_result(ckb_id, source_id, rendered_bytes, base_dir=config.ckb_base_dir)
                logger.debug("Rendered fetch succeeded, %d bytes", len(rendered_bytes))

            except (RenderTimeoutError, RenderCrashError, RenderError) as e:
                logger.warning("Rendered fetch failed: %s", e)
                rendered_bytes = None
        else:
            time_budget_hit = True

    # Step 4: Unstructured on rendered_bytes (if obtained)
    if rendered_bytes and not time_budget_hit:
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("Step 4: Unstructured on rendered bytes")
            try:
                elements = parse_html(rendered_bytes, config)
                text_norm = _extract_text_norm(elements)
                viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

                if viable:
                    logger.info("Rescue ladder: Step 4 succeeded (unstructured_rendered)")
                    return RescueResult(
                        step_succeeded=4,
                        parser_used='unstructured_rendered',
                        elements=elements,
                        viable=True,
                        rendered_used=True,
                        time_budget_hit=False
                    )
                else:
                    # Update best result
                    if not best_result or len(elements) > len(best_result.elements):
                        best_result = RescueResult(
                            step_succeeded=4,
                            parser_used='unstructured_rendered',
                            elements=elements,
                            viable=False,
                            rendered_used=True,
                            time_budget_hit=False
                        )
                    logger.debug("Step 4: Not viable (text_len=%d)", len(text_norm))

            except Exception as e:
                logger.debug("Step 4 failed: %s", e)
        else:
            time_budget_hit = True

    # Step 5: trafilatura on rendered_bytes (if obtained)
    if rendered_bytes and not time_budget_hit:
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("Step 5: trafilatura on rendered bytes")
            try:
                elements = parse_html_trafilatura(rendered_bytes, config)
                text_norm = _extract_text_norm(elements)
                viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)

                if viable:
                    logger.info("Rescue ladder: Step 5 succeeded (trafilatura_rendered)")
                    return RescueResult(
                        step_succeeded=5,
                        parser_used='trafilatura_rendered',
                        elements=elements,
                        viable=True,
                        rendered_used=True,
                        time_budget_hit=False
                    )
                else:
                    # Update best result
                    if not best_result or len(elements) > len(best_result.elements):
                        best_result = RescueResult(
                            step_succeeded=5,
                            parser_used='trafilatura_rendered',
                            elements=elements,
                            viable=False,
                            rendered_used=True,
                            time_budget_hit=False
                        )
                    logger.debug("Step 5: Not viable (text_len=%d)", len(text_norm))

            except Exception as e:
                logger.debug("Step 5 failed: %s", e)
        else:
            time_budget_hit = True

    # All steps exhausted
    if best_result:
        # Return best non-viable result with time_budget_hit flag
        best_result.time_budget_hit = time_budget_hit
        logger.warning(
            "Rescue ladder: All steps failed viability, returning best attempt (step %d, %s)",
            best_result.step_succeeded,
            best_result.parser_used
        )
        return best_result
    else:
        # No parsable output at all
        logger.error("Rescue ladder: All steps failed completely")
        return RescueResult(
            step_succeeded=0,
            parser_used='none',
            elements=[],
            viable=False,
            rendered_used=rendered_used,
            time_budget_hit=time_budget_hit
        )


def _check_time_budget(elapsed_time: float, budget_s: float) -> bool:
    """Check if time budget allows another operation.

    Args:
        elapsed_time: Time already spent (seconds)
        budget_s: Total budget (seconds)

    Returns:
        True if budget allows, False if nearly exhausted
    """
    # Leave 5% margin for final operations
    return elapsed_time < (budget_s * 0.95)


def _extract_text_norm(elements: List[DocumentElement]) -> str:
    """Extract concatenated normalized text from elements.

    Args:
        elements: List of DocumentElement objects

    Returns:
        Concatenated text string
    """
    return '\n'.join(elem.text for elem in elements if elem.text)


def _check_viability(
    text_norm: str,
    min_chars: int,
    alpha_min: float,
    boiler_dom: float = 0.60,
) -> bool:
    """Viability check for rescue ladder.

    Three conditions (matches quality.py._check_viability):
    1. Minimum character count
    2. Minimum alphabetic character ratio
    3. Boilerplate dominance (short non-empty line ratio)
    """
    # Check minimum length
    if len(text_norm) < min_chars:
        return False

    # Check alphabetic ratio
    alpha_chars = sum(1 for c in text_norm if c.isalpha())
    alpha_ratio = alpha_chars / len(text_norm) if len(text_norm) > 0 else 0.0
    if alpha_ratio < alpha_min:
        return False

    # Boilerplate dominance — denominator is non-empty lines only
    non_empty_lines = [line for line in text_norm.split('\n') if line.strip()]
    if non_empty_lines:
        short_lines = [line for line in non_empty_lines if len(line) < 50]
        if len(short_lines) / len(non_empty_lines) > boiler_dom:
            return False

    return True
