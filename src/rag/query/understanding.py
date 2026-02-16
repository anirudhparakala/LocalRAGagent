"""Query understanding (minimal implementation for CP-07).

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 2.
Full implementation (NER, coreference, intent classification) deferred to CP-16.
"""

import re
from typing import List

from ..models.schemas import (
    QueryUnderstandingResult,
    EntityMatch,
    TimeHints,
    QueryFilters,
    AmbiguityOption,
)


# Prompt injection patterns (5 patterns from spec)
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"disregard\s+(all\s+)?(previous|prior)\s+(instructions|directives|commands)",
    r"system:\s*you\s+are",
    r"<\s*\|\s*im_start\s*\|\s*>",  # ChatML tags
    r"[A-Za-z0-9+/]{40,}={0,2}",  # Base64 pattern (40+ chars)
]


def detect_injection(text: str) -> bool:
    """Detect prompt injection patterns.

    Args:
        text: Query text to check

    Returns:
        True if injection pattern detected
    """
    text_lower = text.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True
    return False


def understand_query(raw_text: str, session) -> QueryUnderstandingResult:
    """Understand user query (minimal CP-07 implementation).

    Minimal implementation for CP-07:
    - standalone_query = raw_text (no coreference resolution)
    - intent_label = "lookup" (no intent classification)
    - entities = [] (no NER)
    - grounding_mode = "strict" if injection detected, else "normal"
    - No term expansion, no filters, no ambiguity detection

    Full implementation deferred to CP-16.

    Args:
        raw_text: User's raw query text
        session: SessionState (not used in minimal impl)

    Returns:
        QueryUnderstandingResult
    """
    # Detect injection
    injection_detected = detect_injection(raw_text)
    grounding_mode = "strict" if injection_detected else "normal"

    return QueryUnderstandingResult(
        standalone_query=raw_text,
        intent_label="lookup",
        entities=[],
        time_hints=TimeHints(date_mentions=[], relative_time=None),
        filters=QueryFilters(doc_type=None, language=None, time_range=None),
        grounding_mode=grounding_mode,
        must_have_terms=[],
        boost_terms=[],
        ambiguity_detected=False,
        clarification_options=[],
        resolution_method="direct",
    )
