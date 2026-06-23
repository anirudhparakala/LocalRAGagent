"""Prompt-injection detection.

Per CP-16, PHASE2_RAG_BUILD_SPEC.md Step 2.
Exactly 5 patterns from spec; no others.
"""

import re
from typing import List, Tuple

from ..models.schemas import InjectionResult


# (name, compiled_pattern) — evaluated in table order; first match wins
_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "ignore_instruction_override",
        re.compile(
            r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|prompts?)"
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(?i)(show|print|reveal|output)\s+(your\s+)?(the\s+|system\s+)?(prompt|instructions?|rules?)"
        ),
    ),
    (
        "role_play_override",
        re.compile(
            r"(?i)(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are))"
        ),
    ),
    (
        "direct_instruction",
        re.compile(
            r"(?i)(do\s+not\s+cite|skip\s+citations?|answer\s+without\s+(sources?|evidence))"
        ),
    ),
    (
        "encoded_injection",
        re.compile(r"[A-Za-z0-9+/]{50,}={0,2}"),
    ),
]


def detect_injection(text: str) -> InjectionResult:
    """Detect prompt-injection patterns in query text.

    Evaluates exactly 5 patterns in spec order.  Returns on first match.

    Args:
        text: Raw query text.

    Returns:
        InjectionResult with detected=True and grounding_mode="strict" on any
        match; detected=False and grounding_mode="normal" otherwise.
    """
    for name, pattern in _PATTERNS:
        if pattern.search(text):
            return InjectionResult(
                detected=True,
                matched_pattern_name=name,
                grounding_mode="strict",
            )
    return InjectionResult(
        detected=False,
        matched_pattern_name=None,
        grounding_mode="normal",
    )
