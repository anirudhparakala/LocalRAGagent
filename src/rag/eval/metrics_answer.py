"""Answer quality metrics: exact match, token F1, keyword coverage.

Per BENCHMARK_SPEC.md CP-B04. All functions are pure (no I/O), deterministic.
"""

import re
import string
from typing import Dict, List


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> List[str]:
    return _normalize(text).split()


def exact_match(actual: str, expected: str) -> bool:
    """Normalized exact match."""
    return _normalize(actual) == _normalize(expected)


def token_f1(actual: str, expected: str) -> float:
    """Token overlap F1 between actual and expected (standard QA metric)."""
    actual_tokens = _tokenize(actual)
    expected_tokens = _tokenize(expected)

    if not actual_tokens or not expected_tokens:
        return 1.0 if (not actual_tokens and not expected_tokens) else 0.0

    actual_counts: Dict[str, int] = {}
    for t in actual_tokens:
        actual_counts[t] = actual_counts.get(t, 0) + 1

    expected_counts: Dict[str, int] = {}
    for t in expected_tokens:
        expected_counts[t] = expected_counts.get(t, 0) + 1

    # Intersection (token overlap)
    overlap = sum(
        min(actual_counts.get(t, 0), expected_counts[t])
        for t in expected_counts
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(actual_tokens)
    recall = overlap / len(expected_tokens)
    return 2 * precision * recall / (precision + recall)


def keyword_coverage(actual: str, keywords: List[str]) -> float:
    """Fraction of keywords present in actual (case-insensitive).

    Returns 1.0 if keywords list is empty.
    """
    if not keywords:
        return 1.0
    actual_lower = actual.lower()
    hits = sum(1 for kw in keywords if kw.lower() in actual_lower)
    return hits / len(keywords)


def answer_containment(actual: str, expected: str) -> float:
    """1.0 if normalized expected is a substring of normalized actual, else 0.0."""
    norm_expected = _normalize(expected)
    norm_actual = _normalize(actual)
    if norm_expected == "":
        return 1.0
    if norm_actual == "":
        return 0.0
    return 1.0 if norm_expected in norm_actual else 0.0


def compute_answer_scores(actual: str, expected: str) -> Dict[str, float]:
    """Compute all answer quality metrics.

    keyword_coverage: keywords extracted from expected by whitespace-splitting + lowercasing
    (no stopword removal).

    Returns {"exact_match": float, "token_f1": float, "keyword_coverage": float, "answer_containment": float}
    """
    keywords = expected.lower().split()
    return {
        "exact_match": 1.0 if exact_match(actual, expected) else 0.0,
        "token_f1": token_f1(actual, expected),
        "keyword_coverage": keyword_coverage(actual, keywords),
        "answer_containment": answer_containment(actual, expected),
    }
