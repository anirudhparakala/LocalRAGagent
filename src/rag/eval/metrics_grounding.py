"""Grounding integrity metrics: citation validity, false-refusal, citation density.

Per BENCHMARK_SPEC.md CP-B04.
"""

from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    from .models import BenchmarkItem, BenchmarkResult


def citation_validity_rate(result: "BenchmarkResult") -> float:
    """Fraction of cited chunks that are in context (citation_index).

    cited_chunk_ids == context_chunk_ids (both from citation_index), so this
    is always 1.0 for successful pipeline runs. Included for forward-compatibility.
    Returns 1.0 if cited_chunk_ids is empty (vacuously valid).
    """
    cited = result.cited_chunk_ids or []
    context = result.context_chunk_ids or []
    if not cited:
        return 1.0
    cited_set = set(cited)
    context_set = set(context)
    return len(cited_set & context_set) / len(cited_set)


def cited_in_retrieved_rate(result: "BenchmarkResult") -> float:
    """Fraction of cited chunks that appear in the broader retrieved set.

    "Did the model cite from the broader retrieved set at all?"
    Returns 1.0 if cited_chunk_ids is empty (vacuously valid).
    """
    cited = result.cited_chunk_ids or []
    retrieved = result.retrieved_chunk_ids or []
    if not cited:
        return 1.0
    cited_set = set(cited)
    retrieved_set = set(retrieved)
    return len(cited_set & retrieved_set) / len(cited_set)


def false_refusal(result: "BenchmarkResult", item: "BenchmarkItem") -> bool:
    """True if item.answerable=True AND verification_status="not_found"."""
    return item.answerable and result.verification_status == "not_found"


def citation_count_per_100w(result: "BenchmarkResult") -> float:
    """Citations per 100 words of answer text.

    Stored as grounding_scores["citation_count_per_100w"]. Distinct from
    BenchmarkResult.verifier_citation_density (fraction of sentences with >= 1 citation).
    """
    cited = result.cited_chunk_ids or []
    answer = result.actual_answer or ""
    word_count = len(answer.split()) if answer.strip() else 1
    return len(cited) / max(1, word_count / 100)


def compute_grounding_scores(
    result: "BenchmarkResult",
    item: "BenchmarkItem",
) -> Dict[str, float]:
    """Compute all grounding metrics. Returns Dict[str, float] in [0.0, 1.0].

    false_refusal is bool internally but converted to float (1.0 = refused).
    """
    return {
        "citation_validity": citation_validity_rate(result),
        "cited_in_retrieved": cited_in_retrieved_rate(result),
        "false_refusal": 1.0 if false_refusal(result, item) else 0.0,
        "citation_count_per_100w": citation_count_per_100w(result),
    }
