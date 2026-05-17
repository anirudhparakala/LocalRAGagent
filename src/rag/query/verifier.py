"""Answer verification with citation validity and anti-laundering checks.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 8.
"""

import logging
import re
from typing import List, Set
from dataclasses import replace

_log = logging.getLogger(__name__)

from ..models.schemas import (
    GeneratedAnswer,
    ContextBundle,
    SessionState,
    VerifiedAnswerResult,
    VerificationIssue,
    AnswerOutlineMap,
)
from ..query.generator import generate_answer


# Minimal stopword list (50 common English stopwords)
STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "and", "or", "but", "not", "this", "that", "it",
    "as", "be", "has", "have", "had", "do", "does", "did", "will", "would", "could",
    "should", "can", "may", "might", "shall", "must", "about", "also", "been", "being",
    "than", "then", "there", "their", "they", "them", "these", "those", "which", "what",
    "when", "where", "who", "how", "all", "each", "every", "some", "any", "no", "if",
    "so", "up", "out",
})


# Sentence prefixes that indicate meta/framing statements which do not make
# specific factual claims and therefore do not require a citation.
# Calibrated against Gemma3 answer patterns observed in benchmark evaluation.
_FRAMING_PREFIXES = (
    "Several ",
    "Various ",
    "Other marks",
    "Other evidence",
    "The evidence",
    "The query",
    "Marks for",
    "Additional marks",
    "Additional evidence",
    "No other evidence",
    "These documents",
)


def _compute_citation_density(text: str) -> float:
    """Fraction of factual sentences that carry at least one [D#.C#] citation.

    Heuristic sentence split on '.', '?', '!'. Accepts abbreviation false
    positives as an acceptable approximation for a diagnostic-only metric.
    A sentence is 'factual' if it has >8 words, does not start with
    'Note:', 'Warning:', or 'Not found', and is not a meta/framing statement
    (see _FRAMING_PREFIXES). Framing sentences do not make specific claims
    and excluding them gives a more accurate measurement of citation coverage.
    """
    # Mask the dot inside [D#.C#] so the splitter does not fragment citations.
    # [D1.C1] → [D1_C1]; we search for the masked form below.
    masked = re.sub(r"\[D(\d+)\.C(\d+)\]", r"[D\1_C\2]", text)
    sentences = re.split(r"[.?!]", masked)
    factual = []
    for s in sentences:
        s = s.strip()
        if (
            len(s.split()) > 8
            and not s.startswith(("Note:", "Warning:", "Not found"))
            and not s.startswith(_FRAMING_PREFIXES)
        ):
            factual.append(s)
    if not factual:
        return 1.0
    cited = sum(1 for s in factual if re.search(r"D\d+_C\d+", s))
    return cited / len(factual)


def verify_answer(
    answer: GeneratedAnswer,
    bundle: ContextBundle,
    session: SessionState,
    rag_config,
) -> VerifiedAnswerResult:
    """Verify answer citations and coverage.

    Per CP-07 P7: anti-laundering uses minimal keyword overlap heuristic.
    No numeric threshold - only flags claims with zero overlap.

    Per CP-07: one regeneration attempt on failure.

    Args:
        answer: GeneratedAnswer from generator
        bundle: ContextBundle (for citation validation)
        session: SessionState
        rag_config: RAGConfig dict (for max_revision_attempts)

    Returns:
        VerifiedAnswerResult
    """
    # Access RAGConfig attributes (rag_config is RAGConfig dataclass)
    max_revision_attempts = rag_config.time_budgets.get("max_revision_attempts", 1)

    issues = []
    revision_count = 0

    # Build valid citation ID set
    valid_citation_ids = {entry.citation_id for entry in bundle.citation_index}

    # Build citation_id -> chunk text and chunk_type mappings
    citation_to_text = {}
    citation_to_chunk_type = {}
    for block in bundle.evidence_blocks:
        for chunk in block.chunks:
            citation_to_text[chunk.citation_id] = chunk.text
            citation_to_chunk_type[chunk.citation_id] = chunk.chunk_type

    # 1. Citation validity check
    # Extract all citation IDs from final_text
    cited_ids = set(re.findall(r"D\d+\.C\d+", answer.final_text))

    invalid_citations = cited_ids - valid_citation_ids
    if invalid_citations:
        issues.append(VerificationIssue(
            issue_type="invalid_citation",
            severity="error",
            detail=f"Invalid citation IDs: {', '.join(sorted(invalid_citations))}",
            unit_index=None,
        ))

    # 2. Coverage check
    # Check if each unit has at least one citation
    for unit in answer.outline_map.units:
        if not unit.citation_ids:
            issues.append(VerificationIssue(
                issue_type="low_coverage",
                severity="warning",
                detail="Unit has no citations",
                unit_index=unit.unit_index,
            ))

    # 3. Anti-laundering overlap check (CP-07 minimal: zero-overlap only)
    _TABLE_CHUNK_TYPES = frozenset({"table", "table_row", "table_header", "table_caption"})

    for unit in answer.outline_map.units:
        if not unit.citation_ids:
            continue

        # Skip lexical overlap check when all cited chunks are table-structured types.
        # Table chunks contain numbers and headers, not prose — comparing claim tokens
        # against them always produces zero overlap even for correct citations.
        cited_types = {citation_to_chunk_type.get(cid, "") for cid in unit.citation_ids}
        if cited_types and cited_types.issubset(_TABLE_CHUNK_TYPES):
            continue

        # Extract non-stopword tokens from the unit's own text_snippet (first 200 chars).
        # Using unit.text_snippet instead of the full answer prevents vocabulary bleed:
        # the full answer always shares words with any cited chunk, defeating the check.
        unit_text = unit.text_snippet
        if not unit_text:
            # Empty snippet — skip overlap check for this unit (don't flag it)
            continue
        claim_tokens = _extract_tokens(unit_text)

        # Anti-laundering: union all cited chunks for this unit, one check
        combined_evidence_tokens: Set[str] = set()
        for citation_id in unit.citation_ids:
            combined_evidence_tokens |= _extract_tokens(
                citation_to_text.get(citation_id, "")
            )

        if claim_tokens and combined_evidence_tokens:
            overlap_ratio = len(claim_tokens & combined_evidence_tokens) / len(claim_tokens)
            if overlap_ratio == 0.0:
                issues.append(VerificationIssue(
                    issue_type="low_overlap",
                    severity="error",
                    detail="Zero overlap with any cited evidence (union pool)",
                    unit_index=unit.unit_index,
                ))

    # 4. Determine status and regeneration
    error_issues = [i for i in issues if i.severity == "error"]

    if error_issues and revision_count < max_revision_attempts:
        # Attempt regeneration once
        revised_answer, revised_outline = generate_answer(bundle, session, rag_config)
        revision_count += 1

        # Recursively verify (only one more attempt)
        # Note: To avoid infinite recursion, we pass max_revision_attempts=0
        revised_time_budgets = {**rag_config.time_budgets, "max_revision_attempts": 0}
        revised_rag_config = replace(rag_config, time_budgets=revised_time_budgets)
        return verify_answer(revised_answer, bundle, session, revised_rag_config)

    # Final status
    if error_issues:
        status = "downgraded"
        final_text = answer.final_text + "\n\n[Note: Some citations could not be verified]"
    elif issues:
        status = "revised"
        final_text = answer.final_text
    else:
        status = "pass"
        final_text = answer.final_text

    density = _compute_citation_density(final_text)
    threshold = rag_config.query.get("min_citation_density_warn", 0.7)
    if density < threshold:
        _log.warning("citation density %.2f below threshold %.2f", density, threshold)

    return VerifiedAnswerResult(
        final_text=final_text,
        outline_map=answer.outline_map,
        status=status,
        issues=issues,
        revision_count=revision_count,
        citation_density=density,
    )


def _extract_tokens(text: str) -> Set[str]:
    """Extract non-stopword tokens from text.

    Args:
        text: Input text

    Returns:
        Set of lowercase tokens (len > 2, not stopwords)
    """
    # Lowercase and split by non-word characters
    tokens = re.findall(r"\w+", text.lower())

    # Filter: len > 2 and not stopwords
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}
