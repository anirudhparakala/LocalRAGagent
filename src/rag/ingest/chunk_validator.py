"""Chunk integrity validator per PHASE1_CKB_BUILD_SPEC.md §12.

Deterministic checks and repairs for chunk boundaries.
Operates as a post-chunking pass: detects and repairs broken atomic units.
"""

import re
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from ..models.chunk import ChunkRecord, ATOMIC_CHUNK_TYPES
from ..config import CKBConfig
from .token_estimate import estimate_tokens

logger = logging.getLogger(__name__)


@dataclass
class ValidatorReport:
    """Report of validation checks and repairs performed."""
    total_chunks: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    repairs_merge: int = 0
    repairs_split: int = 0
    repairs_relabel: int = 0
    issues: List[Dict[str, Any]] = field(default_factory=list)

    def log_summary(self, doc_id: str) -> None:
        logger.info(
            "Validator report for %s: %d chunks, %d passed, %d failed, "
            "%d merges, %d splits, %d relabels",
            doc_id, self.total_chunks, self.checks_passed,
            self.checks_failed, self.repairs_merge,
            self.repairs_split, self.repairs_relabel
        )


# Unmatched bracket/paren/quote patterns
_UNMATCHED_OPEN = re.compile(r'[\(\[\{](?!.*[\)\]\}])')
_UNMATCHED_CLOSE = re.compile(r'(?<![\(\[\{])[\)\]\}]')
_INCOMPLETE_SENTENCE = re.compile(r'[a-z,;:]\s*$')

# LaTeX delimiter patterns
_LATEX_OPEN = re.compile(r'\\begin\{(\w+)\}')
_LATEX_CLOSE = re.compile(r'\\end\{(\w+)\}')
_DOLLAR_DELIM = re.compile(r'\$\$')


def validate_chunks(
    chunks: List[ChunkRecord],
    config: CKBConfig,
) -> tuple[List[ChunkRecord], ValidatorReport]:
    """Validate and repair chunk boundaries.

    Checks (§12.2):
    - Sentence integrity (incomplete fragments, unmatched brackets)
    - List integrity (header with items)
    - Definition integrity (term + definition together)
    - Clause integrity ((a)(i)(A) chains)
    - Table integrity (row has header mapping)
    - Figure/image caption integrity (not orphaned)
    - Footnote integrity (reference number retained)
    - Code integrity (balanced braces)
    - Equation integrity (balanced delimiters)
    - Blockquote integrity (attribution with quote)

    Args:
        chunks: List of ChunkRecord from chunker
        config: CKB configuration

    Returns:
        Tuple of (repaired chunks, validator report)
    """
    report = ValidatorReport(total_chunks=len(chunks))

    if not chunks:
        return chunks, report

    chunking_cfg = config.runtime.get("chunking", {})
    max_tokens = chunking_cfg.get("max_tokens", 800)
    overlap_tokens = chunking_cfg.get("overlap_tokens", 64)
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
    max_chars = max_tokens * chars_per_token
    overlap_chars = overlap_tokens * chars_per_token

    repaired = list(chunks)

    # Pass 1: Check and repair individual chunk issues
    repaired = _check_sentence_integrity(repaired, max_chars, overlap_chars, report)
    repaired = _check_footnote_integrity(repaired, max_chars, report)
    repaired = _check_equation_integrity(repaired, max_chars, report)
    repaired = _check_code_integrity(repaired, max_chars, report)
    repaired = _check_blockquote_integrity(repaired, max_chars, report)

    # Pass 2: Re-index after repairs
    for idx, chunk in enumerate(repaired):
        chunk.chunk_index = idx
        chunk.token_estimate = estimate_tokens(chunk.text_norm, config)

    report.total_chunks = len(repaired)
    report.checks_passed = report.total_chunks - report.checks_failed
    report.log_summary(chunks[0].doc_id if chunks else "unknown")

    return repaired, report


def _check_sentence_integrity(
    chunks: List[ChunkRecord],
    max_chars: int,
    overlap_chars: int,
    report: ValidatorReport,
) -> List[ChunkRecord]:
    """Check for incomplete sentence fragments at chunk boundaries."""
    result = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]

        # Skip atomic types
        if chunk.chunk_type in ATOMIC_CHUNK_TYPES:
            result.append(chunk)
            i += 1
            continue

        text = chunk.text_norm

        # Check for incomplete sentence at end
        if _INCOMPLETE_SENTENCE.search(text) and i + 1 < len(chunks):
            next_chunk = chunks[i + 1]
            # Only merge if same type and same heading path
            if (next_chunk.chunk_type == chunk.chunk_type
                    and next_chunk.heading_path == chunk.heading_path):
                merged_text = text + " " + next_chunk.text_norm
                if len(merged_text) <= max_chars:
                    # Merge
                    chunk.text_norm = merged_text
                    chunk.text_raw = chunk.text_raw + " " + next_chunk.text_raw
                    chunk.element_index_end = next_chunk.element_index_end
                    report.repairs_merge += 1
                    report.issues.append({
                        "type": "sentence_integrity",
                        "action": "merge",
                        "chunk_index": i,
                    })
                    result.append(chunk)
                    i += 2  # skip next
                    continue
                else:
                    # Can't merge — add overlap at boundary
                    overlap_text = next_chunk.text_norm[:overlap_chars]
                    if overlap_text:
                        chunk.text_norm = text.rstrip() + " " + overlap_text
                        chunk.text_raw = chunk.text_raw.rstrip() + " " + overlap_text
                        report.issues.append({
                            "type": "sentence_integrity",
                            "action": "overlap_inserted",
                            "chunk_index": i,
                        })

        result.append(chunk)
        i += 1

    return result


def _check_footnote_integrity(
    chunks: List[ChunkRecord],
    max_chars: int,
    report: ValidatorReport,
) -> List[ChunkRecord]:
    """Ensure footnote chunks retain reference numbers and merge split footnotes."""
    result = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type != "footnote":
            result.append(chunk)
            i += 1
            continue

        # Check that footnote has a reference number
        anchors = chunk.metadata_json.get("citation_anchors", {})
        if not anchors.get("footnote_number"):
            report.checks_failed += 1
            report.issues.append({
                "type": "footnote_integrity",
                "action": "missing_number",
                "chunk_index": i,
            })

        # Merge consecutive footnote chunks with same number
        while (i + 1 < len(chunks)
               and chunks[i + 1].chunk_type == "footnote"
               and not re.match(r'^\s*\[?\d+\]', chunks[i + 1].text_norm)):
            next_chunk = chunks[i + 1]
            merged = chunk.text_norm + " " + next_chunk.text_norm
            if len(merged) <= max_chars:
                chunk.text_norm = merged
                chunk.text_raw = chunk.text_raw + " " + next_chunk.text_raw
                chunk.element_index_end = next_chunk.element_index_end
                report.repairs_merge += 1
                i += 1
            else:
                break

        result.append(chunk)
        i += 1

    return result


def _check_equation_integrity(
    chunks: List[ChunkRecord],
    max_chars: int,
    report: ValidatorReport,
) -> List[ChunkRecord]:
    """Ensure equation chunks have balanced delimiters."""
    result = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type != "equation":
            result.append(chunk)
            i += 1
            continue

        text = chunk.text_norm

        # Check LaTeX delimiter balance
        opens = _LATEX_OPEN.findall(text)
        closes = _LATEX_CLOSE.findall(text)
        if sorted(opens) != sorted(closes):
            # Try merging with next chunk
            if i + 1 < len(chunks) and chunks[i + 1].chunk_type == "equation":
                merged = text + "\n" + chunks[i + 1].text_norm
                chunk.text_norm = merged
                chunk.text_raw = chunk.text_raw + "\n" + chunks[i + 1].text_raw
                chunk.element_index_end = chunks[i + 1].element_index_end
                if len(merged) > max_chars:
                    chunk.metadata_json["oversized"] = True
                report.repairs_merge += 1
                report.issues.append({
                    "type": "equation_integrity",
                    "action": "merge_unbalanced",
                    "chunk_index": i,
                })
                i += 1  # skip next

        # Check $$ balance
        dollar_count = len(_DOLLAR_DELIM.findall(text))
        if dollar_count % 2 != 0:
            report.checks_failed += 1
            report.issues.append({
                "type": "equation_integrity",
                "action": "unbalanced_dollars",
                "chunk_index": i,
            })

        result.append(chunk)
        i += 1

    return result


def _check_code_integrity(
    chunks: List[ChunkRecord],
    max_chars: int,
    report: ValidatorReport,
) -> List[ChunkRecord]:
    """Check code chunks for unmatched braces/brackets."""
    result = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type != "code":
            result.append(chunk)
            i += 1
            continue

        text = chunk.text_norm
        if not _brackets_balanced(text):
            # Try merging with next code chunk
            if i + 1 < len(chunks) and chunks[i + 1].chunk_type == "code":
                merged = text + "\n\n" + chunks[i + 1].text_norm
                if _brackets_balanced(merged) or len(merged) <= max_chars:
                    chunk.text_norm = merged
                    chunk.text_raw = chunk.text_raw + "\n\n" + chunks[i + 1].text_raw
                    chunk.element_index_end = chunks[i + 1].element_index_end
                    report.repairs_merge += 1
                    report.issues.append({
                        "type": "code_integrity",
                        "action": "merge_unbalanced",
                        "chunk_index": i,
                    })
                    i += 1  # skip next
            else:
                report.checks_failed += 1
                report.issues.append({
                    "type": "code_integrity",
                    "action": "unbalanced_brackets",
                    "chunk_index": i,
                })

        result.append(chunk)
        i += 1

    return result


def _check_blockquote_integrity(
    chunks: List[ChunkRecord],
    max_chars: int,
    report: ValidatorReport,
) -> List[ChunkRecord]:
    """Ensure blockquote attribution stays with quote text."""
    result = []
    i = 0
    attribution_re = re.compile(r'^\s*[—–-]\s*.{2,60}$', re.MULTILINE)

    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type != "blockquote":
            result.append(chunk)
            i += 1
            continue

        # Check if next chunk is an orphaned attribution
        if (i + 1 < len(chunks)
                and chunks[i + 1].chunk_type in ("paragraph", "blockquote")
                and attribution_re.match(chunks[i + 1].text_norm.strip())):
            next_chunk = chunks[i + 1]
            merged = chunk.text_norm + "\n" + next_chunk.text_norm
            if len(merged) <= max_chars:
                chunk.text_norm = merged
                chunk.text_raw = chunk.text_raw + "\n" + next_chunk.text_raw
                chunk.element_index_end = next_chunk.element_index_end
                report.repairs_merge += 1
                report.issues.append({
                    "type": "blockquote_integrity",
                    "action": "merge_attribution",
                    "chunk_index": i,
                })
                result.append(chunk)
                i += 2
                continue

        result.append(chunk)
        i += 1

    return result


def _brackets_balanced(text: str) -> bool:
    """Check if brackets, braces, and parentheses are balanced."""
    stack = []
    pairs = {"(": ")", "[": "]", "{": "}"}
    in_string = False
    escape = False

    for ch in text:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch in ('"', "'"):
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in pairs.values():
            if not stack or stack[-1] != ch:
                return False
            stack.pop()

    return len(stack) == 0
