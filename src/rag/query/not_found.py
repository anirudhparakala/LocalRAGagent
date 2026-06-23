"""Multi-signal not-found gate.

Per CP-15 + spec_patch_not_found_gate CP-GATE-3.
"""

import re
import sqlite3
from typing import Dict, List, Optional, Union

from ..models.schemas import NotFoundDecision, QueryUnderstandingResult, RerankedEvidenceList

_STOPWORDS = {
    "the","a","an","is","are","was","were","be","been","being","have","has","had",
    "do","does","did","will","would","could","should","may","might","shall","can",
    "to","of","in","for","on","with","at","by","from","up","about","into","through",
    "this","that","these","those","it","its","what","which","who","whom","how","when",
    "where","why","and","or","but","not","no","nor","so","yet","both","either",
    "than","then","just","also","as","if","any","each","all","some","such","more",
}


def _extract_bm25_terms(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9][a-z0-9\-\(\)\.]*", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]


def prefetch_chunk_texts(
    conns: Dict[str, sqlite3.Connection], chunk_ids: List[str]
) -> Dict[str, str]:
    """Fetch text_norm for the given chunk_ids across multiple CKB databases.

    Returns {chunk_id: text_norm} for rows found; missing IDs are omitted.
    """
    if not chunk_ids or not conns:
        return {}
    result: Dict[str, str] = {}
    placeholders = ",".join("?" * len(chunk_ids))
    for conn in conns.values():
        cursor = conn.execute(
            f"SELECT chunk_id, text_norm FROM chunk WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        )
        for row in cursor.fetchall():
            if row[1] is not None and row[0] not in result:
                result[row[0]] = row[1]
    return result


def evaluate_not_found(
    evidence: RerankedEvidenceList,
    qur: QueryUnderstandingResult,
    config: dict,
    chunk_texts: Optional[Dict[str, str]] = None,
    candidate_count: int = 0,
) -> NotFoundDecision:
    """Evaluate multi-signal AND gate to determine if answer is not found."""
    chunks = evidence.evidence

    if not chunks:
        return NotFoundDecision(
            is_not_found=True,
            fired_signals=["empty_evidence"],
            signal_values={},
            partial_answer_possible=False,
        )

    signal_defs = config["not_found_policy"]["signal_definitions"]
    n = len(chunks)

    fired_signals: List[str] = []
    signal_values: Dict[str, float] = {}
    applicable_count = 0

    # --- Signal 1: thin_retrieval ---
    threshold_thin = signal_defs["thin_retrieval"]["threshold"]
    applicable_count += 1
    signal_values["thin_retrieval"] = float(candidate_count)
    if candidate_count < threshold_thin:
        fired_signals.append("thin_retrieval")

    # --- Signal 2: low_lexical_coverage ---
    threshold_lex = signal_defs["low_lexical_coverage"]["threshold"]
    bm25_terms = _extract_bm25_terms(qur.standalone_query)
    applicable_count += 1
    if not bm25_terms:
        value_lex = 1.0
    else:
        resolved = chunk_texts or {}
        all_text = " ".join(resolved.values()).lower()
        matched = sum(1 for t in bm25_terms if t in all_text)
        value_lex = matched / len(bm25_terms)
    signal_values["low_lexical_coverage"] = value_lex
    if value_lex < threshold_lex:
        fired_signals.append("low_lexical_coverage")

    # --- Signal 3: weak_bm25_anchoring ---
    threshold_3 = signal_defs["weak_bm25_anchoring"]["threshold"]
    bm25_sourced = sum(1 for c in chunks if "bm25" in c.source_retrievers)
    value_3 = bm25_sourced / n
    signal_values["weak_bm25_anchoring"] = value_3
    applicable_count += 1
    if value_3 < threshold_3:
        fired_signals.append("weak_bm25_anchoring")

    # --- Signal 4: flat_rerank_confidence ---
    threshold_4 = signal_defs["flat_rerank_confidence"]["threshold"]
    logit_floor = signal_defs["flat_rerank_confidence"].get("logit_floor", -1.0)
    applicable_count += 1
    score_rank1 = chunks[0].rerank_score
    score_rank_k = chunks[-1].rerank_score
    if score_rank1 < logit_floor:
        value_4 = 0.0
        fired_signals.append("flat_rerank_confidence")
    elif abs(score_rank1) < 1e-9:
        value_4 = 0.0
        fired_signals.append("flat_rerank_confidence")
    else:
        value_4 = (score_rank1 - score_rank_k) / abs(score_rank1)
        if value_4 < threshold_4:
            fired_signals.append("flat_rerank_confidence")
    signal_values["flat_rerank_confidence"] = value_4

    if applicable_count == 0:
        return NotFoundDecision(
            is_not_found=False,
            fired_signals=[],
            signal_values={},
            partial_answer_possible=False,
        )

    fired_count = len(fired_signals)
    is_not_found = fired_count == applicable_count
    partial_answer_possible = 0 < fired_count < applicable_count

    return NotFoundDecision(
        is_not_found=is_not_found,
        fired_signals=fired_signals,
        signal_values=signal_values,
        partial_answer_possible=partial_answer_possible,
    )
