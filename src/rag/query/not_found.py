"""Multi-signal not-found gate.

Per CP-15, PHASE2_RAG_BUILD_SPEC.md Step 5 (between Step 5 and Step 7).
"""

import sqlite3
from typing import Dict, List, Optional

from ..models.schemas import NotFoundDecision, QueryUnderstandingResult, RerankedEvidenceList

# Mapping: short signal name → YAML key in signal_definitions
_SIGNAL_YAML_KEYS = {
    "low_doc_diversity": "low_doc_diversity_in_top_evidence",
    "low_entity_overlap": "low_entity_overlap_query_vs_evidence",
    "weak_bm25_anchoring": "weak_lexical_anchoring_bm25_low_contribution",
    "flat_rerank_confidence": "flat_rerank_confidence_top_not_separable",
}


def prefetch_chunk_texts(conn: sqlite3.Connection, chunk_ids: List[str]) -> Dict[str, str]:
    """Fetch text_norm for the given chunk_ids from SQLite.

    Returns {chunk_id: text_norm} for rows found; missing IDs are omitted.
    """
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" * len(chunk_ids))
    cursor = conn.execute(
        f"SELECT chunk_id, text_norm FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    )
    return {row[0]: row[1] for row in cursor.fetchall() if row[1] is not None}


def evaluate_not_found(
    evidence: RerankedEvidenceList,
    qur: QueryUnderstandingResult,
    config: dict,  # rag_config.early_exits_and_not_found_policy
    chunk_texts: Optional[Dict[str, str]] = None,
) -> NotFoundDecision:
    """Evaluate multi-signal AND gate to determine if answer is not found.

    Args:
        evidence: RerankedEvidenceList from Step 5
        qur: QueryUnderstandingResult from Step 2
        config: early_exits_and_not_found_policy section of rag_config
        chunk_texts: Optional {chunk_id: text_norm} for entity overlap check.
            When None, treated as empty dict — all chunk lookups miss → 0.0
            overlap → signal fires if entities are present (conservative).

    Returns:
        NotFoundDecision
    """
    chunks = evidence.evidence

    # Empty-evidence guard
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

    # --- Signal 1: low_doc_diversity ---
    threshold_1 = signal_defs[_SIGNAL_YAML_KEYS["low_doc_diversity"]]["threshold"]
    distinct_doc_count = len({c.doc_id for c in chunks})
    value_1 = distinct_doc_count / n
    signal_values["low_doc_diversity"] = value_1
    applicable_count += 1
    if value_1 < threshold_1:
        fired_signals.append("low_doc_diversity")

    # --- Signal 2: low_entity_overlap (skip when qur.entities is empty) ---
    if qur.entities:
        threshold_2 = signal_defs[_SIGNAL_YAML_KEYS["low_entity_overlap"]]["threshold"]
        total_query_entities = len(qur.entities)
        entity_texts = {e.entity_text.lower() for e in qur.entities}
        resolved_texts = chunk_texts or {}
        # For each entity, check if its text appears in any chunk's text_norm value
        matched = sum(
            1 for entity_text in entity_texts
            if any(entity_text in text.lower() for text in resolved_texts.values())
        )
        value_2 = matched / total_query_entities if total_query_entities > 0 else 0.0
        signal_values["low_entity_overlap"] = value_2
        applicable_count += 1
        if value_2 < threshold_2:
            fired_signals.append("low_entity_overlap")
    # else: entity overlap skipped — excluded from signal_values and applicable_count

    # --- Signal 3: weak_bm25_anchoring ---
    threshold_3 = signal_defs[_SIGNAL_YAML_KEYS["weak_bm25_anchoring"]]["threshold"]
    bm25_sourced = sum(1 for c in chunks if "bm25" in c.source_retrievers)
    value_3 = bm25_sourced / n
    signal_values["weak_bm25_anchoring"] = value_3
    applicable_count += 1
    if value_3 < threshold_3:
        fired_signals.append("weak_bm25_anchoring")

    # --- Signal 4: flat_rerank_confidence ---
    threshold_4 = signal_defs[_SIGNAL_YAML_KEYS["flat_rerank_confidence"]]["threshold"]
    score_rank1 = chunks[0].rerank_score
    score_rank_k = chunks[-1].rerank_score
    if score_rank1 <= 0.0:
        # Division by zero / negative max: treat as fired, store 0.0
        value_4 = 0.0
        signal_values["flat_rerank_confidence"] = value_4
        applicable_count += 1
        fired_signals.append("flat_rerank_confidence")
    else:
        value_4 = (score_rank1 - score_rank_k) / score_rank1
        signal_values["flat_rerank_confidence"] = value_4
        applicable_count += 1
        if value_4 < threshold_4:
            fired_signals.append("flat_rerank_confidence")

    # Zero-applicable-signals guard (defensive — not reachable in current config)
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
