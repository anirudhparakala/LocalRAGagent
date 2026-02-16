"""Reranking with heuristic fallback (cross-encoder deferred to CP-15).

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 5.
"""

import sqlite3
import time
from typing import List
from collections import defaultdict

from ..models.schemas import (
    RetrievalPlan,
    CandidateSet,
    Candidate,
    RerankedEvidenceList,
    EvidenceChunk,
    RerankTrace,
)
from ..db.ops_chunk import get_chunks_by_ids


def rerank(
    plan: RetrievalPlan,
    candidates: CandidateSet,
    conn: sqlite3.Connection,
) -> RerankedEvidenceList:
    """Rerank candidates using heuristic fallback.

    Per CP-07 P5: heuristic reranker only. Cross-encoder deferred to CP-15.

    Heuristic formula (per spec and CP-07 P5):
    heuristic_score = (
        0.40 * (1.0 / (rrf_rank + 1)) +
        0.20 * quality_score +
        0.15 * (1.0 if bm25_hit else 0.0) +
        0.15 * (1.0 if dense_hit else 0.0) +
        0.10 * proximity_bonus
    )

    Where:
    - rrf_rank: 1-based position in candidates list (already sorted by rrf_score)
    - quality_score: from chunk.metadata.doc_quality_score
    - bm25_hit: "bm25" in candidate.source_retrievers
    - dense_hit: "dense" in candidate.source_retrievers
    - proximity_bonus: 1.0 if chunk's chunk_index is within ±1 of another
      candidate in same doc_id that is ranked in top 10 by rrf_score

    Args:
        plan: RetrievalPlan
        candidates: CandidateSet from retrieval
        conn: SQLite connection

    Returns:
        RerankedEvidenceList
    """
    start_time = time.time()

    if not candidates.candidates:
        return RerankedEvidenceList(
            evidence=[],
            trace=RerankTrace(
                k_rerank_in=0,
                k_evidence_out=0,
                model_used="heuristic_fallback",
                graph_expansion_count=0,
                time_ms=0,
            ),
        )

    # 1. Load chunk metadata via batch lookup
    chunk_ids = [c.chunk_id for c in candidates.candidates]
    chunks = get_chunks_by_ids(conn, chunk_ids)
    chunk_map = {c["chunk_id"]: c for c in chunks}

    # 2. Compute proximity_bonus
    # Get top 10 by rrf_score
    top_10 = candidates.candidates[:10]
    top_10_chunk_ids = {c.chunk_id for c in top_10}

    # Build doc_id -> list of (chunk_index, chunk_id) for top 10
    doc_to_indices = defaultdict(list)
    for candidate in top_10:
        chunk = chunk_map.get(candidate.chunk_id)
        if chunk:
            doc_to_indices[candidate.doc_id].append((chunk["chunk_index"], candidate.chunk_id))

    # For each chunk, check if it has a neighbor in top 10
    proximity_bonuses = {}
    for candidate in candidates.candidates:
        chunk = chunk_map.get(candidate.chunk_id)
        if not chunk:
            proximity_bonuses[candidate.chunk_id] = 0.0
            continue

        chunk_index = chunk["chunk_index"]
        doc_id = candidate.doc_id
        indices_in_doc = doc_to_indices.get(doc_id, [])

        has_neighbor = False
        for idx, cid in indices_in_doc:
            if cid != candidate.chunk_id and abs(chunk_index - idx) <= 1:
                has_neighbor = True
                break

        proximity_bonuses[candidate.chunk_id] = 1.0 if has_neighbor else 0.0

    # 3. Score each candidate with heuristic formula
    scored_candidates = []
    for rank, candidate in enumerate(candidates.candidates, start=1):
        chunk = chunk_map.get(candidate.chunk_id)
        if not chunk:
            continue

        # Extract quality_score from metadata
        quality_score = chunk.get("metadata", {}).get("doc_quality_score", 0.5)

        # Check source retrievers
        bm25_hit = 1.0 if "bm25" in candidate.source_retrievers else 0.0
        dense_hit = 1.0 if "dense" in candidate.source_retrievers else 0.0

        # Proximity bonus
        proximity_bonus = proximity_bonuses.get(candidate.chunk_id, 0.0)

        # Heuristic score
        heuristic_score = (
            0.40 * (1.0 / (rank + 1)) +
            0.20 * quality_score +
            0.15 * bm25_hit +
            0.15 * dense_hit +
            0.10 * proximity_bonus
        )

        scored_candidates.append((candidate, heuristic_score))

    # 4. Sort by heuristic_score descending
    scored_candidates.sort(key=lambda x: x[1], reverse=True)

    # 5. Post-rerank diversity: max_per_doc_post_rerank
    max_per_doc = plan.rerank.max_per_doc_post_rerank
    doc_counts = defaultdict(int)
    filtered = []
    for candidate, score in scored_candidates:
        if doc_counts[candidate.doc_id] < max_per_doc:
            filtered.append((candidate, score))
            doc_counts[candidate.doc_id] += 1

    # 6. Truncate to k_evidence
    k_evidence = plan.rerank.k_evidence
    filtered = filtered[:k_evidence]

    # 7. Build EvidenceChunk list
    evidence = []
    for rank, (candidate, score) in enumerate(filtered, start=1):
        evidence.append(EvidenceChunk(
            chunk_id=candidate.chunk_id,
            doc_id=candidate.doc_id,
            ckb_id=candidate.ckb_id,
            rerank_score=score,
            rerank_rank=rank,
            provenance="retrieval",
        ))

    # Trace
    elapsed_ms = int((time.time() - start_time) * 1000)
    trace = RerankTrace(
        k_rerank_in=len(candidates.candidates),
        k_evidence_out=len(evidence),
        model_used="heuristic_fallback",
        graph_expansion_count=0,  # No graph expansion in CP-07
        time_ms=elapsed_ms,
    )

    return RerankedEvidenceList(evidence=evidence, trace=trace)
