"""Hybrid retrieval with BM25 + dense + RRF fusion.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 4.
"""

import sqlite3
import time
from typing import List
from collections import defaultdict

from qdrant_client.models import Filter, FieldCondition, MatchValue

from ..models.schemas import RetrievalPlan, Candidate, CandidateSet, RetrievalTrace
from ..index.bm25_store import BM25Store
from ..index.qdrant_store import QdrantStore
from ..index.embedder import embed_query
from ..db.ops_chunk import get_chunks_by_ids


def retrieve_candidates(
    plan: RetrievalPlan,
    bm25_store: BM25Store,
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    ckb_config: dict,
) -> CandidateSet:
    """Retrieve candidates via BM25 + dense + RRF fusion.

    Per CP-07: includes BM25 enrichment with get_chunks_by_ids,
    within_doc_span_dedup stub (no-op for CP-07, chunks have no overlap),
    and warm-start stub (no-op for first turn).

    Args:
        plan: RetrievalPlan
        bm25_store: BM25Store instance (already loaded)
        qdrant_store: QdrantStore instance
        conn: SQLite connection
        ckb_config: CKBConfig.runtime dict (for embed_query)

    Returns:
        CandidateSet with fused candidates
    """
    start_time = time.time()

    # 1. BM25 retrieval
    bm25_results = bm25_store.query(
        plan.query_forms.bm25_query,
        top_k=plan.budgets.n_bm25,
    )  # Returns list of (chunk_id, score)

    # BM25 enrichment: populate doc_id and ckb_id from SQLite
    bm25_chunk_ids = [chunk_id for chunk_id, _ in bm25_results]
    bm25_chunks = get_chunks_by_ids(conn, bm25_chunk_ids)
    chunk_id_to_meta = {c["chunk_id"]: c for c in bm25_chunks}

    bm25_candidates = {}
    for chunk_id, score in bm25_results:
        meta = chunk_id_to_meta.get(chunk_id)
        if meta:
            bm25_candidates[chunk_id] = {
                "doc_id": meta["doc_id"],
                "ckb_id": meta["ckb_id"],
                "bm25_score": score,
            }

    # 2. Dense retrieval
    query_vector = embed_query(plan.query_forms.dense_query, ckb_config)

    # Build Qdrant filter (single CKB for CP-07)
    qdrant_filter = Filter(
        must=[
            FieldCondition(key="ckb_id", match=MatchValue(value=plan.hard_filters.ckb_ids[0])),
            FieldCondition(key="active", match=MatchValue(value=True)),
        ]
    )

    dense_results = qdrant_store.search(
        query_vector=query_vector,
        limit=plan.budgets.n_dense,
        filters=qdrant_filter,
    )

    dense_candidates = {}
    for hit in dense_results:
        chunk_id = hit["chunk_id"]
        dense_candidates[chunk_id] = {
            "doc_id": hit["payload"]["doc_id"],
            "ckb_id": hit["payload"]["ckb_id"],
            "dense_score": hit["score"],
        }

    # 3. Warm-start (stub for CP-07 - no-op on first turn)
    warm_candidates = {}

    # 4. Union
    all_chunk_ids = set(bm25_candidates.keys()) | set(dense_candidates.keys()) | set(warm_candidates.keys())
    union_count_pre_cap = len(all_chunk_ids)

    # 5. Exclusions (boilerplate, duplicates)
    # Query excluded chunks
    excluded_chunk_ids = set()
    if plan.exclusions.exclude_boilerplate or plan.exclusions.exclude_duplicates:
        cursor = conn.cursor()
        conditions = []
        if plan.exclusions.exclude_boilerplate:
            conditions.append("boilerplate_flag = 1")
        if plan.exclusions.exclude_duplicates:
            conditions.append("duplicate_of_chunk_id IS NOT NULL")

        if conditions:
            where_clause = " OR ".join(conditions)
            cursor.execute(f"SELECT chunk_id FROM chunk WHERE {where_clause}")
            excluded_chunk_ids = {row["chunk_id"] for row in cursor.fetchall()}

    # Apply exclusions
    all_chunk_ids -= excluded_chunk_ids
    all_chunk_ids -= set(plan.exclusions.exclude_chunk_ids)

    # 6. within_doc_span_dedup (stub for CP-07 - no-op, chunks don't overlap)
    # Full implementation deferred to CP-11

    # 7. Diversity cap (max_per_doc_pre_rerank)
    # Group by doc_id and limit
    # Hard-coded default 3 for CP-07 (plan doesn't carry this config value)
    max_per_doc = 3
    doc_to_chunks = defaultdict(list)
    for chunk_id in all_chunk_ids:
        # Get doc_id from either bm25 or dense candidates
        doc_id = bm25_candidates.get(chunk_id, {}).get("doc_id") or dense_candidates.get(chunk_id, {}).get("doc_id")
        if doc_id:
            doc_to_chunks[doc_id].append(chunk_id)

    # For each doc, keep only top max_per_doc by combined score
    filtered_chunk_ids = set()
    for doc_id, chunk_ids in doc_to_chunks.items():
        # Sort by combined score (simple sum for now, RRF will refine)
        chunk_scores = []
        for chunk_id in chunk_ids:
            score = (bm25_candidates.get(chunk_id, {}).get("bm25_score", 0.0) +
                     dense_candidates.get(chunk_id, {}).get("dense_score", 0.0))
            chunk_scores.append((chunk_id, score))
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        filtered_chunk_ids.update([cid for cid, _ in chunk_scores[:max_per_doc]])

    all_chunk_ids = filtered_chunk_ids

    # 8. RRF fusion
    k = plan.fusion.rrf_k

    # Build ranked lists
    bm25_ranked = [cid for cid, _ in bm25_results if cid in all_chunk_ids]
    dense_ranked = [hit["chunk_id"] for hit in dense_results if hit["chunk_id"] in all_chunk_ids]

    # Compute RRF scores
    rrf_scores = {}
    for chunk_id in all_chunk_ids:
        rrf_score = 0.0

        # BM25 contribution
        if chunk_id in bm25_ranked:
            rank = bm25_ranked.index(chunk_id) + 1  # 1-based
            rrf_score += 1.0 / (k + rank)

        # Dense contribution
        if chunk_id in dense_ranked:
            rank = dense_ranked.index(chunk_id) + 1  # 1-based
            rrf_score += 1.0 / (k + rank)

        rrf_scores[chunk_id] = rrf_score

    # Sort by RRF score
    sorted_chunks = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    # 9. Union cap
    sorted_chunks = sorted_chunks[:plan.budgets.union_cap]

    # 10. must_have_terms enforcement (no-op in CP-07 minimal)

    # 11. Build Candidate objects
    candidates = []
    for chunk_id, rrf_score in sorted_chunks:
        bm25_data = bm25_candidates.get(chunk_id, {})
        dense_data = dense_candidates.get(chunk_id, {})
        warm_data = warm_candidates.get(chunk_id, {})

        doc_id = bm25_data.get("doc_id") or dense_data.get("doc_id") or warm_data.get("doc_id")
        ckb_id = bm25_data.get("ckb_id") or dense_data.get("ckb_id") or warm_data.get("ckb_id")

        source_retrievers = []
        if chunk_id in bm25_candidates:
            source_retrievers.append("bm25")
        if chunk_id in dense_candidates:
            source_retrievers.append("dense")
        if chunk_id in warm_candidates:
            source_retrievers.append("warm")

        candidates.append(Candidate(
            chunk_id=chunk_id,
            doc_id=doc_id,
            ckb_id=ckb_id,
            rrf_score=rrf_score,
            bm25_score=bm25_data.get("bm25_score"),
            dense_score=dense_data.get("dense_score"),
            source_retrievers=source_retrievers,
            warm_start=(chunk_id in warm_candidates),
        ))

    # Trace
    elapsed_ms = int((time.time() - start_time) * 1000)
    trace = RetrievalTrace(
        bm25_count=len(bm25_candidates),
        dense_count=len(dense_candidates),
        warm_count=len(warm_candidates),
        union_count_pre_cap=union_count_pre_cap,
        union_count_post_cap=len(candidates),
        fusion_method="rrf",
        time_ms=elapsed_ms,
    )

    return CandidateSet(candidates=candidates, trace=trace)
