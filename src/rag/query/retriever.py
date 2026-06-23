"""Hybrid retrieval with BM25 + dense + RRF fusion.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 4.
"""

import logging
import sqlite3
import time
from typing import Dict, List
from collections import defaultdict

logger = logging.getLogger(__name__)

from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

from ..models.schemas import RetrievalPlan, Candidate, CandidateSet, RetrievalTrace
from ..index.bm25_store import BM25Store
from ..index.qdrant_store import QdrantStore
from ..index.embedder import embed_query
from ..db.ops_chunk import get_chunks_by_ids, get_chunks_by_ids_multi


def _normalize_tier(raw: str | None) -> str:
    """Map stored uppercase tier to lowercase vocabulary used by quality_tier_map."""
    if raw == "DEGRADED":
        return "degraded"
    return "nominal"  # "OK", None, or any unexpected value → nominal


def retrieve_candidates(
    plan: RetrievalPlan,
    bm25_stores: Dict[str, BM25Store],
    qdrant_stores: List[QdrantStore],
    conns: Dict[str, sqlite3.Connection],
    ckb_config: dict,
) -> CandidateSet:
    """Retrieve candidates via BM25 + dense + RRF fusion across all CKBs.

    Per CP-07: includes BM25 enrichment with get_chunks_by_ids_multi,
    within_doc_span_dedup stub (no-op for CP-07, chunks have no overlap),
    and warm-start stub (no-op for first turn).

    Args:
        plan: RetrievalPlan
        bm25_stores: dict keyed by ckb_id → BM25Store (supports multi-CKB)
        qdrant_stores: list of QdrantStore instances, one per CKB
        conns: dict keyed by ckb_id → sqlite3.Connection
        ckb_config: CKBConfig.runtime dict (for embed_query)

    Returns:
        CandidateSet with fused candidates

    Raises:
        ValueError: if plan.hard_filters.ckb_ids is empty
    """
    if not plan.hard_filters.ckb_ids:
        raise ValueError("retrieve_candidates: ckb_ids must not be empty")

    start_time = time.time()

    # 1. BM25 retrieval — union across all stores, dedup by chunk_id keeping highest score
    # Append expanded_terms to BM25 query so synonym/alias expansion actually fires
    bm25_query = plan.query_forms.bm25_query
    if plan.query_forms.expanded_terms:
        bm25_query = bm25_query + " " + " ".join(plan.query_forms.expanded_terms)

    bm25_best: Dict[str, float] = {}
    for ckb_id in plan.hard_filters.ckb_ids:
        store = bm25_stores.get(ckb_id)
        if store is not None:
            for chunk_id, score in store.query(
                bm25_query, top_k=plan.budgets.n_bm25
            ):
                if chunk_id not in bm25_best or score > bm25_best[chunk_id]:
                    bm25_best[chunk_id] = score

    bm25_results = list(bm25_best.items())  # [(chunk_id, score), ...]

    # BM25 enrichment: populate doc_id and ckb_id from SQLite
    bm25_chunk_ids = [chunk_id for chunk_id, _ in bm25_results]
    bm25_chunks = get_chunks_by_ids_multi(conns, bm25_chunk_ids)
    chunk_id_to_meta = {c["chunk_id"]: c for c in bm25_chunks}

    bm25_candidates = {}
    for chunk_id, score in bm25_results:
        meta = chunk_id_to_meta.get(chunk_id)
        if meta:
            bm25_candidates[chunk_id] = {
                "doc_id": meta["doc_id"],
                "ckb_id": meta["ckb_id"],
                "bm25_score": score,
                "quality_tier": _normalize_tier((meta.get("metadata") or {}).get("doc_quality_tier")),
            }

    # 2. Dense retrieval
    query_vector = embed_query(plan.query_forms.dense_query, ckb_config)

    # Build Qdrant filter — MatchAny handles both single and multi-CKB correctly
    qdrant_filter = Filter(
        must=[
            FieldCondition(key="ckb_id", match=MatchAny(any=plan.hard_filters.ckb_ids)),
            FieldCondition(key="active", match=MatchValue(value=True)),
        ]
    )

    raw_dense: list = []
    for qs in qdrant_stores:
        raw_dense.extend(qs.search(
            query_vector=query_vector,
            limit=plan.budgets.n_dense,
            filters=qdrant_filter,
        ))
    # Dedup by chunk_id keeping highest score
    _seen_dense: Dict[str, dict] = {}
    for hit in raw_dense:
        cid = hit["chunk_id"]
        if cid not in _seen_dense or hit["score"] > _seen_dense[cid]["score"]:
            _seen_dense[cid] = hit
    dense_results = list(_seen_dense.values())


    dense_candidates = {}
    for hit in dense_results:
        chunk_id = hit["chunk_id"]
        dense_candidates[chunk_id] = {
            "doc_id": hit["payload"]["doc_id"],
            "ckb_id": hit["payload"]["ckb_id"],
            "dense_score": hit["score"],
            "quality_tier": _normalize_tier(hit["payload"].get("quality_tier")),
        }

    # 3. Warm-start: inject chunks from last-cited docs if boost_doc_ids is non-empty
    warm_candidates = {}
    if plan.soft_boosts.boost_doc_ids:
        placeholders = ",".join("?" * len(plan.soft_boosts.boost_doc_ids))
        _warm_rows: list = []
        for _conn in conns.values():
            _cursor = _conn.cursor()
            _cursor.execute(
                f"""
                SELECT chunk_id, doc_id, ckb_id, chunk_index FROM chunk
                WHERE doc_id IN ({placeholders}) AND active = 1
                AND boilerplate_flag = 0 AND duplicate_of_chunk_id IS NULL
                ORDER BY chunk_index ASC
                """,
                tuple(plan.soft_boosts.boost_doc_ids),
            )
            _warm_rows.extend(_cursor.fetchall())
        # Sort by chunk_index across all CKBs, dedup, take top n_warm
        _warm_seen: set = set()
        for row in sorted(_warm_rows, key=lambda r: r["chunk_index"]):
            if len(warm_candidates) >= plan.budgets.n_warm:
                break
            cid = row["chunk_id"]
            if cid in _warm_seen:
                continue
            _warm_seen.add(cid)
            warm_candidates[cid] = {
                "doc_id": row["doc_id"],
                "ckb_id": row["ckb_id"],
                "warm_rank": len(warm_candidates) + 1,
            }

    # Fetch metadata for warm-only chunks (not already in chunk_id_to_meta from BM25 path)
    missing_warm_ids = [
        cid for cid in warm_candidates if cid not in chunk_id_to_meta
    ]
    if missing_warm_ids:
        extra_chunks = get_chunks_by_ids_multi(conns, missing_warm_ids)
        chunk_id_to_meta.update({c["chunk_id"]: c for c in extra_chunks})

    # Build quality_tier_map: warm → bm25 → dense (dense has final precedence)
    quality_tier_map: Dict[str, str] = {}
    for chunk_id in warm_candidates:
        meta = chunk_id_to_meta.get(chunk_id)
        tier = _normalize_tier((meta.get("metadata") or {}).get("doc_quality_tier")) if meta else "nominal"
        quality_tier_map[chunk_id] = tier
    for chunk_id, data in bm25_candidates.items():
        quality_tier_map[chunk_id] = data["quality_tier"]
    for chunk_id, data in dense_candidates.items():
        quality_tier_map[chunk_id] = data["quality_tier"]

    # 4. Union
    all_chunk_ids = (
        set(bm25_candidates.keys())
        | set(dense_candidates.keys())
        | set(warm_candidates.keys())
    )
    union_count_pre_cap = len(all_chunk_ids)

    # 5. Exclusions (boilerplate, duplicates)
    excluded_chunk_ids: set = set()
    if plan.exclusions.exclude_boilerplate or plan.exclusions.exclude_duplicates:
        conditions = []
        if plan.exclusions.exclude_boilerplate:
            conditions.append("boilerplate_flag = 1")
        if plan.exclusions.exclude_duplicates:
            conditions.append("duplicate_of_chunk_id IS NOT NULL")

        if conditions:
            where_clause = " OR ".join(conditions)
            for _conn in conns.values():
                _cursor = _conn.cursor()
                _cursor.execute(f"SELECT chunk_id FROM chunk WHERE {where_clause}")
                excluded_chunk_ids.update(row["chunk_id"] for row in _cursor.fetchall())

    # Apply exclusions
    all_chunk_ids -= excluded_chunk_ids
    all_chunk_ids -= set(plan.exclusions.exclude_chunk_ids)

    # 6. within_doc_span_dedup (stub for CP-07 - no-op, chunks don't overlap)
    # Full implementation deferred to CP-11

    # 7. Diversity cap (max_per_doc_pre_rerank) — read from plan to stay in sync with config
    max_per_doc = plan.rerank.max_per_doc_pre_rerank
    doc_to_chunks: Dict[str, List[str]] = defaultdict(list)
    for chunk_id in all_chunk_ids:
        doc_id = (
            bm25_candidates.get(chunk_id, {}).get("doc_id")
            or dense_candidates.get(chunk_id, {}).get("doc_id")
            or warm_candidates.get(chunk_id, {}).get("doc_id")  # required for warm-only chunks
        )
        if doc_id:
            doc_to_chunks[doc_id].append(chunk_id)

    filtered_chunk_ids: set = set()
    for doc_id, chunk_ids in doc_to_chunks.items():
        chunk_scores = []
        for chunk_id in chunk_ids:
            score = (
                bm25_candidates.get(chunk_id, {}).get("bm25_score", 0.0)
                + dense_candidates.get(chunk_id, {}).get("dense_score", 0.0)
            )
            chunk_scores.append((chunk_id, score))
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        filtered_chunk_ids.update([cid for cid, _ in chunk_scores[:max_per_doc]])

    all_chunk_ids = filtered_chunk_ids

    # 8. RRF fusion
    k = plan.fusion.rrf_k

    # Build ranked lists
    bm25_ranked = [cid for cid, _ in bm25_results if cid in all_chunk_ids]
    dense_ranked = [hit["chunk_id"] for hit in dense_results if hit["chunk_id"] in all_chunk_ids]

    # Build warm ranked list (sorted by warm_rank ascending = best first)
    warm_ranked = [
        r[0] for r in sorted(warm_candidates.items(), key=lambda x: x[1]["warm_rank"])
        if r[0] in all_chunk_ids
    ]

    # Build rank dicts for O(1) lookup — avoids O(n²) list.index() inside the loop
    bm25_rank = {cid: i + 1 for i, cid in enumerate(bm25_ranked)}
    dense_rank = {cid: i + 1 for i, cid in enumerate(dense_ranked)}
    warm_rank = {cid: warm_candidates[cid]["warm_rank"] for cid in warm_ranked}

    # Compute RRF scores with optional degraded-chunk penalty
    penalty = plan.degraded_rrf_penalty
    rrf_scores: Dict[str, float] = {}
    for chunk_id in all_chunk_ids:
        rrf_score = 0.0
        if chunk_id in bm25_rank:
            rrf_score += 1.0 / (k + bm25_rank[chunk_id])
        if chunk_id in dense_rank:
            rrf_score += 1.0 / (k + dense_rank[chunk_id])
        if chunk_id in warm_rank:
            rrf_score += 1.0 / (k + warm_rank[chunk_id])
        if penalty > 0.0 and quality_tier_map.get(chunk_id, "nominal") == "degraded":
            rrf_score *= (1.0 - penalty)
        rrf_scores[chunk_id] = rrf_score

    # Sort by RRF score descending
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
            quality_tier=quality_tier_map.get(chunk_id, "nominal"),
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
