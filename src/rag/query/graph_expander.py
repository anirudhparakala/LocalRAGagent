"""Post-rerank graph expansion.

Per CP-17, PHASE2_RAG_BUILD_SPEC.md Step 5 (graph integration).

Expands top-K reranked evidence via adjacency/parent/explicit edges,
scores via heuristic mini-rerank, enforces per-seed and total caps.
"""

import sqlite3
from typing import Dict, List

from ..db.ops_chunk import get_chunks_by_ids_multi
from ..models.schemas import ExpansionCandidate, EvidenceChunk, GraphPolicyConfig

# Edge type preference order for cap enforcement and deterministic tie-breaking
_EDGE_PRIORITY = {"adjacent": 0, "parent": 1, "references": 2}


def expand_graph(
    seeds: List[EvidenceChunk],
    graph_policy: GraphPolicyConfig,
    conns: Dict[str, sqlite3.Connection],
) -> List[ExpansionCandidate]:
    """Expand reranked evidence via graph edges.

    Args:
        seeds: Top plan.graph_policy.seed_k chunks from rerank output.
        graph_policy: GraphPolicyConfig from RetrievalPlan.
        conns: Dict keyed by ckb_id → sqlite3.Connection.

    Returns:
        Sorted list of ExpansionCandidates (capped at expansion_cap_total).
    """
    if not seeds:
        return []

    seed_chunk_ids = {s.chunk_id for s in seeds}
    seed_rank_map = {s.chunk_id: s.rerank_rank for s in seeds}

    edge_allowlist = graph_policy.edge_allowlist
    per_seed_cap = graph_policy.per_seed_cap
    expansion_cap_total = graph_policy.expansion_cap_total

    # --- Step 2: Edge traversal per seed ---
    # Accumulate (neighbor_chunk_id, edge_type, seed_chunk_id) triples.
    # Dedup by neighbor_chunk_id keeping first occurrence (ordered by seed rerank_rank asc,
    # then edge_type preference, then chunk_id lexicographic order).
    seen_neighbors: dict = {}  # chunk_id -> (edge_type, seed_chunk_id) first-seen

    total_added = 0

    for seed in sorted(seeds, key=lambda s: s.rerank_rank):
        if total_added >= expansion_cap_total:
            break

        if not edge_allowlist:
            continue

        placeholders = ",".join("?" * len(edge_allowlist))
        _seed_conn = conns.get(seed.ckb_id) or next(iter(conns.values()))
        cursor = _seed_conn.cursor()

        # Bidirectional edge query (both from and to)
        cursor.execute(
            f"""
            SELECT to_chunk_id AS neighbor_id, edge_type FROM edge
            WHERE from_chunk_id = ? AND active = 1 AND edge_type IN ({placeholders})
            UNION
            SELECT from_chunk_id AS neighbor_id, edge_type FROM edge
            WHERE to_chunk_id = ? AND active = 1 AND edge_type IN ({placeholders})
            """,
            (seed.chunk_id, *edge_allowlist, seed.chunk_id, *edge_allowlist),
        )
        rows = cursor.fetchall()

        # Collect eligible neighbors for this seed; sort by priority then chunk_id
        neighbors_for_seed = []
        for row in rows:
            neighbor_id = row[0]
            edge_type = row[1]
            if neighbor_id in seed_chunk_ids:
                continue  # skip chunks already in seed set
            neighbors_for_seed.append((neighbor_id, edge_type))

        # Sort: edge priority asc, then chunk_id lexicographic (determinism)
        neighbors_for_seed.sort(
            key=lambda x: (_EDGE_PRIORITY.get(x[1], 99), x[0])
        )

        # Apply per_seed_cap and global expansion_cap_total
        added_for_seed = 0
        for neighbor_id, edge_type in neighbors_for_seed:
            if added_for_seed >= per_seed_cap:
                break
            if total_added >= expansion_cap_total:
                break
            if neighbor_id in seen_neighbors:
                continue  # already claimed by an earlier seed
            seen_neighbors[neighbor_id] = (edge_type, seed.chunk_id)
            added_for_seed += 1
            total_added += 1

    # --- Step 3: Build raw ExpansionCandidate objects (text_norm/doc_id/ckb_id = None yet) ---
    expansion_candidates = [
        ExpansionCandidate(
            chunk_id=neighbor_id,
            graph_seed_chunk_id=seed_chunk_id,
            edge_type=edge_type,
        )
        for neighbor_id, (edge_type, seed_chunk_id) in seen_neighbors.items()
    ]

    if not expansion_candidates:
        return []

    # --- Step 4: Batch fetch text and metadata from SQLite ---
    fetched = get_chunks_by_ids_multi(conns, [ec.chunk_id for ec in expansion_candidates])
    fetched_map = {c["chunk_id"]: c for c in fetched}

    enriched = []
    for ec in expansion_candidates:
        chunk_row = fetched_map.get(ec.chunk_id)
        if chunk_row is None:
            continue  # silently skip DB misses
        ec.text_norm = chunk_row.get("text_norm") or ""
        ec.doc_id = chunk_row.get("doc_id")
        ec.ckb_id = chunk_row.get("ckb_id")
        enriched.append(ec)

    # --- Step 5: Heuristic mini-rerank ---
    if graph_policy.mini_rerank:
        for ec in enriched:
            seed_rank = seed_rank_map.get(ec.graph_seed_chunk_id, 1)
            chunk_row = fetched_map.get(ec.chunk_id, {})
            doc_quality_score = chunk_row.get("metadata", {}).get("doc_quality_score", 0.5) if chunk_row.get("metadata") else 0.5
            edge_type_bonus = {"adjacent": 1.0, "parent": 0.5, "references": 0.25}.get(ec.edge_type, 0.0)
            text_present = 1.0 if ec.text_norm else 0.0

            ec.mini_rerank_score = (
                0.40 * (1.0 / (seed_rank + 1))
                + 0.20 * doc_quality_score
                + 0.25 * edge_type_bonus
                + 0.15 * text_present
            )

        enriched.sort(key=lambda ec: ec.mini_rerank_score, reverse=True)
    else:
        # Deterministic order: edge_type preference then chunk_id
        enriched.sort(key=lambda ec: (_EDGE_PRIORITY.get(ec.edge_type, 99), ec.chunk_id))
        for ec in enriched:
            ec.mini_rerank_score = 0.0

    return enriched
