"""Cross-encoder reranker with heuristic fallback.

Per CP-15, PHASE2_RAG_BUILD_SPEC.md Step 5.
"""

import logging
import sqlite3
import time
from collections import defaultdict
from typing import Dict, List, Optional, Protocol, runtime_checkable

from ..db.ops_chunk import get_chunks_by_ids_multi
from ..models.schemas import (
    CandidateSet,
    EvidenceChunk,
    RerankedEvidenceList,
    RerankTrace,
    RetrievalPlan,
)
from .graph_expander import expand_graph

logger = logging.getLogger(__name__)

# Module-level constants (match rag_config.yaml defaults)
MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 512
BATCH_SIZE = 32

# Singleton mechanism: disambiguates "never loaded" from "load failed"
_UNLOADED = object()  # sentinel: model load not yet attempted
_CE_MODEL: object = _UNLOADED  # _UNLOADED → not tried; None → failed; CrossEncoder → loaded
_CE_LOAD_ATTEMPTS: int = 0  # GAP-08: counts failed load attempts; never reset


@runtime_checkable
class Reranker(Protocol):
    def rerank(
        self,
        plan: RetrievalPlan,
        candidates: CandidateSet,
        conns: Dict[str, sqlite3.Connection],
    ) -> RerankedEvidenceList: ...


class HeuristicReranker:
    """Deterministic heuristic reranker (formula-based, no model).

    Formula: 0.40*(1/(rank+1)) + 0.20*quality_score + 0.15*bm25_hit
             + 0.15*dense_hit + 0.10*proximity_bonus
    """

    def rerank(
        self,
        plan: RetrievalPlan,
        candidates: CandidateSet,
        conns: Dict[str, sqlite3.Connection],
    ) -> RerankedEvidenceList:
        start_time = time.time()

        k_rerank_in = plan.rerank.k_rerank_in
        truncated = candidates.candidates[:k_rerank_in]
        input_count = len(truncated)

        # Load chunk metadata from DB
        chunk_ids = [c.chunk_id for c in truncated]
        chunks = get_chunks_by_ids_multi(conns, chunk_ids)
        chunk_map = {c["chunk_id"]: c for c in chunks}

        # Proximity bonus: anchor set is truncated[:10]
        anchor_set = truncated[:10]
        doc_to_indices: dict = defaultdict(list)
        for candidate in anchor_set:
            chunk = chunk_map.get(candidate.chunk_id)
            if chunk:
                doc_to_indices[candidate.doc_id].append(
                    (chunk["chunk_index"], candidate.chunk_id)
                )

        # Score each candidate in truncated list
        scored: List = []
        for rank, candidate in enumerate(truncated, start=1):
            chunk = chunk_map.get(candidate.chunk_id)
            if not chunk:
                continue  # silently skip DB misses

            quality_score = chunk.get("metadata", {}).get("doc_quality_score", 0.5) if chunk.get("metadata") else 0.5
            bm25_hit = 1.0 if "bm25" in candidate.source_retrievers else 0.0
            dense_hit = 1.0 if "dense" in candidate.source_retrievers else 0.0

            # Proximity bonus: within ±1 chunk_index in same doc, different chunk
            chunk_index = chunk["chunk_index"]
            indices_in_doc = doc_to_indices.get(candidate.doc_id, [])
            proximity_bonus = 0.0
            for idx, cid in indices_in_doc:
                if cid != candidate.chunk_id and abs(chunk_index - idx) <= 1:
                    proximity_bonus = 1.0
                    break

            score = (
                0.40 * (1.0 / (rank + 1))
                + 0.20 * quality_score
                + 0.15 * bm25_hit
                + 0.15 * dense_hit
                + 0.10 * proximity_bonus
            )
            scored.append((candidate, score))

        # Sort descending
        scored.sort(key=lambda x: x[1], reverse=True)

        # Post-rerank diversity cap
        max_per_doc = plan.rerank.max_per_doc_post_rerank
        doc_counts: dict = defaultdict(int)
        filtered = []
        for candidate, score in scored:
            if doc_counts[candidate.doc_id] < max_per_doc:
                filtered.append((candidate, score))
                doc_counts[candidate.doc_id] += 1

        # Truncate to k_evidence
        k_evidence = plan.rerank.k_evidence
        filtered = filtered[:k_evidence]

        # Build EvidenceChunk list with 1-based rank in final output
        evidence = []
        for out_rank, (candidate, score) in enumerate(filtered, start=1):
            evidence.append(EvidenceChunk(
                chunk_id=candidate.chunk_id,
                doc_id=candidate.doc_id,
                ckb_id=candidate.ckb_id,
                rerank_score=score,
                rerank_rank=out_rank,
                provenance="retrieval",
                rrf_score=candidate.rrf_score,
                source_retrievers=list(candidate.source_retrievers),
                graph_seed_chunk_id=None,
                quality_tier=candidate.quality_tier,
            ))

        # Graph expansion (CP-17)
        graph_expansions_added = 0
        graph_expansion_time_ms = 0

        if plan.graph_policy.enabled and evidence and conns:
            graph_start = time.time()
            seeds = evidence[:plan.graph_policy.seed_k]
            expansion_candidates = expand_graph(seeds, plan.graph_policy, conns)

            existing_chunk_ids = {e.chunk_id for e in evidence}
            seed_score_map = {s.chunk_id: s.rerank_score for s in seeds}
            _type_factor = {"adjacent": 0.95, "parent": 0.85, "references": 0.70}

            for ec in expansion_candidates:
                if ec.chunk_id in existing_chunk_ids:
                    continue
                seed_score = seed_score_map.get(ec.graph_seed_chunk_id, 0.0)
                graph_score = seed_score * _type_factor.get(ec.edge_type, 0.80)
                evidence.append(EvidenceChunk(
                    chunk_id=ec.chunk_id,
                    doc_id=ec.doc_id,
                    ckb_id=ec.ckb_id,
                    rerank_score=graph_score,
                    rerank_rank=0,           # reassigned below
                    provenance="graph_expansion",
                    rrf_score=0.0,
                    source_retrievers=[],
                    graph_seed_chunk_id=ec.graph_seed_chunk_id,
                    quality_tier="nominal",
                ))
                graph_expansions_added += 1
                existing_chunk_ids.add(ec.chunk_id)

            # Re-sort merged list by rerank_score descending; reassign 1-based rerank_rank
            evidence.sort(key=lambda e: e.rerank_score, reverse=True)
            for i, e in enumerate(evidence, start=1):
                e.rerank_rank = i

            graph_expansion_time_ms = int((time.time() - graph_start) * 1000)
            logger.info(
                "graph_expansion: added=%d candidates=%d time_ms=%d",
                graph_expansions_added, len(expansion_candidates), graph_expansion_time_ms,
            )

        elapsed_ms = int((time.time() - start_time) * 1000)
        trace = RerankTrace(
            model_used="heuristic_fallback",
            batch_size=0,
            rerank_time_ms=elapsed_ms,
            cache_hits=0,
            input_count=input_count,
            output_count=len(evidence),
            graph_expansions_added=graph_expansions_added,
            graph_expansion_time_ms=graph_expansion_time_ms,
        )
        return RerankedEvidenceList(evidence=evidence, trace=trace)


class CrossEncoderReranker:
    """Cross-encoder reranker with automatic fallback to heuristic on load failure."""

    def rerank(
        self,
        plan: RetrievalPlan,
        candidates: CandidateSet,
        conns: Dict[str, sqlite3.Connection],
    ) -> RerankedEvidenceList:
        global _CE_MODEL, _CE_LOAD_ATTEMPTS

        # Attempt lazy load if not yet tried or if previous attempt was transient
        if _CE_MODEL is _UNLOADED:
            try:
                import torch  # noqa: PLC0415
                from sentence_transformers import CrossEncoder  # noqa: PLC0415
                _ce_device = "cuda" if torch.cuda.is_available() else "cpu"
                _CE_MODEL = CrossEncoder(MODEL_ID, max_length=MAX_LENGTH, device=_ce_device)
                logger.info("CrossEncoder loaded: %s on %s", MODEL_ID, _ce_device)
            except Exception as exc:
                _CE_LOAD_ATTEMPTS += 1
                if _CE_LOAD_ATTEMPTS >= 3:
                    logger.error(
                        "CrossEncoder failed to load after %d attempts; using heuristic permanently",
                        _CE_LOAD_ATTEMPTS,
                    )
                    _CE_MODEL = None  # now permanent
                else:
                    logger.warning(
                        "CrossEncoder load attempt %d failed; will retry next call: %s",
                        _CE_LOAD_ATTEMPTS, exc,
                    )
                    _CE_MODEL = _UNLOADED  # allow retry

        # Fall back to heuristic if load failed (permanent=None or transient=_UNLOADED)
        if _CE_MODEL is None or _CE_MODEL is _UNLOADED:
            logger.warning(
                "CrossEncoder unavailable (%s); using heuristic fallback",
                "permanent" if _CE_MODEL is None else "transient, will retry",
            )
            return HeuristicReranker().rerank(plan, candidates, conns)

        start_time = time.time()

        k_rerank_in = plan.rerank.k_rerank_in
        truncated = candidates.candidates[:k_rerank_in]
        input_count = len(truncated)

        # Load chunk texts from DB
        chunk_ids = [c.chunk_id for c in truncated]
        chunks = get_chunks_by_ids_multi(conns, chunk_ids)
        chunk_map = {c["chunk_id"]: c for c in chunks}

        # Build pairs for scoring — skip candidates not in DB
        query_text = plan.query_forms.dense_query
        valid_pairs = []
        valid_candidates = []
        for candidate in truncated:
            chunk = chunk_map.get(candidate.chunk_id)
            if chunk is None:
                continue  # silently skip DB misses
            chunk_text = chunk.get("text_norm") or ""
            valid_pairs.append((query_text, chunk_text))
            valid_candidates.append(candidate)

        if not valid_pairs:
            # No scorable candidates — return empty via heuristic trace
            elapsed_ms = int((time.time() - start_time) * 1000)
            return RerankedEvidenceList(
                evidence=[],
                trace=RerankTrace(
                    model_used=MODEL_ID,
                    batch_size=BATCH_SIZE,
                    rerank_time_ms=elapsed_ms,
                    cache_hits=0,
                    input_count=input_count,
                    output_count=0,
                    graph_expansions_added=0,
                    graph_expansion_time_ms=0,
                ),
            )

        # Score all pairs (CrossEncoder handles internal batching)
        raw_scores = _CE_MODEL.predict(valid_pairs, batch_size=BATCH_SIZE)

        # Pair candidates with their float scores
        scored = [
            (valid_candidates[i], float(raw_scores[i]))
            for i in range(len(valid_candidates))
        ]

        # Sort descending by score
        scored.sort(key=lambda x: x[1], reverse=True)

        # Post-rerank diversity cap
        max_per_doc = plan.rerank.max_per_doc_post_rerank
        doc_counts: dict = defaultdict(int)
        filtered = []
        for candidate, score in scored:
            if doc_counts[candidate.doc_id] < max_per_doc:
                filtered.append((candidate, score))
                doc_counts[candidate.doc_id] += 1

        # Truncate to k_evidence
        k_evidence = plan.rerank.k_evidence
        filtered = filtered[:k_evidence]

        # Build EvidenceChunk list with 1-based rank in final output
        evidence = []
        for out_rank, (candidate, score) in enumerate(filtered, start=1):
            evidence.append(EvidenceChunk(
                chunk_id=candidate.chunk_id,
                doc_id=candidate.doc_id,
                ckb_id=candidate.ckb_id,
                rerank_score=score,
                rerank_rank=out_rank,
                provenance="retrieval",
                rrf_score=candidate.rrf_score,
                source_retrievers=list(candidate.source_retrievers),
                graph_seed_chunk_id=None,
                quality_tier=candidate.quality_tier,
            ))

        # Graph expansion (CP-17)
        graph_expansions_added = 0
        graph_expansion_time_ms = 0

        if plan.graph_policy.enabled and evidence and conns:
            graph_start = time.time()
            seeds = evidence[:plan.graph_policy.seed_k]
            expansion_candidates = expand_graph(seeds, plan.graph_policy, conns)

            existing_chunk_ids = {e.chunk_id for e in evidence}
            seed_score_map = {s.chunk_id: s.rerank_score for s in seeds}
            _type_factor = {"adjacent": 0.95, "parent": 0.85, "references": 0.70}

            for ec in expansion_candidates:
                if ec.chunk_id in existing_chunk_ids:
                    continue
                seed_score = seed_score_map.get(ec.graph_seed_chunk_id, 0.0)
                graph_score = seed_score * _type_factor.get(ec.edge_type, 0.80)
                evidence.append(EvidenceChunk(
                    chunk_id=ec.chunk_id,
                    doc_id=ec.doc_id,
                    ckb_id=ec.ckb_id,
                    rerank_score=graph_score,
                    rerank_rank=0,           # reassigned below
                    provenance="graph_expansion",
                    rrf_score=0.0,
                    source_retrievers=[],
                    graph_seed_chunk_id=ec.graph_seed_chunk_id,
                    quality_tier="nominal",
                ))
                graph_expansions_added += 1
                existing_chunk_ids.add(ec.chunk_id)

            # Re-sort merged list by rerank_score descending; reassign 1-based rerank_rank
            evidence.sort(key=lambda e: e.rerank_score, reverse=True)
            for i, e in enumerate(evidence, start=1):
                e.rerank_rank = i

            graph_expansion_time_ms = int((time.time() - graph_start) * 1000)
            logger.info(
                "graph_expansion: added=%d candidates=%d time_ms=%d",
                graph_expansions_added, len(expansion_candidates), graph_expansion_time_ms,
            )

        elapsed_ms = int((time.time() - start_time) * 1000)
        trace = RerankTrace(
            model_used=MODEL_ID,
            batch_size=BATCH_SIZE,
            rerank_time_ms=elapsed_ms,
            cache_hits=0,
            input_count=input_count,
            output_count=len(evidence),
            graph_expansions_added=graph_expansions_added,
            graph_expansion_time_ms=graph_expansion_time_ms,
        )
        return RerankedEvidenceList(evidence=evidence, trace=trace)


def rerank(
    plan: Optional[RetrievalPlan],
    candidates: CandidateSet,
    conns: Optional[Dict[str, sqlite3.Connection]],
) -> RerankedEvidenceList:
    """Module-level rerank function.

    Uses CrossEncoderReranker (with automatic heuristic fallback on load failure).

    Empty-candidates guard fires before CrossEncoderReranker is instantiated.
    """
    if not candidates.candidates:
        return RerankedEvidenceList(
            evidence=[],
            trace=RerankTrace(
                model_used="heuristic_fallback",
                batch_size=0,
                rerank_time_ms=0,
                cache_hits=0,
                input_count=0,
                output_count=0,
                graph_expansions_added=0,
                graph_expansion_time_ms=0,
            ),
        )

    return CrossEncoderReranker().rerank(plan, candidates, conns)
