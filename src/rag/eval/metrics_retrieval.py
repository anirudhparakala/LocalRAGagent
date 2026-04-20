"""Deterministic retrieval metrics: nDCG@k, Recall@k, Precision@k, MRR.

Per BENCHMARK_SPEC.md CP-B04. All functions are pure (no I/O), fully deterministic.

nDCG uses TREC-standard graded gains (NOT binarized) to match BEIR leaderboard numbers.
"""

import math
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from .models import BenchmarkResult


def recall_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float:
    """Recall@k: fraction of relevant docs found in top-k retrieved.

    Any qrel score >= 1 is relevant.
    Returns 0.0 if no relevant docs exist.
    """
    relevant = {doc_id for doc_id, score in gold.items() if score >= 1}
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(relevant & top_k) / len(relevant)


def precision_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float:
    """Precision@k: fraction of top-k retrieved docs that are relevant.

    Any qrel score >= 1 is relevant.
    Returns 0.0 if k == 0.
    """
    if k == 0:
        return 0.0
    relevant = {doc_id for doc_id, score in gold.items() if score >= 1}
    top_k = retrieved[:k]
    hits = sum(1 for d in top_k if d in relevant)
    return hits / k


def mrr(retrieved: List[str], gold: Dict[str, int]) -> float:
    """Mean Reciprocal Rank: reciprocal rank of first relevant doc.

    Any qrel score >= 1 is relevant.
    Returns 0.0 if no relevant doc is found.
    """
    relevant = {doc_id for doc_id, score in gold.items() if score >= 1}
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float:
    """nDCG@k using TREC-standard graded DCG gains.

    Formula: gain_i = (2^rel_i - 1) / log2(rank_i + 1)
    where rel_i is the raw qrel score (0, 1, or 2) at rank i.

    iDCG is computed from the gold dict sorted by descending score, truncated to k.
    This matches the BEIR leaderboard (binarizing would produce wrong numbers for
    NFCorpus and TREC-COVID which use scores 0/1/2).

    Returns 0.0 if iDCG == 0.
    """
    if k == 0:
        return 0.0

    # DCG@k for the retrieved list
    dcg = 0.0
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        rel = gold.get(doc_id, 0)
        dcg += (2 ** rel - 1) / math.log2(rank + 1)

    # iDCG@k: ideal ranking from gold (sorted descending)
    ideal_rels = sorted(gold.values(), reverse=True)[:k]
    idcg = sum(
        (2 ** rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def compute_retrieval_scores(
    retrieved_doc_ids: List[str],
    gold_qrels: Dict[str, int],   # {doc_id: relevance_score}
    k_values: List[int],
) -> Dict[str, float]:
    """Compute all retrieval metrics for a single item.

    Returns dict like {"recall@1": ..., "recall@5": ..., "recall@10": ...,
                       "recall@100": ..., "ndcg@10": ..., "mrr": ...}
    """
    scores: Dict[str, float] = {}
    for k in k_values:
        scores[f"recall@{k}"] = recall_at_k(retrieved_doc_ids, gold_qrels, k)
        scores[f"precision@{k}"] = precision_at_k(retrieved_doc_ids, gold_qrels, k)
        scores[f"ndcg@{k}"] = ndcg_at_k(retrieved_doc_ids, gold_qrels, k)
    scores["mrr"] = mrr(retrieved_doc_ids, gold_qrels)
    return scores


def aggregate_retrieval_scores(
    results: "List[BenchmarkResult]",
    k_values: List[int],
) -> Dict[str, float]:
    """Macro-average of per-item retrieval_scores across all non-failed results.

    Skips results with status != "ok" or empty retrieval_scores.
    """
    buckets: Dict[str, List[float]] = {}
    for r in results:
        if r.status != "ok" or not r.retrieval_scores:
            continue
        for key, val in r.retrieval_scores.items():
            buckets.setdefault(key, []).append(val)
    return {key: sum(vs) / len(vs) for key, vs in buckets.items() if vs}
