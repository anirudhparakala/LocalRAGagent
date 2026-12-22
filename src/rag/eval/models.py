"""BenchmarkItem and BenchmarkResult dataclasses for benchmark evaluation.

Per BENCHMARK_SPEC.md §4.
"""

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkItem:
    """Single benchmark evaluation item."""

    id: str                           # Stable: f"{dataset_name}_{query_id}"
    dataset_name: str                 # "beir_scifact" | "hotpotqa" | "legalbench_rag"
    query: str                        # Raw query text
    category: str                     # "lookup" | "multi_hop" | "comparison" | "legal"
    expected_answer: Optional[str]    # None for retrieval-only items
    gold_doc_ids: List[str]           # BEIR/dataset doc IDs (not our internal IDs)
    answerable: bool                  # False → expected not-found behavior
    metadata: Dict[str, Any]          # Dataset-specific fields


@dataclass
class BenchmarkResult:
    """Result of evaluating a single BenchmarkItem."""

    id: str                               # matches BenchmarkItem.id
    dataset_name: str
    query: str
    status: str                           # "ok" | "failed" | "skipped"
    error: Optional[str]                  # populated when status == "failed"

    # Retrieval
    retrieved_chunk_ids: List[str]
    retrieved_doc_ids: List[str]          # mapped from chunk_ids via manifest
    retrieval_scores: Dict[str, float]    # {"recall@10": 0.8, "ndcg@10": 0.72, ...}

    # Answer (full-pipeline only, None for retrieval-only)
    actual_answer: Optional[str]
    verification_status: Optional[str]        # from TurnResult.verified.status
    cited_chunk_ids: Optional[List[str]]
    context_chunk_ids: Optional[List[str]]    # same as cited_chunk_ids; from citation_index
    grounding_scores: Optional[Dict[str, float]]
    semantic_scores: Optional[Dict[str, float]]    # DeepEval output
    answer_scores: Optional[Dict[str, float]]      # {"exact_match": float, "token_f1": float, "keyword_coverage": float}

    # PRD1 + PRD2 quality signals (full-pipeline only, None for retrieval-only)
    has_degraded_evidence: Optional[bool]
    verifier_citation_density: Optional[float]

    # Timings (ms)
    timings: Dict[str, int]
    total_ms: int

    # CP-S03: evaluation tier label ("T1".."T7"); "" for runs that predate tiers.
    tier: str = ""


def benchmark_item_to_jsonl_line(item: BenchmarkItem) -> str:
    """Serialize BenchmarkItem to a JSON line using dataclasses.asdict()."""
    return json.dumps(dataclasses.asdict(item))


def load_jsonl(path: str) -> List[BenchmarkItem]:
    """Deserialize a .jsonl file of BenchmarkItem dicts back into BenchmarkItem objects.

    Each line is a JSON object; reconstruct via BenchmarkItem(**json.loads(line)).
    Skips blank lines. Raises on malformed JSON.
    """
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(BenchmarkItem(**json.loads(line)))
    return items
