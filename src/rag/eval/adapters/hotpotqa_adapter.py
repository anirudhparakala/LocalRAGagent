"""HotpotQA distractor-dev adapter.

Handles supporting-fact paragraph tracking and document deduplication by article title.

Per BENCHMARK_SPEC.md CP-B07.
"""

import json
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

from ..models import BenchmarkItem

log = logging.getLogger(__name__)

# Shuffle seed for deterministic 1,000-item cap selection
_SHUFFLE_SEED = 42
_QUERY_CAP = 1000

# HotpotQA type → BenchmarkItem.category mapping
_HOTPOT_CATEGORY = {
    "bridge": "multi_hop",
    "comparison": "comparison",
}


def _normalize_doc_id(article_title: str) -> str:
    """Derive doc_id from article title (same formula as document extraction)."""
    return "hotpotqa_" + re.sub(r"[^a-z0-9]+", "_", article_title.lower()).strip("_")


def load_hotpotqa_dataset(
    data_dir: Path,
    query_cap: int = _QUERY_CAP,
) -> Tuple[List[Dict], List[BenchmarkItem]]:
    """Load HotpotQA distractor-dev dataset.

    Applies deterministic shuffle with seed 42 and caps at query_cap items.
    Deduplicates documents by article title (first-occurrence wins).

    Returns:
        documents: [{"doc_id": str, "title": str, "text": str, "canonical_url": str}]
        benchmark_items: List[BenchmarkItem]
    """
    json_path = data_dir / "hotpot_dev_distractor_v1.json"
    if not json_path.exists():
        raise FileNotFoundError(f"hotpot_dev_distractor_v1.json not found at {json_path}")

    log.info("Loading HotpotQA from %s ...", json_path)
    with open(json_path, encoding="utf-8") as f:
        raw_items = json.load(f)

    log.info("Loaded %d raw HotpotQA items", len(raw_items))

    # Deterministic shuffle and cap
    rng = random.Random(_SHUFFLE_SEED)
    shuffled = list(raw_items)
    rng.shuffle(shuffled)
    selected = shuffled[:query_cap]

    log.info("Selected %d items (cap=%d, seed=%d)", len(selected), query_cap, _SHUFFLE_SEED)

    # Collect unique documents (first-occurrence wins by article title)
    seen_doc_ids: Dict[str, bool] = {}
    documents: List[Dict] = []
    items: List[BenchmarkItem] = []

    for raw in selected:
        item_id = raw["_id"]
        question = raw["question"]
        answer = raw["answer"]
        item_type = raw.get("type", "bridge")
        supporting_facts = raw.get("supporting_facts", [])
        context = raw.get("context", [])

        # Extract unique documents from context
        for article_title, sentences in context:
            doc_id = _normalize_doc_id(article_title)
            if doc_id not in seen_doc_ids:
                seen_doc_ids[doc_id] = True
                canonical_url = f"hotpotqa://distractor/{doc_id}"
                documents.append({
                    "doc_id": doc_id,
                    "title": article_title,
                    "text": " ".join(sentences),
                    "canonical_url": canonical_url,
                })

        # Derive gold_doc_ids from supporting_facts article titles
        gold_doc_ids_set: Dict[str, None] = {}
        for sf_title, _sent_idx in supporting_facts:
            gid = _normalize_doc_id(sf_title)
            gold_doc_ids_set[gid] = None
        gold_doc_ids = list(gold_doc_ids_set.keys())

        category = _HOTPOT_CATEGORY.get(item_type, "multi_hop")

        items.append(BenchmarkItem(
            id=f"hotpotqa_{item_id}",
            dataset_name="hotpotqa",
            query=question,
            category=category,
            expected_answer=answer,
            gold_doc_ids=gold_doc_ids,
            answerable=True,
            metadata={
                "level": raw.get("level", ""),
                "supporting_facts": supporting_facts,
            },
        ))

    log.info(
        "HotpotQA: %d unique docs, %d items (categories: %s)",
        len(documents),
        len(items),
        {cat: sum(1 for it in items if it.category == cat) for cat in {"multi_hop", "comparison"}},
    )
    return documents, items
