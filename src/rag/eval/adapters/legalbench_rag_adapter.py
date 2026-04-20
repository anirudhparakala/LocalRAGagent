"""LegalBench-RAG adapter.

Handles legal domain QA evaluation. Format is determined at download time.
See eval/datasets/legalbench_rag/FORMAT.md for field names.

Per BENCHMARK_SPEC.md CP-B09.
"""

import json
import logging
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

from ..models import BenchmarkItem

log = logging.getLogger(__name__)

_SHUFFLE_SEED = 42
_QUERY_CAP = 500


def _normalize_doc_id(doc_id: str) -> str:
    """Normalize a doc_id string to safe alphanumeric form."""
    return re.sub(r"[^a-z0-9]+", "_", doc_id.lower()).strip("_")


def load_legalbench_rag_dataset(
    data_dir: Path,
    query_cap: int = _QUERY_CAP,
) -> Tuple[List[Dict], List[BenchmarkItem]]:
    """Load LegalBench-RAG dataset.

    Tries multiple common formats from HuggingFace download.
    Falls back to manual JSONL loading.

    Returns:
        documents: [{"doc_id": str, "title": str, "text": str, "canonical_url": str}]
        benchmark_items: List[BenchmarkItem] with category="legal"
    """
    # Check FORMAT.md for field guidance
    format_md = data_dir / "FORMAT.md"
    dataset_info = data_dir / "dataset_info.json"

    # Try to load from saved JSONL splits
    raw_items = _load_raw_items(data_dir)

    if not raw_items:
        raise FileNotFoundError(
            f"No LegalBench-RAG data found at {data_dir}. "
            "Run download_benchmarks.py first, or manually place data here."
        )

    log.info("Loaded %d raw LegalBench-RAG items", len(raw_items))

    # Deterministic shuffle and cap
    rng = random.Random(_SHUFFLE_SEED)
    shuffled = list(raw_items)
    rng.shuffle(shuffled)
    selected = shuffled[:query_cap]
    log.info("Selected %d items (cap=%d)", len(selected), query_cap)

    # Detect fields
    sample = selected[0] if selected else {}
    fields = list(sample.keys())
    log.info("Dataset fields: %s", fields)

    # Field detection heuristics
    question_field = _detect_field(fields, ["question", "query", "input", "text"])
    answer_field = _detect_field(fields, ["answer", "output", "label", "target"])
    context_field = _detect_field(fields, ["context", "passage", "document", "content", "text"])
    id_field = _detect_field(fields, ["id", "_id", "idx", "index"])

    log.info(
        "Detected fields: question=%s, answer=%s, context=%s, id=%s",
        question_field, answer_field, context_field, id_field,
    )

    seen_doc_ids: Dict[str, bool] = {}
    documents: List[Dict] = []
    items: List[BenchmarkItem] = []

    for i, raw in enumerate(selected):
        item_id = str(raw.get(id_field, i)) if id_field else str(i)
        question = str(raw.get(question_field, "")) if question_field else ""
        answer = str(raw.get(answer_field, "")) if answer_field else None
        context = str(raw.get(context_field, "")) if context_field else ""

        if not question.strip():
            continue

        # Create document from context
        if context.strip():
            doc_id_raw = f"legalbench_{item_id}"
            doc_id = _normalize_doc_id(doc_id_raw)
            if doc_id not in seen_doc_ids:
                seen_doc_ids[doc_id] = True
                canonical_url = f"legalbench://legalbench_rag/{doc_id}"
                documents.append({
                    "doc_id": doc_id,
                    "title": f"Legal Document {item_id}",
                    "text": context,
                    "canonical_url": canonical_url,
                })
            gold_doc_ids = [doc_id]
        else:
            gold_doc_ids = []

        items.append(BenchmarkItem(
            id=f"legalbench_{item_id}",
            dataset_name="legalbench_rag",
            query=question,
            category="legal",
            expected_answer=answer,
            gold_doc_ids=gold_doc_ids,
            answerable=len(gold_doc_ids) > 0,
            metadata={"raw_fields": {k: v for k, v in raw.items() if k not in (question_field, answer_field, context_field)}},
        ))

    log.info(
        "LegalBench-RAG: %d unique docs, %d items",
        len(documents), len(items),
    )
    return documents, items


def _load_raw_items(data_dir: Path) -> List[Dict]:
    """Load raw items from available files."""
    # Try JSONL splits (from HuggingFace download)
    for split in ["test", "train", "validation", "dev"]:
        path = data_dir / f"{split}.jsonl"
        if path.exists():
            log.info("Loading from %s", path)
            items = []
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        items.append(json.loads(line))
            if items:
                return items

    # Try flat JSON
    for fname in ["data.json", "dataset.json", "legalbench_rag.json"]:
        path = data_dir / fname
        if path.exists():
            log.info("Loading from %s", path)
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
            if isinstance(data, dict) and "data" in data:
                return data["data"]

    return []


def _detect_field(fields: List[str], candidates: List[str]) -> str:
    """Return the first candidate that exists in fields, or None."""
    for c in candidates:
        if c in fields:
            return c
    return None
