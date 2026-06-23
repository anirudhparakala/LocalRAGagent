"""Universal BEIR adapter for all 4 BEIR datasets (SciFact, NFCorpus, FIQA, TREC-COVID).

All BEIR datasets share identical format:
- corpus.jsonl: {"_id": str, "title": str, "text": str, ...}
- queries.jsonl: {"_id": str, "text": str}
- qrels/test.tsv: query_id\tdoc_id\tscore (tab-separated, score ∈ {0, 1, 2})

Per BENCHMARK_SPEC.md CP-B05.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

from ..models import BenchmarkItem

log = logging.getLogger(__name__)


def load_beir_dataset(
    dataset_name: str,    # e.g. "beir_scifact", "beir_nfcorpus"
    data_dir: Path,       # eval/datasets/beir/{short_name}/
) -> Tuple[List[Dict], List[BenchmarkItem]]:
    """Load a BEIR dataset.

    Returns:
        documents: [{"doc_id": str, "title": str, "text": str, "canonical_url": str}]
        benchmark_items: List[BenchmarkItem] with per-item qrels in metadata["qrels"]
    """
    corpus_path = data_dir / "corpus.jsonl"
    queries_path = data_dir / "queries.jsonl"
    qrels_path = data_dir / "qrels" / "test.tsv"

    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus.jsonl not found at {corpus_path}")
    if not queries_path.exists():
        raise FileNotFoundError(f"queries.jsonl not found at {queries_path}")
    if not qrels_path.exists():
        raise FileNotFoundError(f"qrels/test.tsv not found at {qrels_path}")

    # Load corpus
    log.info("Loading corpus from %s ...", corpus_path)
    corpus: Dict[str, Dict] = {}
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                doc = json.loads(line)
                doc_id = doc["_id"]
                corpus[doc_id] = doc

    log.info("Loaded %d corpus documents", len(corpus))

    # Load queries
    log.info("Loading queries from %s ...", queries_path)
    queries: Dict[str, str] = {}
    with open(queries_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                q = json.loads(line)
                queries[q["_id"]] = q["text"]

    log.info("Loaded %d queries", len(queries))

    # Load qrels
    log.info("Loading qrels from %s ...", qrels_path)
    # qrels[query_id][doc_id] = score
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("query"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            query_id, doc_id, score = parts[0], parts[1], int(parts[2])
            qrels.setdefault(query_id, {})[doc_id] = score

    log.info("Loaded qrels for %d queries", len(qrels))

    # Build documents list for bulk_loader
    documents = []
    for doc_id, doc in corpus.items():
        canonical_url = f"beir://{dataset_name}/{doc_id}"
        documents.append({
            "doc_id": doc_id,
            "title": doc.get("title") or "",
            "text": doc.get("text") or "",
            "canonical_url": canonical_url,
        })

    # Build BenchmarkItem list — only queries present in test qrels
    # queries.jsonl contains ALL splits (train + test); we evaluate on test only
    items: List[BenchmarkItem] = []
    for query_id, query_text in queries.items():
        item_qrels = qrels.get(query_id, {})
        if not item_qrels:
            continue  # skip train-split queries that have no test relevance judgments
        gold_doc_ids = [doc_id for doc_id, score in item_qrels.items() if score >= 1]
        items.append(BenchmarkItem(
            id=f"{dataset_name}_{query_id}",
            dataset_name=dataset_name,
            query=query_text,
            category="lookup",
            expected_answer=None,
            gold_doc_ids=gold_doc_ids,
            answerable=len(gold_doc_ids) > 0,
            metadata={"qrels": item_qrels},
        ))

    log.info(
        "BEIR dataset %s: %d docs, %d items, %d with qrels",
        dataset_name, len(documents), len(items),
        sum(1 for it in items if it.answerable),
    )
    return documents, items
