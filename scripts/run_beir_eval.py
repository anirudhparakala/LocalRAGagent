"""Evaluate all 4 BEIR datasets with retrieval-only mode.

Usage:
    python scripts/run_beir_eval.py
    python scripts/run_beir_eval.py --dataset scifact
    python scripts/run_beir_eval.py --run-id my_run_id

Per BENCHMARK_SPEC.md CP-B06.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml

from rag.config import CKBConfig, RAGConfig
from rag.db.connection import get_db
from rag.eval.metrics_retrieval import aggregate_retrieval_scores
from rag.eval.models import load_jsonl
from rag.eval.runner import run_benchmark
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger(__name__)

BEIR_DATASETS = ["scifact", "nfcorpus", "fiqa", "trec-covid"]
_DATASET_NAME_MAP = {
    "scifact": "beir_scifact",
    "nfcorpus": "beir_nfcorpus",
    "fiqa": "beir_fiqa",
    "trec-covid": "beir_treccovid",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BEIR retrieval evaluation")
    parser.add_argument("--dataset", type=str, choices=BEIR_DATASETS)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    # Load configs
    with open(ROOT / "config" / "ckb_config.yaml") as f:
        ckb_config = CKBConfig.from_dict(yaml.safe_load(f))
    with open(ROOT / "config" / "rag_config.yaml") as f:
        rag_config = RAGConfig.from_dict(yaml.safe_load(f))
    with open(ROOT / "config" / "eval_config.yaml") as f:
        eval_config = yaml.safe_load(f)["eval_config_v1"]

    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}_beir_baseline"
    run_dir = ROOT / "eval" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot eval_config
    import shutil
    shutil.copy(ROOT / "config" / "eval_config.yaml", run_dir / "eval_config_snapshot.yaml")

    # Normalize: accept both "scifact"/"trec-covid" and "beir_scifact"/"beir_treccovid"
    _ARG_TO_KEY = {"trec-covid": "beir_treccovid"}
    if args.dataset:
        if args.dataset in _ARG_TO_KEY:
            ds_arg = _ARG_TO_KEY[args.dataset]
        elif args.dataset.startswith("beir_"):
            ds_arg = args.dataset
        else:
            ds_arg = f"beir_{args.dataset}"
        datasets_to_run = [ds_arg]
    else:
        datasets_to_run = [
            d for d in eval_config["eval_order"] if d.startswith("beir_")
        ]

    summary = {"run_id": run_id, "datasets": {}}

    # Map dataset_key → filesystem short name (treccovid stored as trec-covid on disk)
    _DISK_NAME_MAP = {
        "beir_treccovid": "trec-covid",
    }

    for dataset_key in datasets_to_run:
        # dataset_key is like "beir_scifact"; short_name is "scifact"
        short_name = _DISK_NAME_MAP.get(dataset_key, dataset_key.replace("beir_", ""))
        dataset_name = _DATASET_NAME_MAP.get(short_name, dataset_key)

        # Find ckb_id
        ckb_id = eval_config["ckb_ids"].get(dataset_key)
        if ckb_id is None:
            log.warning("No ckb_id for %s in eval_config — skipping", dataset_key)
            continue

        data_dir = ROOT / "eval" / "datasets" / "beir" / short_name
        items_path = data_dir / "benchmark_items.jsonl"
        manifest_path = data_dir / "dataset_manifest.json"

        if not items_path.exists():
            log.warning("benchmark_items.jsonl not found for %s — run run_beir_ingest.py first", dataset_key)
            continue
        if not manifest_path.exists():
            log.warning("dataset_manifest.json not found for %s — run run_beir_ingest.py first", dataset_key)
            continue

        log.info("=== Evaluating %s (ckb=%s) ===", dataset_name, ckb_id)

        items = load_jsonl(str(items_path))
        manifest = json.loads(manifest_path.read_text())
        doc_id_map_inv = {v: k for k, v in manifest["doc_id_map"].items()}

        # Setup stores
        ckb_base = ckb_config.ckb_base_dir
        conn = get_db(ckb_base / ckb_id / f"{ckb_id}.db")
        qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
        bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)
        bm25_store.load()
        bm25_stores = {ckb_id: bm25_store}

        dataset_run_dir = run_dir / dataset_key
        dataset_run_dir.mkdir(parents=True, exist_ok=True)

        results = run_benchmark(
            items=items,
            mode="retrieval_only",
            ckb_id=ckb_id,
            ckb_config=ckb_config,
            rag_config=rag_config,
            eval_config=eval_config,
            run_dir=dataset_run_dir,
            bm25_stores=bm25_stores,
            qdrant_store=qdrant_store,
            conn=conn,
            doc_id_map_inv=doc_id_map_inv,
            ckb_base=ckb_base,
        )

        scores = aggregate_retrieval_scores(results, eval_config["retrieval_k_values"])
        failed = sum(1 for r in results if r.status == "failed")

        log.info(
            "%s: queries=%d, failed=%d, nDCG@10=%.4f, Recall@100=%.4f, MRR=%.4f",
            dataset_name,
            len(results), failed,
            scores.get("ndcg@10", 0.0),
            scores.get("recall@100", 0.0),
            scores.get("mrr", 0.0),
        )

        summary["datasets"][dataset_key] = {
            "queries_run": len(results),
            "failed": failed,
            **{k: round(v, 4) for k, v in scores.items()},
        }

        conn.close()

    # Write summary
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    log.info("Summary written to %s", summary_path)


if __name__ == "__main__":
    main()
