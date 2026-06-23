"""Ingest all 4 BEIR datasets into their benchmark CKBs.

Usage:
    python scripts/run_beir_ingest.py
    python scripts/run_beir_ingest.py --dataset scifact   # single dataset

Per BENCHMARK_SPEC.md CP-B06.
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml

from rag.config import CKBConfig
from rag.db.connection import get_db
from rag.db.ops_ingest_run import insert_ingest_run, update_ckb_status, upsert_ckb
from rag.db.schema import create_all_tables
from rag.eval.adapters.beir_adapter import load_beir_dataset
from rag.eval.bulk_loader import bulk_load_documents
from rag.eval.models import benchmark_item_to_jsonl_line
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


def _load_configs(root: Path):
    with open(root / "config" / "ckb_config.yaml") as f:
        ckb_config = CKBConfig.from_dict(yaml.safe_load(f))
    with open(root / "config" / "eval_config.yaml") as f:
        eval_config = yaml.safe_load(f)["eval_config_v1"]
    return ckb_config, eval_config


def ingest_dataset(short_name: str, ckb_config: CKBConfig, eval_config: dict, root: Path) -> None:
    dataset_name = _DATASET_NAME_MAP.get(short_name, f"beir_{short_name}")
    ckb_id = eval_config["ckb_ids"].get(dataset_name.replace("beir_", "", 1) if "beir_" not in dataset_name else dataset_name)
    # Normalize lookup
    ckb_key = dataset_name if dataset_name in eval_config["ckb_ids"] else None
    if ckb_key is None:
        # Try prefixed variants
        for k in eval_config["ckb_ids"]:
            if k == dataset_name or k.endswith(short_name.replace("-", "")):
                ckb_key = k
                break
    if ckb_key is None:
        raise ValueError(f"Cannot find ckb_id for dataset {dataset_name} in eval_config")
    ckb_id = eval_config["ckb_ids"][ckb_key]

    data_dir = root / "eval" / "datasets" / "beir" / short_name
    if not data_dir.exists():
        log.error("Dataset not downloaded: %s — run download_benchmarks.py first", data_dir)
        return

    # Check for existing manifest (skip if already done)
    manifest_path = data_dir / "dataset_manifest.json"
    if manifest_path.exists():
        log.info("%s already ingested (manifest exists) — skipping", dataset_name)
        return

    log.info("=== Ingesting %s → CKB %s ===", dataset_name, ckb_id)

    # Load dataset
    documents, items = load_beir_dataset(dataset_name, data_dir)

    # Setup CKB
    ckb_base = ckb_config.ckb_base_dir
    db_path = ckb_base / ckb_id / f"{ckb_id}.db"
    conn = get_db(db_path)
    create_all_tables(conn)
    upsert_ckb(conn, ckb_id, ckb_id)

    qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
    qdrant_store.ensure_collection()

    bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)

    ingest_run_id = f"bench_{ckb_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    insert_ingest_run(conn, ingest_run_id, ckb_id)

    # Ingest
    doc_id_map = bulk_load_documents(
        documents=documents,
        ckb_id=ckb_id,
        dataset_name=dataset_name,
        ckb_config=ckb_config,
        conn=conn,
        bm25_store=bm25_store,
        qdrant_store=qdrant_store,
        ingest_run_id=ingest_run_id,
    )

    # Write manifest
    manifest = {
        "dataset_name": dataset_name,
        "ckb_id": ckb_id,
        "corpus_size": len(documents),
        "query_count": len(items),
        "embedding_model": ckb_config.runtime.get("embedding", {}).get("model_id", ""),
        "ingest_completed_at": datetime.now(timezone.utc).isoformat(),
        "doc_id_map": doc_id_map,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to %s", manifest_path)

    # Save benchmark items
    items_path = data_dir / "benchmark_items.jsonl"
    with open(items_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(benchmark_item_to_jsonl_line(item) + "\n")
    log.info("Benchmark items written to %s (%d items)", items_path, len(items))

    update_ckb_status(conn, ckb_id, "ready")
    conn.close()

    log.info(
        "=== %s ingest complete: %d docs, %d chunks (check SQLite) ===",
        dataset_name, len(documents), len(doc_id_map),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest BEIR datasets into benchmark CKBs")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=BEIR_DATASETS,
        help="Ingest a single dataset (default: all)",
    )
    args = parser.parse_args()

    root = ROOT
    ckb_config, eval_config = _load_configs(root)

    datasets = [args.dataset] if args.dataset else BEIR_DATASETS
    for short_name in datasets:
        try:
            ingest_dataset(short_name, ckb_config, eval_config, root)
        except Exception as e:
            log.exception("Failed to ingest %s: %s", short_name, e)


if __name__ == "__main__":
    main()
