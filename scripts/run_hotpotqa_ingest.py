"""Ingest HotpotQA distractor-dev supporting articles into benchmark CKB.

Usage:
    python scripts/run_hotpotqa_ingest.py

Per BENCHMARK_SPEC.md CP-B08.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml

from rag.config import CKBConfig
from rag.db.connection import get_db
from rag.db.ops_ingest_run import insert_ingest_run, update_ckb_status, upsert_ckb
from rag.db.schema import create_all_tables
from rag.eval.adapters.hotpotqa_adapter import load_hotpotqa_dataset
from rag.eval.bulk_loader import bulk_load_documents
from rag.eval.models import benchmark_item_to_jsonl_line
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger(__name__)


def main() -> None:
    with open(ROOT / "config" / "ckb_config.yaml") as f:
        ckb_config = CKBConfig.from_dict(yaml.safe_load(f))
    with open(ROOT / "config" / "eval_config.yaml") as f:
        eval_config = yaml.safe_load(f)["eval_config_v1"]

    ckb_id = eval_config["ckb_ids"]["hotpotqa"]
    data_dir = ROOT / "eval" / "datasets" / "hotpotqa"
    manifest_path = data_dir / "dataset_manifest.json"

    if manifest_path.exists():
        log.info("HotpotQA already ingested (manifest exists) — skipping")
        return

    if not (data_dir / "hotpot_dev_distractor_v1.json").exists():
        log.error("HotpotQA not downloaded — run download_benchmarks.py first")
        sys.exit(1)

    log.info("=== Ingesting HotpotQA → CKB %s ===", ckb_id)

    documents, items = load_hotpotqa_dataset(
        data_dir,
        query_cap=eval_config["hotpotqa_query_cap"],
    )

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

    doc_id_map = bulk_load_documents(
        documents=documents,
        ckb_id=ckb_id,
        dataset_name="hotpotqa",
        ckb_config=ckb_config,
        conn=conn,
        bm25_store=bm25_store,
        qdrant_store=qdrant_store,
        ingest_run_id=ingest_run_id,
    )

    # Write manifest
    manifest = {
        "dataset_name": "hotpotqa",
        "ckb_id": ckb_id,
        "corpus_size": len(documents),
        "query_count": len(items),
        "embedding_model": ckb_config.runtime.get("embedding", {}).get("model_id", ""),
        "ingest_completed_at": datetime.now(timezone.utc).isoformat(),
        "doc_id_map": doc_id_map,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    items_path = data_dir / "benchmark_items.jsonl"
    with open(items_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(benchmark_item_to_jsonl_line(item) + "\n")

    update_ckb_status(conn, ckb_id, "ready")
    conn.close()

    log.info(
        "=== HotpotQA ingest complete: %d docs, %d items ===",
        len(documents), len(items),
    )


if __name__ == "__main__":
    main()
