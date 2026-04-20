"""Evaluate HotpotQA with full pipeline + DeepEval.

Usage:
    python scripts/run_hotpotqa_eval.py
    python scripts/run_hotpotqa_eval.py --run-id my_run_id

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

from rag.config import CKBConfig, RAGConfig
from rag.db.connection import get_db
from rag.eval.metrics_answer import compute_answer_scores
from rag.eval.metrics_grounding import compute_grounding_scores
from rag.eval.models import load_jsonl
from rag.eval.runner import run_benchmark
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger(__name__)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run HotpotQA full-pipeline evaluation")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    with open(ROOT / "config" / "ckb_config.yaml") as f:
        ckb_config = CKBConfig.from_dict(yaml.safe_load(f))
    with open(ROOT / "config" / "rag_config.yaml") as f:
        rag_config = RAGConfig.from_dict(yaml.safe_load(f))
    with open(ROOT / "config" / "eval_config.yaml") as f:
        eval_config = yaml.safe_load(f)["eval_config_v1"]

    ckb_id = eval_config["ckb_ids"]["hotpotqa"]
    data_dir = ROOT / "eval" / "datasets" / "hotpotqa"
    items_path = data_dir / "benchmark_items.jsonl"
    manifest_path = data_dir / "dataset_manifest.json"

    if not items_path.exists() or not manifest_path.exists():
        log.error("HotpotQA not ingested — run run_hotpotqa_ingest.py first")
        sys.exit(1)

    run_id = args.run_id or f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}_hotpotqa"
    run_dir = ROOT / "eval" / "runs" / run_id / "hotpotqa"
    run_dir.mkdir(parents=True, exist_ok=True)

    import shutil
    shutil.copy(ROOT / "config" / "eval_config.yaml", run_dir / "eval_config_snapshot.yaml")

    items = load_jsonl(str(items_path))
    manifest = json.loads(manifest_path.read_text())
    doc_id_map_inv = {v: k for k, v in manifest["doc_id_map"].items()}

    ckb_base = ckb_config.ckb_base_dir
    conn = get_db(ckb_base / ckb_id / f"{ckb_id}.db")
    qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
    bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)
    bm25_store.load()
    bm25_stores = {ckb_id: bm25_store}

    log.info("=== Evaluating HotpotQA (%d items, ckb=%s) ===", len(items), ckb_id)

    results = run_benchmark(
        items=items,
        mode="full_pipeline",
        ckb_id=ckb_id,
        ckb_config=ckb_config,
        rag_config=rag_config,
        eval_config=eval_config,
        run_dir=run_dir,
        bm25_stores=bm25_stores,
        qdrant_store=qdrant_store,
        conn=conn,
        doc_id_map_inv=doc_id_map_inv,
        ckb_base=ckb_base,
    )

    # Aggregate
    ok_results = [r for r in results if r.status == "ok"]
    failed = len(results) - len(ok_results)

    def _mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    token_f1_vals = [r.answer_scores["token_f1"] for r in ok_results if r.answer_scores]
    em_vals = [r.answer_scores["exact_match"] for r in ok_results if r.answer_scores]
    cit_val_vals = [r.grounding_scores["citation_validity"] for r in ok_results if r.grounding_scores]
    false_ref_vals = [r.grounding_scores["false_refusal"] for r in ok_results if r.grounding_scores]
    ar_vals = [r.semantic_scores["answer_relevance"] for r in ok_results if r.semantic_scores and r.semantic_scores.get("answer_relevance", -1) >= 0]
    faith_vals = [r.semantic_scores["faithfulness"] for r in ok_results if r.semantic_scores and r.semantic_scores.get("faithfulness", -1) >= 0]

    summary = {
        "run_id": run_id,
        "dataset": "hotpotqa",
        "queries_run": len(results),
        "failed": failed,
        "token_f1": round(_mean(token_f1_vals), 4),
        "exact_match": round(_mean(em_vals), 4),
        "citation_validity": round(_mean(cit_val_vals), 4),
        "false_refusal_rate": round(_mean(false_ref_vals), 4),
        "answer_relevance": round(_mean(ar_vals), 4),
        "faithfulness": round(_mean(faith_vals), 4),
    }

    log.info("HotpotQA summary: %s", summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    conn.close()


if __name__ == "__main__":
    main()
