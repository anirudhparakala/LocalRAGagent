"""Unified seven-tier evaluation runner (CP-S03).

Usage:
    python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --check-sizes
    python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --limit 5 --out eval/runs/tier_smoke
    python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --limit 5 --out eval/runs/tier_smoke
    python scripts/run_tiered_eval.py --aggregate eval/runs/tier_smoke \
        --report-md eval/runs/tier_smoke/report.md --report-json eval/runs/tier_smoke/report.json

Phases:
    p1  in-process tiers (T1-T5). The backend MUST be stopped (embedded Qdrant takes an exclusive lock).
    p2  HTTP tiers (T6, T7: golden questions). The backend MUST be running.
    all p1, then p2 (exits with instructions if the backend is not up after p1).

Output: <out>/<tier>/results.jsonl (T5 generation sample: <out>/T5_gen/results.jsonl), resumable,
plus <out>/run_meta.json and <out>/eval_tiers_snapshot.yaml.
"""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml

from rag.eval import tiers as T
from rag.eval import tier_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("run_tiered_eval")


# ── helpers ──────────────────────────────────────────────────────────────────

def _abs(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else ROOT / path


def _sha256(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
        )
        return out.stdout.strip()
    except Exception:
        return None


def _config_hashes(cfg_path: Path, cfg: dict) -> Dict[str, str]:
    hashes = {
        "eval_tiers.yaml": _sha256(cfg_path),
        "rag_config.yaml": _sha256(_abs(cfg.get("rag_config_path", "config/rag_config.yaml"))),
    }
    return {k: v for k, v in hashes.items() if v}


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _update_meta(out_dir: Path, updates: dict, tiers_info: dict, command: str) -> None:
    meta_path = out_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("created_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    meta.update({k: v for k, v in updates.items() if v is not None})
    meta.setdefault("tiers", {}).update(tiers_info)
    cmds = meta.setdefault("commands", [])
    if command not in cmds:
        cmds.append(command)
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _run_models(eval_config: dict, cfg: dict, phase: str = "p2") -> Dict[str, str]:
    # p1 queries the benchmark CKBs through cfg["benchmark_embedding"]; record the model actually used.
    if phase == "p1":
        embedding = cfg["benchmark_embedding"]["model_id"]
    else:
        embedding = eval_config.get("embedding_model", "")
    return {
        "embedding": embedding,
        "generation": eval_config.get("generation_model", ""),
        "reranker": eval_config.get("reranker_model", ""),
        "nli": cfg["alignment"]["nli_model"],
    }


# ── P1 (in-process) ──────────────────────────────────────────────────────────

def run_p1(cfg: dict, cfg_path: Path, tier_list: List[str], limit: Optional[int], out_dir: Path, command: str) -> None:
    api_base = cfg["api_base"]
    if T.backend_is_up(api_base):
        sys.exit(
            f"ERROR: backend detected at {api_base}. Phase p1 runs in-process and needs the exclusive "
            "Qdrant lock: stop the backend and rerun."
        )

    # Heavy imports only on the p1 path
    from rag.config import CKBConfig, RAGConfig
    from rag.db.connection import get_db
    from rag.eval.runner import run_benchmark
    from rag.index.bm25_store import BM25Store
    from rag.index.qdrant_store import QdrantStore

    # Benchmark CKBs live in the Ollama/snowflake vector space, not the ckb_config.yaml (nomic) default.
    ckb_config = T.benchmark_ckb_config(CKBConfig.from_dict(_load_yaml(_abs(cfg["ckb_config_path"]))), cfg)
    rag_config = RAGConfig.from_dict(_load_yaml(_abs(cfg["rag_config_path"])))
    base_eval = _load_yaml(_abs(cfg["eval_config_path"]))["eval_config_v1"]
    ckb_base = ckb_config.ckb_base_dir
    datasets_root = _abs(cfg["datasets_root"])
    align_cfg = cfg["alignment"]
    scorer = T.make_nli_scorer(align_cfg)

    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, out_dir / "eval_tiers_snapshot.yaml")

    # Plan every tier first so run_meta.json records planned counts before any work starts
    plans: Dict[str, tuple] = {}
    tiers_info: Dict[str, dict] = {}
    notes: List[str] = []
    for tid in tier_list:
        tcfg = cfg["tiers"][tid]
        bundles = [T.load_dataset(d, datasets_root) for d in tcfg["datasets"]]
        plan = T.plan_p1_tier(tcfg, bundles, limit)
        plans[tid] = (bundles, plan)
        tiers_info[tid] = {"name": tcfg["name"], "planned": {k: len(v) for k, v in plan.items()}}
        if "gen" in plan:
            strata = sorted({T._group_key(it, tcfg["sample"].get("stratify_by")) for it in plan["main"]})
            if len(strata) == 1:
                notes.append(
                    f"{tid} generation sample: stratify_by '{tcfg['sample'].get('stratify_by')}' has a single "
                    f"stratum ({strata[0]}), so the sample is a plain deterministic sha1 sample."
                )
    _update_meta(
        out_dir,
        {
            "phase": "p1",
            "git_commit": _git_commit(),
            "config_sha256": _config_hashes(cfg_path, cfg),
            "models": _run_models(base_eval, cfg, "p1"),
            "sample_notes": notes or None,
        },
        tiers_info,
        command,
    )

    for tid in tier_list:
        tcfg = cfg["tiers"][tid]
        bundles, plan = plans[tid]
        k_values = list(tcfg.get("k_values", base_eval["retrieval_k_values"]))
        for bundle in bundles:
            ids = {it.id for it in bundle.items}
            main_items = [it for it in plan["main"] if it.id in ids]
            gen_items = [it for it in plan.get("gen", []) if it.id in ids]
            if not main_items and not gen_items:
                continue
            ckb_id = bundle.ckb_id
            log.info("=== %s / %s (ckb=%s): %d retrieval items, %d generation items ===",
                     tid, bundle.dataset, ckb_id, len(main_items), len(gen_items))
            conn = get_db(ckb_base / ckb_id / f"{ckb_id}.db")
            try:
                qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
                bm25 = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)
                bm25.load()
                common = dict(
                    ckb_id=ckb_id, ckb_config=ckb_config, rag_config=rag_config,
                    bm25_stores={ckb_id: bm25}, qdrant_store=qdrant_store, conn=conn,
                    doc_id_map_inv=bundle.doc_id_map_inv, ckb_base=ckb_base, tier=tid,
                )
                if main_items:
                    run_dir = out_dir / tid
                    ev = {**base_eval, "retrieval_k_values": k_values, "deepeval_enabled": False}
                    run_benchmark(items=main_items, mode="retrieval_only", eval_config=ev, run_dir=run_dir, **common)
                    if tcfg.get("supporting_metrics"):
                        by_id = {it.id: it for it in main_items}
                        rows = T.read_jsonl_rows(run_dir / "results.jsonl")
                        for r in rows:
                            if r.get("id") in by_id and r.get("status") == "ok":
                                T.enrich_retrieval_row(r, by_id[r["id"]])
                        T.write_jsonl_rows(run_dir / "results.jsonl", rows)
                if gen_items:
                    run_dir = out_dir / f"{tid}_gen"
                    ev = {
                        **base_eval, "deepeval_enabled": False,
                        "answer_mode": tcfg.get("answer_mode", "long"),
                    }
                    run_benchmark(items=gen_items, mode="full_pipeline", eval_config=ev, run_dir=run_dir, **common)
                    by_id = {it.id: it for it in gen_items}
                    rows = T.read_jsonl_rows(run_dir / "results.jsonl")
                    for r in rows:
                        if r.get("id") in by_id and r.get("status") == "ok":
                            texts = T.chunk_texts_from_conn(conn, r.get("cited_chunk_ids") or [])
                            T.enrich_generation_row(r, by_id[r["id"]], texts, align_cfg, scorer)
                    T.write_jsonl_rows(run_dir / "results.jsonl", rows)
            finally:
                conn.close()


# ── P2 (HTTP golden) ─────────────────────────────────────────────────────────

def run_p2(cfg: dict, cfg_path: Path, tier_list: List[str], limit: Optional[int], out_dir: Path, command: str) -> None:
    import httpx

    api_base = cfg["api_base"]
    if not T.backend_is_up(api_base):
        sys.exit(
            f"ERROR: backend not reachable at {api_base} (GET /health failed). "
            "Phase p2 asks questions over HTTP: start the backend and rerun."
        )

    from rag.config import CKBConfig

    ckb_config = CKBConfig.from_dict(_load_yaml(_abs(cfg["ckb_config_path"])))
    base_eval = _load_yaml(_abs(cfg["eval_config_path"]))["eval_config_v1"]
    ckb_base = ckb_config.ckb_base_dir
    align_cfg = cfg["alignment"]
    scorer = T.make_nli_scorer(align_cfg)

    golden = T.assign_golden_tiers(T.load_golden_questions(_abs(cfg["golden_source"])), cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, out_dir / "eval_tiers_snapshot.yaml")

    selected = {tid: (golden[tid][:limit] if limit else golden[tid]) for tid in tier_list}
    _update_meta(
        out_dir,
        {
            "git_commit": _git_commit(),
            "config_sha256": _config_hashes(cfg_path, cfg),
            "models": _run_models(base_eval, cfg),
        },
        {tid: {"name": cfg["tiers"][tid]["name"], "planned": {"main": len(qs)}} for tid, qs in selected.items()},
        command,
    )

    with httpx.Client(timeout=float(cfg.get("http_timeout_s", 30.0))) as client:
        for tid in tier_list:
            tcfg = cfg["tiers"][tid]
            run_dir = out_dir / tid
            run_dir.mkdir(parents=True, exist_ok=True)
            results_path = run_dir / "results.jsonl"
            done = {r.get("id") for r in T.read_jsonl_rows(results_path)}
            todo = [q for q in selected[tid] if q["id"] not in done]
            log.info("=== %s: %d questions (%d already done) ===", tid, len(selected[tid]), len(done))
            for i, q in enumerate(todo, 1):
                t0 = time.time()
                try:
                    resp = T.ask(client, api_base, q["ckb_ids"], q["question"], tcfg.get("answer_mode", "long"),
                                 timeout=float(cfg.get("http_query_timeout_s", 180.0)))
                    cited = [c["chunk_id"] for c in resp.get("citations", []) if c.get("chunk_id")]
                    texts = T.resolve_chunk_texts(q["ckb_ids"], cited, ckb_base)
                    result = T.golden_response_to_result(
                        q, resp, tid, texts, cfg, scorer, total_ms=int((time.time() - t0) * 1000)
                    )
                except Exception as e:
                    log.exception("%s failed: %s", q["id"], e)
                    result = T.failed_golden_result(q, tid, str(e))
                T.append_result(results_path, result)
                log.info("[%d/%d] %s %s in %.1fs", i, len(todo), q["id"], result.status, time.time() - t0)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Unified seven-tier evaluation harness")
    p.add_argument("--config", default="config/eval_tiers.yaml")
    p.add_argument("--phase", choices=["p1", "p2", "all"])
    p.add_argument("--tiers", nargs="*", help="subset of tier ids, e.g. T1 T5")
    p.add_argument("--limit", type=int, default=None, help="first N items per tier (after sorting by id); smoke")
    p.add_argument("--out", help="output run directory")
    p.add_argument("--check-sizes", action="store_true", help="print planned tier sizes from the real loaders and exit")
    p.add_argument("--aggregate", nargs="+", metavar="DIR", help="aggregate run directories into a report")
    p.add_argument("--report-md")
    p.add_argument("--report-json")
    p.add_argument("--ablation-off")
    p.add_argument("--ablation-on")
    args = p.parse_args()

    cfg_path = _abs(args.config)
    cfg = T.load_tier_config(cfg_path)
    command = "python scripts/run_tiered_eval.py " + " ".join(sys.argv[1:])

    if args.check_sizes:
        sizes = T.compute_tier_sizes(cfg, _abs(cfg["datasets_root"]), _abs(cfg["golden_source"]))
        print(json.dumps(sizes, indent=2, sort_keys=True))
        bad = {t: (sizes.get(t), c["expected_n"]) for t, c in cfg["tiers"].items() if sizes.get(t) != c["expected_n"]}
        if bad:
            sys.exit(f"ERROR: tier size mismatch (got, expected): {bad}")
        return

    if args.aggregate:
        if not (args.report_md and args.report_json):
            sys.exit("ERROR: --aggregate requires --report-md and --report-json")
        ablation = None
        if args.ablation_off or args.ablation_on:
            if not (args.ablation_off and args.ablation_on):
                sys.exit("ERROR: --ablation-off and --ablation-on must be given together")
            ablation = (_abs(args.ablation_off), _abs(args.ablation_on))
        report = tier_report.build_report(
            [_abs(d) for d in args.aggregate],
            report_info={
                "report_git_commit": _git_commit(),
                "report_config_sha256": _config_hashes(cfg_path, cfg),
                "aggregate_command": command,
            },
            ablation=ablation,
        )
        tier_report.write_report(report, _abs(args.report_md), _abs(args.report_json))
        t = report["totals"]
        print(f"queries evaluated={t['queries_evaluated']} failed={t['queries_failed']} planned={t['queries_planned']}")
        print(f"wrote {args.report_md} and {args.report_json}")
        return

    if not args.phase or not args.out:
        sys.exit("ERROR: --phase and --out are required (or use --aggregate / --check-sizes)")
    out_dir = _abs(args.out)
    wanted = set(args.tiers) if args.tiers else None
    unknown = (wanted or set()) - set(cfg["tiers"])
    if unknown:
        sys.exit(f"ERROR: unknown tiers {sorted(unknown)}")

    def _select(phase: str) -> List[str]:
        return [t for t in T.tier_ids(cfg, phase) if wanted is None or t in wanted]

    if args.phase in ("p1", "all"):
        t1 = _select("p1")
        if t1:
            run_p1(cfg, cfg_path, t1, args.limit, out_dir, command)
    if args.phase in ("p2", "all"):
        t2 = _select("p2")
        if t2:
            if args.phase == "all" and not T.backend_is_up(cfg["api_base"]):
                sys.exit(
                    ("p1 finished. " if _select("p1") else "")
                    + "p2 needs the backend: start it, then run\n"
                    f"  python scripts/run_tiered_eval.py --config {args.config} --phase p2 --out {args.out}"
                )
            run_p2(cfg, cfg_path, t2, args.limit, out_dir, command)


if __name__ == "__main__":
    main()
