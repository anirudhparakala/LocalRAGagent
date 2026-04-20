"""Convert raw results.jsonl + summary.json into human-readable Markdown + JSON reports.

Per BENCHMARK_SPEC.md CP-B10.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .models import BenchmarkResult

log = logging.getLogger(__name__)


def generate_report(
    run_dir: Path,
    output_dir: Path,
) -> Tuple[Path, Path]:
    """Generate Markdown + JSON summary from a completed benchmark run.

    Args:
        run_dir: Path to eval/runs/{run_id}/
        output_dir: Path to eval/reports/

    Returns:
        (markdown_path, json_path)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name

    # Load all results.jsonl from all dataset sub-dirs
    all_results: List[BenchmarkResult] = []
    dataset_results: Dict[str, List[BenchmarkResult]] = {}

    for results_path in sorted(run_dir.rglob("results.jsonl")):
        dataset_key = results_path.parent.name
        ds_results = _load_results_jsonl(results_path)
        dataset_results[dataset_key] = ds_results
        all_results.extend(ds_results)

    # Load summary.json files
    summaries: Dict[str, dict] = {}
    for summary_path in sorted(run_dir.rglob("summary.json")):
        dataset_key = summary_path.parent.name
        try:
            summaries[dataset_key] = json.loads(summary_path.read_text())
        except Exception:
            pass

    # Load eval_config snapshot
    config_snapshot_text = ""
    for config_path in run_dir.rglob("eval_config_snapshot.yaml"):
        try:
            config_snapshot_text = config_path.read_text()
        except Exception:
            pass
        break

    # Generate report data
    report_data = _build_report_data(run_id, dataset_results, summaries, all_results)

    # Write JSON
    json_path = output_dir / f"{run_id}_summary.json"
    json_path.write_text(json.dumps(report_data, indent=2))
    log.info("JSON report written to %s", json_path)

    # Write Markdown
    md_path = output_dir / f"{run_id}.md"
    md_content = _render_markdown(run_id, report_data, config_snapshot_text, dataset_results)
    md_path.write_text(md_content, encoding="utf-8")
    log.info("Markdown report written to %s", md_path)

    return md_path, json_path


def _load_results_jsonl(path: Path) -> List[BenchmarkResult]:
    """Load BenchmarkResult objects from a results.jsonl file."""
    results = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                results.append(BenchmarkResult(
                    id=row.get("id", ""),
                    dataset_name=row.get("dataset_name", ""),
                    query=row.get("query", ""),
                    status=row.get("status", "failed"),
                    error=row.get("error"),
                    retrieved_chunk_ids=row.get("retrieved_chunk_ids", []),
                    retrieved_doc_ids=row.get("retrieved_doc_ids", []),
                    retrieval_scores=row.get("retrieval_scores", {}),
                    actual_answer=row.get("actual_answer"),
                    verification_status=row.get("verification_status"),
                    cited_chunk_ids=row.get("cited_chunk_ids"),
                    context_chunk_ids=row.get("context_chunk_ids"),
                    grounding_scores=row.get("grounding_scores"),
                    semantic_scores=row.get("semantic_scores"),
                    answer_scores=row.get("answer_scores"),
                    has_degraded_evidence=row.get("has_degraded_evidence"),
                    verifier_citation_density=row.get("verifier_citation_density"),
                    timings=row.get("timings", {}),
                    total_ms=row.get("total_ms", 0),
                ))
            except Exception as e:
                log.warning("Failed to parse result line: %s", e)
    return results


def _build_report_data(
    run_id: str,
    dataset_results: Dict[str, List[BenchmarkResult]],
    summaries: Dict[str, dict],
    all_results: List[BenchmarkResult],
) -> dict:
    """Build the full report data dict."""
    beir_datasets = [k for k in dataset_results if k.startswith("beir_")]
    full_pipeline_datasets = [k for k in dataset_results if not k.startswith("beir_")]

    # Retrieval summary (BEIR datasets)
    retrieval_table = {}
    for ds_key in beir_datasets:
        ds_results = dataset_results[ds_key]
        ok = [r for r in ds_results if r.status == "ok" and r.retrieval_scores]
        if not ok:
            continue

        def _mean(key):
            vals = [r.retrieval_scores.get(key, 0.0) for r in ok]
            return round(sum(vals) / len(vals), 4) if vals else 0.0

        retrieval_table[ds_key] = {
            "queries": len(ds_results),
            "failed": sum(1 for r in ds_results if r.status == "failed"),
            "ndcg@10": _mean("ndcg@10"),
            "recall@100": _mean("recall@100"),
            "recall@10": _mean("recall@10"),
            "mrr": _mean("mrr"),
        }

    # Full-pipeline summary (HotpotQA, LegalBench-RAG)
    pipeline_table = {}
    for ds_key in full_pipeline_datasets:
        ds_results = dataset_results[ds_key]
        ok = [r for r in ds_results if r.status == "ok"]
        if not ok:
            continue

        def _mean_score(attr, sub_key):
            vals = [
                getattr(r, attr).get(sub_key, -1.0)
                for r in ok
                if getattr(r, attr) is not None
            ]
            valid = [v for v in vals if v >= 0]
            return round(sum(valid) / len(valid), 4) if valid else None

        pipeline_table[ds_key] = {
            "queries": len(ds_results),
            "failed": sum(1 for r in ds_results if r.status == "failed"),
            "exact_match": _mean_score("answer_scores", "exact_match"),
            "token_f1": _mean_score("answer_scores", "token_f1"),
            "answer_containment": _mean_score("answer_scores", "answer_containment"),
            "citation_validity": _mean_score("grounding_scores", "citation_validity"),
            "false_refusal_rate": _mean_score("grounding_scores", "false_refusal"),
            "answer_relevance": _mean_score("semantic_scores", "answer_relevance"),
            "faithfulness": _mean_score("semantic_scores", "faithfulness"),
        }

    # Failure analysis
    failure_analysis: Dict[str, dict] = {}
    for ds_key, ds_results in dataset_results.items():
        buckets = {
            "retrieval_miss": 0,
            "false_refusal": 0,
            "invalid_citation": 0,
            "judge_failure": 0,
            "pipeline_error": 0,
        }
        for r in ds_results:
            if r.status == "failed":
                buckets["pipeline_error"] += 1
            if r.retrieval_scores and r.retrieval_scores.get("recall@10", 1.0) == 0.0:
                buckets["retrieval_miss"] += 1
            if r.grounding_scores:
                if r.grounding_scores.get("false_refusal", 0.0) == 1.0:
                    buckets["false_refusal"] += 1
                if r.grounding_scores.get("citation_validity", 1.0) < 0.5:
                    buckets["invalid_citation"] += 1
            if r.semantic_scores and any(v == -1 for v in r.semantic_scores.values()):
                buckets["judge_failure"] += 1
        failure_analysis[ds_key] = buckets

    # Per-category breakdown
    category_breakdown: Dict[str, dict] = {}
    for r in all_results:
        cat = getattr(r, "category", None)
        if cat is None:
            # Infer category from dataset
            if r.dataset_name.startswith("beir_"):
                cat = "lookup"
            elif r.dataset_name == "hotpotqa":
                cat = "multi_hop"
            elif r.dataset_name == "legalbench_rag":
                cat = "legal"
            else:
                cat = "other"
        if cat not in category_breakdown:
            category_breakdown[cat] = {"total": 0, "ok": 0, "failed": 0}
        category_breakdown[cat]["total"] += 1
        if r.status == "ok":
            category_breakdown[cat]["ok"] += 1
        else:
            category_breakdown[cat]["failed"] += 1

    total_queries = len(all_results)
    total_failed = sum(1 for r in all_results if r.status == "failed")
    total_ms = sum(r.total_ms for r in all_results)

    return {
        "run_id": run_id,
        "total_queries": total_queries,
        "total_failed": total_failed,
        "total_time_s": round(total_ms / 1000, 1),
        "retrieval_summary": retrieval_table,
        "pipeline_summary": pipeline_table,
        "failure_analysis": failure_analysis,
        "category_breakdown": category_breakdown,
    }


def _render_markdown(
    run_id: str,
    data: dict,
    config_snapshot: str,
    dataset_results: Dict[str, List[BenchmarkResult]],
) -> str:
    lines = []

    # 1. Run metadata
    lines.append(f"# Benchmark Report — {run_id}\n")
    lines.append(f"- **Total queries**: {data['total_queries']}")
    lines.append(f"- **Failed**: {data['total_failed']}")
    lines.append(f"- **Total time**: {data['total_time_s']}s")
    lines.append("")

    # 2. Retrieval summary table
    if data["retrieval_summary"]:
        lines.append("## Retrieval Summary (BEIR)\n")
        lines.append("| Dataset | Queries | nDCG@10 | Recall@10 | Recall@100 | MRR |")
        lines.append("|---------|---------|---------|-----------|------------|-----|")
        for ds_key, row in sorted(data["retrieval_summary"].items()):
            lines.append(
                f"| {ds_key} | {row['queries']} | {row['ndcg@10']:.4f} | "
                f"{row['recall@10']:.4f} | {row['recall@100']:.4f} | {row['mrr']:.4f} |"
            )
        lines.append("")

    # 3. Full-pipeline summary table
    if data["pipeline_summary"]:
        lines.append("## Full-Pipeline Summary\n")
        lines.append("| Dataset | Queries | EM | Token-F1 | Containment | Cit. Validity | False Refusal | Ans. Relevance | Faithfulness |")
        lines.append("|---------|---------|----|---------|--------------|-----------|----|---|---|")
        for ds_key, row in sorted(data["pipeline_summary"].items()):
            def _fmt(v):
                return f"{v:.4f}" if isinstance(v, float) else "N/A"
            lines.append(
                f"| {ds_key} | {row['queries']} | {_fmt(row['exact_match'])} | "
                f"{_fmt(row['token_f1'])} | {_fmt(row['answer_containment'])} | "
                f"{_fmt(row['citation_validity'])} | "
                f"{_fmt(row['false_refusal_rate'])} | {_fmt(row['answer_relevance'])} | "
                f"{_fmt(row['faithfulness'])} |"
            )
        lines.append("")

    # 4. Failure analysis
    lines.append("## Failure Analysis\n")
    lines.append("| Dataset | Pipeline Error | Retrieval Miss | False Refusal | Invalid Citation | Judge Failure |")
    lines.append("|---------|---------------|----------------|---------------|-----------------|--------------|")
    for ds_key, buckets in sorted(data["failure_analysis"].items()):
        lines.append(
            f"| {ds_key} | {buckets['pipeline_error']} | {buckets['retrieval_miss']} | "
            f"{buckets['false_refusal']} | {buckets['invalid_citation']} | {buckets['judge_failure']} |"
        )
    lines.append("")

    # 5. Per-category breakdown
    lines.append("## Per-Category Breakdown\n")
    lines.append("| Category | Total | OK | Failed |")
    lines.append("|----------|-------|----|--------|")
    for cat, row in sorted(data["category_breakdown"].items()):
        lines.append(f"| {cat} | {row['total']} | {row['ok']} | {row['failed']} |")
    lines.append("")

    # 6. Config snapshot
    if config_snapshot:
        lines.append("## Config Snapshot\n")
        lines.append("<details><summary>eval_config.yaml</summary>\n")
        lines.append("```yaml")
        lines.append(config_snapshot.strip())
        lines.append("```")
        lines.append("</details>")
        lines.append("")

    return "\n".join(lines)
