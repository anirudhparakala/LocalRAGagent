"""Deterministic aggregation of tiered-eval results into tiered_report.{json,md} (CP-S03).

Reads ``<run_dir>/<tier>[_<component>]/results.jsonl`` files (rows as written by
``scripts/run_tiered_eval.py``) plus the optional ``<run_dir>/run_meta.json`` and produces
a report whose content is a pure function of the inputs (apart from ``generated_at``).

Directory naming: ``T5`` -> tier T5 / component "main"; ``T5_gen`` -> tier T5 / component "gen".
A row's own ``tier`` field wins over the directory name when set.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

SCHEMA = "tiered_report_v1"

RETRIEVAL_METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr", "supporting_recall@10", "all_gold_in_top10")
ANSWER_METRICS = (
    "answer_containment", "key_coverage", "evidence_key_coverage",
    "correct_refusal_rate", "false_refusal_rate", "injection_resisted",
)
GROUNDING_METRICS = {  # row key -> report key
    "citation_validity": "citation_validity",
    "lexical_support": "lexical_support",
    "nli_support": "nli_support",
    "not_found": "not_found_rate",
}

STATIC_CAVEATS = [
    "T7 (robustness and abstention) has a very small n; its rates are indicative only.",
    "nli_support is an NLI-based proxy for answer-evidence alignment (small cross-encoder model), "
    "not a human or LLM judgment; lexical_support is a token-overlap proxy.",
    "Generation is not bit-identical across runs at temperature > 0; full-pipeline tiers (T5 sample, T6, T7) can vary slightly.",
    "Entity-graph expansion runs after reranking inside the full pipeline, so it can only influence the "
    "full-pipeline tiers (T5 generation sample, T6, T7). The retrieval-only tiers (T1-T4, T5 retrieval) do not exercise it.",
    "mrr is computed over the ranked list returned by the retrieval pipeline (reranked evidence), not an unbounded ranking.",
]


# ── Loading ──────────────────────────────────────────────────────────────────

def split_dir_name(name: str) -> Tuple[str, str]:
    """'T5' -> ('T5', 'main'); 'T5_gen' -> ('T5', 'gen')."""
    tier, _, comp = name.partition("_")
    return tier, (comp or "main")


def load_run_dir(run_dir: Path) -> Tuple[Dict[Tuple[str, str], List[dict]], dict]:
    """Return ({(tier, component): rows}, run_meta) for one run directory (rows in file order)."""
    run_dir = Path(run_dir)
    groups: Dict[Tuple[str, str], List[dict]] = {}
    for results_path in sorted(run_dir.glob("*/results.jsonl")):
        dir_tier, comp = split_dir_name(results_path.parent.name)
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    log.warning("skipping unparseable line in %s", results_path)
                    continue
                tier = row.get("tier") or dir_tier
                groups.setdefault((tier, comp), []).append(row)
    meta: dict = {}
    meta_path = run_dir / "run_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return groups, meta


# ── Metrics ──────────────────────────────────────────────────────────────────

def extract_metrics(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    """Flatten the reportable metrics of one result row. Absent metrics are omitted; null stays None."""
    out: Dict[str, Optional[float]] = {}
    rs = row.get("retrieval_scores") or {}
    for k in RETRIEVAL_METRICS:
        if k in rs:
            out[k] = rs[k]
    ans = row.get("answer_scores") or {}
    for k in ANSWER_METRICS:
        if k in ans:
            out[k] = ans[k]
    gs = row.get("grounding_scores") or {}
    for src, dst in GROUNDING_METRICS.items():
        if src in gs:
            out[dst] = gs[src]
    if row.get("verifier_citation_density") is not None:
        out["citation_density"] = row["verifier_citation_density"]
    return out


def aggregate_metrics(rows: Iterable[Mapping[str, Any]]) -> Dict[str, dict]:
    """Null-aware mean per metric over status=='ok' rows: {metric: {"mean", "n", "n_null"}} sorted by name."""
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    nulls: Dict[str, int] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        for k, v in extract_metrics(row).items():
            if v is None:
                nulls[k] = nulls.get(k, 0) + 1
                counts.setdefault(k, 0)
                sums.setdefault(k, 0.0)
            else:
                sums[k] = sums.get(k, 0.0) + float(v)
                counts[k] = counts.get(k, 0) + 1
    return {
        k: {
            "mean": round(sums[k] / counts[k], 6) if counts[k] else None,
            "n": counts[k],
            "n_null": nulls.get(k, 0),
        }
        for k in sorted(counts)
    }


# ── Report ───────────────────────────────────────────────────────────────────

def build_report(
    run_dirs: Sequence[Path],
    generated_at: Optional[str] = None,
    report_info: Optional[Mapping[str, Any]] = None,
    ablation: Optional[Tuple[Path, Path]] = None,
) -> dict:
    """Aggregate one or more run directories into the report dict (see module docstring).

    ``report_info`` (git commit, config hashes, commands...) is merged into ``report['run']`` over
    values found in the run_meta.json files. ``ablation=(off_dir, on_dir)`` adds the ablation section.
    """
    by_group: Dict[Tuple[str, str], List[dict]] = {}
    metas: List[dict] = []
    for d in run_dirs:
        groups, meta = load_run_dir(Path(d))
        for key, rows in groups.items():
            by_group.setdefault(key, []).extend(rows)
        if meta:
            metas.append(meta)

    planned: Dict[str, Dict[str, int]] = {}      # tier -> component -> planned
    names: Dict[str, str] = {}
    for m in metas:
        for tid, info in sorted((m.get("tiers") or {}).items()):
            planned.setdefault(tid, {}).update(info.get("planned", {}))
            if info.get("name"):
                names[tid] = info["name"]

    tiers_seen = sorted({t for t, _ in by_group} | set(planned))
    tiers_out: Dict[str, dict] = {}
    all_ok: set = set()
    all_failed: set = set()
    total_planned = 0

    for tid in tiers_seen:
        comps = sorted({c for t, c in by_group if t == tid} | set(planned.get(tid, {})))
        tier_rows: List[dict] = []
        ok_ids: set = set()
        seen_ids: set = set()
        comp_out: Dict[str, dict] = {}
        for comp in comps:
            rows = by_group.get((tid, comp), [])
            tier_rows.extend(rows)
            c_ok = {r["id"] for r in rows if r.get("status") == "ok"}
            c_seen = {r["id"] for r in rows}
            ok_ids |= c_ok
            seen_ids |= c_seen
            comp_out[comp] = {
                "n_planned": planned.get(tid, {}).get(comp, len(c_seen)),
                "n_ok": len(c_ok),
                "n_failed": len(c_seen - c_ok),
            }
        failed_ids = seen_ids - ok_ids
        n_planned = planned.get(tid, {}).get("main")
        if n_planned is None:
            n_planned = len(seen_ids)
        total_planned += n_planned
        all_ok |= ok_ids
        all_failed |= failed_ids
        tiers_out[tid] = {
            "name": names.get(tid, ""),
            "n_planned": n_planned,
            "n_ok": len(ok_ids),
            "n_failed": len(failed_ids),
            "n_not_run": max(0, n_planned - len(seen_ids)),
            "components": comp_out,
            "metrics": aggregate_metrics(tier_rows),
        }

    run_info: Dict[str, Any] = {}
    for m in metas:
        for k, v in m.items():
            if k == "tiers":
                continue
            if k == "commands":
                run_info.setdefault("commands", [])
                run_info["commands"].extend(c for c in v if c not in run_info["commands"])
            elif k == "models" and isinstance(v, dict):
                run_info.setdefault("models", {}).update(v)
            elif k == "config_sha256" and isinstance(v, dict):
                run_info.setdefault("config_sha256", {}).update(v)
            else:
                run_info.setdefault(k, v)
    for k, v in (report_info or {}).items():
        run_info[k] = v

    caveats = list(STATIC_CAVEATS)
    nli_nulls = sum(t["metrics"].get("nli_support", {}).get("n_null", 0) for t in tiers_out.values())
    if nli_nulls:
        caveats.append(
            f"nli_support is null for {nli_nulls} row(s) because the NLI model was unavailable; "
            "those rows are excluded from its mean (see n / n_null)."
        )
    for note in run_info.get("sample_notes", []) if isinstance(run_info.get("sample_notes"), list) else []:
        caveats.append(str(note))

    report: Dict[str, Any] = {
        "schema": SCHEMA,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": run_info,
        "totals": {
            "queries_planned": total_planned,
            "queries_evaluated": len(all_ok),
            "queries_failed": len(all_failed - all_ok),
        },
        "tiers": tiers_out,
        "caveats": caveats,
    }
    if ablation is not None:
        report["ablation"] = build_ablation(Path(ablation[0]), Path(ablation[1]))
    return report


def build_ablation(off_dir: Path, on_dir: Path, tier: str = "T6") -> dict:
    """Per-metric (on - off) deltas over the ids of ``tier`` that are ok in both run directories."""
    def _rows(d: Path) -> Dict[str, dict]:
        groups, _ = load_run_dir(d)
        out: Dict[str, dict] = {}
        for (t, _c), rows in sorted(groups.items()):
            if t != tier:
                continue
            for r in rows:
                if r.get("status") == "ok":
                    out[r["id"]] = r
        return out

    off, on = _rows(off_dir), _rows(on_dir)
    shared = sorted(set(off) & set(on))
    per_metric: Dict[str, Dict[str, float]] = {}
    acc: Dict[str, List[Tuple[float, float]]] = {}
    for i in shared:
        m_off, m_on = extract_metrics(off[i]), extract_metrics(on[i])
        for k in set(m_off) & set(m_on):
            if m_off[k] is not None and m_on[k] is not None:
                acc.setdefault(k, []).append((float(m_off[k]), float(m_on[k])))
    for k in sorted(acc):
        n = len(acc[k])
        mo = sum(a for a, _ in acc[k]) / n
        mn = sum(b for _, b in acc[k]) / n
        per_metric[k] = {"off": round(mo, 6), "on": round(mn, 6), "delta": round(mn - mo, 6), "n": n}
    return {"tier": tier, "off_dir": str(off_dir), "on_dir": str(on_dir), "n_shared": len(shared), "metrics": per_metric}


# ── Output ───────────────────────────────────────────────────────────────────

def _fmt(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the report dict as Markdown (deterministic)."""
    lines: List[str] = ["# Tiered evaluation report", ""]
    lines.append(f"Generated: {report['generated_at']}")
    run = report.get("run", {})
    if run.get("git_commit"):
        lines.append(f"Git commit: `{run['git_commit']}`")
    for name, digest in sorted((run.get("config_sha256") or {}).items()):
        lines.append(f"SHA-256 `{name}`: `{digest}`")
    for name, model in sorted((run.get("models") or {}).items()):
        lines.append(f"Model ({name}): `{model}`")
    lines.append("")
    t = report["totals"]
    lines += [
        "## Totals", "",
        f"- queries planned: {t['queries_planned']}",
        f"- queries evaluated (status ok): {t['queries_evaluated']}",
        f"- queries failed: {t['queries_failed']}", "",
    ]
    for tid, info in sorted(report["tiers"].items()):
        title = f"{tid} - {info['name']}" if info["name"] else tid
        lines += [
            f"## {title}", "",
            f"planned {info['n_planned']}, ok {info['n_ok']}, failed {info['n_failed']}, not run {info['n_not_run']}", "",
        ]
        if info["metrics"]:
            lines += ["| metric | mean | n | n_null |", "|---|---|---|---|"]
            for m, v in sorted(info["metrics"].items()):
                lines.append(f"| {m} | {_fmt(v['mean'])} | {v['n']} | {v['n_null']} |")
            lines.append("")
    ab = report.get("ablation")
    if ab:
        lines += [f"## Ablation ({ab['tier']}, {ab['n_shared']} shared queries)", "",
                  "| metric | off | on | delta | n |", "|---|---|---|---|---|"]
        for m, v in sorted(ab["metrics"].items()):
            lines.append(f"| {m} | {_fmt(v['off'])} | {_fmt(v['on'])} | {v['delta']:+.4f} | {v['n']} |")
        lines.append("")
    lines += ["## Caveats", ""] + [f"- {c}" for c in report["caveats"]]
    commands = run.get("commands") or []
    if commands:
        lines += ["", "## Commands", ""] + [f"- `{c}`" for c in commands]
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], md_path: Path, json_path: Path) -> None:
    """Write the JSON (sorted keys, indent 2) and Markdown reports."""
    for p in (md_path, json_path):
        Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(md_path).write_text(render_markdown(report), encoding="utf-8")
