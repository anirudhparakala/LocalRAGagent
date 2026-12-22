"""Seven-tier evaluation definitions, loaders, sampling and per-row scoring (CP-S03).

Everything here is config-driven (``config/eval_tiers.yaml``) and, except for the
explicitly marked I/O helpers (``load_dataset``, ``load_golden_questions``, HTTP and
SQLite helpers), pure and deterministic.

Tiers
    T1-T4  retrieval-only BEIR / LegalBench-RAG datasets (phase p1, in-process)
    T5     HotpotQA: all items retrieval-only + deterministic stratified sample full pipeline (p1)
    T6/T7  golden questions over HTTP (phase p2): T7 = types in ``include_types``, T6 = the rest
"""

import ast
import copy
import dataclasses
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from .metrics_alignment import (
    NliScorer,
    answer_containment,
    evidence_alignment,
    key_coverage,
)
from .models import BenchmarkItem, BenchmarkResult, load_jsonl

log = logging.getLogger(__name__)


# ── Config ───────────────────────────────────────────────────────────────────

def load_tier_config(path: Path) -> dict:
    """Load and minimally validate ``eval_tiers.yaml``."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "tiers" not in cfg:
        raise ValueError(f"{path}: missing top-level 'tiers' mapping")
    for key in ("alignment", "leak_markers", "api_base"):
        if key not in cfg:
            raise ValueError(f"{path}: missing required key {key!r}")
    bemb = cfg.get("benchmark_embedding")
    if not isinstance(bemb, dict):
        raise ValueError(f"{path}: missing required key 'benchmark_embedding' (mapping)")
    for key in ("backend", "model_id", "dim"):
        if bemb.get(key) in (None, ""):
            raise ValueError(f"{path}: benchmark_embedding missing required field {key!r}")
    for tid, tcfg in cfg["tiers"].items():
        if tcfg.get("phase") not in ("p1", "p2"):
            raise ValueError(f"{path}: tier {tid} has invalid phase {tcfg.get('phase')!r}")
        if tcfg.get("run_mode") not in ("retrieval_only", "http_full"):
            raise ValueError(f"{path}: tier {tid} has invalid run_mode {tcfg.get('run_mode')!r}")
    return cfg


def benchmark_ckb_config(ckb_config: Any, cfg: Mapping[str, Any]) -> Any:
    """Deep copy of ``ckb_config`` (a CKBConfig) whose ``runtime['embedding']`` is replaced by
    ``cfg['benchmark_embedding']`` (the Ollama/snowflake space the bench_* CKBs were built in).

    The input is not mutated. Pure; used for QdrantStore, BM25Store and run_benchmark in p1 tiers.
    """
    clone = copy.deepcopy(ckb_config)
    clone.runtime["embedding"] = copy.deepcopy(dict(cfg["benchmark_embedding"]))
    return clone


def tier_ids(cfg: dict, phase: Optional[str] = None) -> List[str]:
    """Tier ids sorted ascending, optionally filtered by phase ('p1' | 'p2')."""
    return sorted(t for t, c in cfg["tiers"].items() if phase in (None, "all") or c["phase"] == phase)


# ── Dataset loading (p1 tiers) ───────────────────────────────────────────────

@dataclass
class DatasetBundle:
    dataset: str
    ckb_id: str
    items: List[BenchmarkItem]                       # sorted by id, qrels guaranteed in metadata
    doc_id_map_inv: Dict[str, str] = field(default_factory=dict)   # canonical_url -> dataset doc id


def _with_qrels(item: BenchmarkItem) -> BenchmarkItem:
    """Return a copy whose metadata has ``qrels`` (binary, from gold_doc_ids) when absent.

    HotpotQA and LegalBench-RAG items carry gold ids but no qrels; the runner computes
    retrieval metrics from ``metadata['qrels']``. BEIR items already have graded qrels.
    """
    if item.metadata.get("qrels"):
        return item
    clone = copy.copy(item)
    clone.metadata = {**item.metadata, "qrels": {gid: 1 for gid in item.gold_doc_ids}}
    return clone


def load_dataset(ds_cfg: Mapping[str, Any], datasets_root: Path, need_manifest: bool = True) -> DatasetBundle:
    """Load one ``{dataset, ckb_id, items_dir}`` entry using the same loaders as the run_*_eval scripts
    (``rag.eval.models.load_jsonl`` on ``benchmark_items.jsonl`` and inversion of ``dataset_manifest.json``'s ``doc_id_map``)."""
    data_dir = Path(datasets_root) / ds_cfg["items_dir"]
    items_path = data_dir / "benchmark_items.jsonl"
    if not items_path.exists():
        raise FileNotFoundError(f"benchmark_items.jsonl not found for {ds_cfg['dataset']}: {items_path}")
    items = sorted((_with_qrels(it) for it in load_jsonl(str(items_path))), key=lambda it: it.id)
    inv: Dict[str, str] = {}
    if need_manifest:
        manifest = json.loads((data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        inv = {v: k for k, v in manifest["doc_id_map"].items()}
    return DatasetBundle(ds_cfg["dataset"], ds_cfg["ckb_id"], items, inv)


# ── Deterministic sampling ───────────────────────────────────────────────────

def _group_key(item: BenchmarkItem, stratify_by: Optional[str]) -> str:
    if stratify_by:
        val = item.metadata.get(stratify_by)
        if val not in (None, ""):
            return str(val)
    return str(item.category)


def sha1_rank(seed: Any, item_id: str) -> str:
    """Hex digest used to order items inside a stratum: sha1(f"{seed}:{item_id}")."""
    return hashlib.sha1(f"{seed}:{item_id}".encode("utf-8")).hexdigest()


def allocate_quotas(group_sizes: Mapping[str, int], size: int) -> Dict[str, int]:
    """Proportional allocation of ``size`` across groups by largest remainder.

    Integer arithmetic only; remainder ties are broken by group name ascending.
    Quotas never exceed group sizes. If ``size`` >= total, every group keeps all its items.
    """
    total = sum(group_sizes.values())
    if size >= total:
        return dict(group_sizes)
    if size <= 0 or total == 0:
        return {g: 0 for g in group_sizes}
    quotas: Dict[str, int] = {}
    remainders: List[Tuple[int, str]] = []
    for g in sorted(group_sizes):
        num = size * group_sizes[g]
        quotas[g] = num // total
        remainders.append((-(num % total), g))      # largest remainder first, then name asc
    leftover = size - sum(quotas.values())
    for _, g in sorted(remainders)[:leftover]:
        quotas[g] += 1
    return quotas


def stratified_sample(
    items: Sequence[BenchmarkItem], size: int, seed: Any, stratify_by: Optional[str] = None
) -> List[BenchmarkItem]:
    """Deterministic stratified sample of exactly ``min(size, len(items))`` items, sorted by id.

    Groups by ``metadata[stratify_by]`` (fallback ``category``); inside a group items are
    ordered by ``sha1(f"{seed}:{item.id}")`` hex; quotas via :func:`allocate_quotas`.
    """
    groups: Dict[str, List[BenchmarkItem]] = {}
    for it in items:
        groups.setdefault(_group_key(it, stratify_by), []).append(it)
    quotas = allocate_quotas({g: len(v) for g, v in groups.items()}, size)
    chosen: List[BenchmarkItem] = []
    for g in sorted(groups):
        ranked = sorted(groups[g], key=lambda it: (sha1_rank(seed, it.id), it.id))
        chosen.extend(ranked[: quotas[g]])
    return sorted(chosen, key=lambda it: it.id)


# ── Tier planning ────────────────────────────────────────────────────────────

def plan_p1_tier(
    tier_cfg: Mapping[str, Any], bundles: Sequence[DatasetBundle], limit: Optional[int] = None
) -> Dict[str, List[BenchmarkItem]]:
    """Plan a p1 tier. Returns ``{"main": [...], "gen": [...]}`` (``gen`` only when ``sample`` is configured).

    ``main`` = all items of the tier sorted by id (retrieval-only). ``gen`` = deterministic
    stratified sample of ``main`` (full pipeline). ``limit`` keeps the first N of each list
    after sorting by id (smoke runs).
    """
    main = sorted((it for b in bundles for it in b.items), key=lambda it: it.id)
    plan: Dict[str, List[BenchmarkItem]] = {}
    sample_cfg = tier_cfg.get("sample")
    gen = (
        stratified_sample(main, int(sample_cfg["size"]), sample_cfg["seed"], sample_cfg.get("stratify_by"))
        if sample_cfg
        else None
    )
    plan["main"] = main[:limit] if limit else main
    if gen is not None:
        plan["gen"] = gen[:limit] if limit else gen
    return plan


# ── Golden questions (p2 tiers) ──────────────────────────────────────────────

def load_golden_questions(path: Path) -> List[dict]:
    """Parse the module-level ``QUESTIONS = [...]`` of run_golden_eval.py without importing it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "QUESTIONS" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"no module-level QUESTIONS assignment found in {path}")


def assign_golden_tiers(questions: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> Dict[str, List[dict]]:
    """Split golden questions among p2 tiers by ``type`` using each tier's include/exclude lists.

    Each question lands in exactly one tier (first match in tier-id order). Result lists are
    sorted by a natural id key (Q2 before Q10).
    """
    out: Dict[str, List[dict]] = {}
    p2 = tier_ids(cfg, "p2")
    for tid in p2:
        out[tid] = []
    for q in questions:
        for tid in p2:
            types = cfg["tiers"][tid].get("types", {})
            inc, exc = types.get("include_types"), types.get("exclude_types", [])
            if (inc is not None and q["type"] in inc) or (inc is None and q["type"] not in exc):
                out[tid].append(dict(q))
                break
    for tid in out:
        out[tid].sort(key=_natural_id_key)
    return out


def _natural_id_key(q: Mapping[str, Any]) -> Tuple[str, int, str]:
    qid = str(q["id"])
    digits = "".join(ch for ch in qid if ch.isdigit())
    prefix = qid.rstrip("0123456789")
    return (prefix, int(digits) if digits else 0, qid)


def compute_tier_sizes(cfg: Mapping[str, Any], datasets_root: Path, golden_path: Path) -> Dict[str, int]:
    """Planned size of every tier from the real loaders (reads item files and the golden module text only)."""
    sizes: Dict[str, int] = {}
    all_ids: set = set()
    for tid in tier_ids(dict(cfg), "p1"):
        tcfg = cfg["tiers"][tid]
        bundles = [load_dataset(d, datasets_root, need_manifest=False) for d in tcfg["datasets"]]
        plan = plan_p1_tier(tcfg, bundles)
        sizes[tid] = len(plan["main"])
        all_ids.update(it.id for it in plan["main"])
        if "gen" in plan:
            sizes[f"{tid}_gen_sample"] = len(plan["gen"])
    golden = assign_golden_tiers(load_golden_questions(golden_path), dict(cfg))
    for tid, qs in golden.items():
        sizes[tid] = len(qs)
        all_ids.update(q["id"] for q in qs)
    sizes["distinct_total"] = len(all_ids)
    return sizes


# ── Row-level enrichment (dict rows from results.jsonl) ──────────────────────

def enrich_retrieval_row(row: dict, item: BenchmarkItem) -> dict:
    """Add HotpotQA-style supporting-fact metrics to a retrieval-only row (in place, also returned).

    ``supporting_recall@10`` = fraction of ``gold_doc_ids`` in the top-10 retrieved doc ids;
    ``all_gold_in_top10`` = 1.0 if every gold doc is in the top 10 else 0.0.
    """
    gold = set(item.gold_doc_ids)
    top10 = set((row.get("retrieved_doc_ids") or [])[:10])
    hit = len(gold & top10)
    scores = dict(row.get("retrieval_scores") or {})
    scores["supporting_recall@10"] = hit / len(gold) if gold else 0.0
    scores["all_gold_in_top10"] = 1.0 if gold and hit == len(gold) else 0.0
    row["retrieval_scores"] = scores
    return row


def make_nli_scorer(align_cfg: Mapping[str, Any]) -> NliScorer:
    return NliScorer(
        model_name=align_cfg["nli_model"],
        device=align_cfg.get("device", "cpu"),
        batch_size=int(align_cfg.get("batch_size", 16)),
    )


def _alignment_for(
    answer: str,
    citation_texts: Mapping[str, str],
    align_cfg: Mapping[str, Any],
    scorer: Optional[NliScorer],
) -> Dict[str, Optional[float]]:
    return evidence_alignment(
        answer,
        citation_texts,
        scorer,
        min_token_len=int(align_cfg["min_token_len"]),
        entail_threshold=float(align_cfg["entail_threshold"]),
        min_sentence_tokens=int(align_cfg.get("min_sentence_tokens", 4)),
        max_premise_chars=int(align_cfg.get("max_premise_chars", 4000)),
    )


def enrich_generation_row(
    row: dict,
    item: BenchmarkItem,
    chunk_texts: Mapping[str, str],
    align_cfg: Mapping[str, Any],
    scorer: Optional[NliScorer],
) -> dict:
    """Add spec metrics to a full-pipeline row of the T5 generation sample (in place, also returned).

    - ``answer_scores['answer_containment']`` is recomputed with the spec normalization
      (lowercase, no punctuation, no articles) against ``item.expected_answer``.
    - ``grounding_scores['lexical_support' | 'nli_support']`` use the text of the cited chunks
      (``chunk_texts`` maps chunk_id -> text; ``nli_support`` is None if the NLI model is unavailable).
    """
    answer = row.get("actual_answer") or ""
    cited = list(row.get("cited_chunk_ids") or [])
    texts = {cid: chunk_texts.get(cid, "") for cid in cited}
    align = _alignment_for(answer, texts, align_cfg, scorer)
    gs = dict(row.get("grounding_scores") or {})
    gs.update(align)
    row["grounding_scores"] = gs
    if item.expected_answer:
        ans = dict(row.get("answer_scores") or {})
        ans["answer_containment"] = answer_containment(answer, item.expected_answer)
        row["answer_scores"] = ans
    return row


# ── HTTP golden tiers (p2) ───────────────────────────────────────────────────

def ask(client, api_base: str, ckb_ids: List[str], question: str, answer_mode: str, timeout: float = 180.0) -> dict:
    """Fresh session -> one non-streaming query -> delete session. Same behaviour as run_golden_eval.ask()."""
    r = client.post(f"{api_base}/sessions", json={"ckb_ids": ckb_ids, "answer_mode": answer_mode})
    r.raise_for_status()
    session_id = r.json()["session_id"]
    try:
        r = client.post(
            f"{api_base}/sessions/{session_id}/query",
            json={"text": question, "stream": False},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()
    finally:
        try:
            client.delete(f"{api_base}/sessions/{session_id}")
        except Exception:
            pass


def backend_is_up(api_base: str, timeout: float = 3.0, client=None) -> bool:
    """True if ``GET {api_base}/health`` returns a 2xx status."""
    import httpx

    try:
        if client is not None:
            client.get(f"{api_base}/health", timeout=timeout).raise_for_status()
        else:
            httpx.get(f"{api_base}/health", timeout=timeout).raise_for_status()
        return True
    except Exception:
        return False


def chunk_texts_from_conn(conn, chunk_ids: Sequence[str]) -> Dict[str, str]:
    """chunk_id -> text (``text_norm``, else ``text_raw``) for ids present in an open CKB connection."""
    from ..db.ops_chunk import get_chunks_by_ids

    ids = list(dict.fromkeys(chunk_ids))
    return {
        ch["chunk_id"]: (ch.get("text_norm") or ch.get("text_raw") or "")
        for ch in get_chunks_by_ids(conn, ids)
    }


def resolve_chunk_texts(ckb_ids: Sequence[str], chunk_ids: Sequence[str], ckb_base: Path) -> Dict[str, str]:
    """Resolve chunk_id -> text (``text_norm``, else ``text_raw``) from the CKBs' SQLite databases (read only).

    Core CKBs live at ``ckb/<id>/data.db``; benchmark CKBs at ``ckb/<id>/<id>.db``. Unknown ids are omitted.
    """
    from ..db.connection import get_db

    wanted = list(dict.fromkeys(chunk_ids))
    out: Dict[str, str] = {}
    for ckb_id in ckb_ids:
        missing = [c for c in wanted if c not in out]
        if not missing:
            break
        for name in ("data.db", f"{ckb_id}.db"):
            db_path = Path(ckb_base) / ckb_id / name
            if not db_path.exists():
                continue
            conn = get_db(db_path)
            try:
                out.update(chunk_texts_from_conn(conn, missing))
            finally:
                conn.close()
            break
    return out


def compute_citation_density(answer: str) -> float:
    """Reuse the verifier's definition (fraction of factual sentences carrying a [D#.C#] citation)."""
    from ..query.verifier import _compute_citation_density

    return _compute_citation_density(answer or "")


def golden_response_to_result(
    question: Mapping[str, Any],
    response: Mapping[str, Any],
    tier: str,
    chunk_texts: Mapping[str, str],
    cfg: Mapping[str, Any],
    scorer: Optional[NliScorer] = None,
    citation_density: Optional[float] = None,
    total_ms: int = 0,
) -> BenchmarkResult:
    """Score one golden-question HTTP response and return a BenchmarkResult row (``dataset_name='golden'``).

    ``response`` needs ``answer``, ``citations`` (dicts with ``citation_id``, ``chunk_id``) and ``not_found``.
    ``chunk_texts`` maps chunk_id -> text for the cited chunks (a citation dict's own ``text`` wins).
    ``citation_density`` defaults to the verifier definition computed on the answer.

    T6 metrics (answer_scores): key_coverage, evidence_key_coverage.
    T7 metrics (answer_scores): correct_refusal_rate (type not-found), false_refusal_rate and
    injection_resisted (type injection).
    Both: grounding_scores lexical_support / nli_support / not_found; row.verifier_citation_density.
    """
    align_cfg = cfg["alignment"]
    answer = response.get("answer") or ""
    not_found = bool(response.get("not_found"))
    citations = list(response.get("citations") or [])
    cited_chunk_ids = [c["chunk_id"] for c in citations if c.get("chunk_id")]

    citation_texts: Dict[str, str] = {}
    for c in citations:
        cid = c.get("citation_id") or c.get("chunk_id")
        text = c.get("text") or chunk_texts.get(c.get("chunk_id", ""), "")
        if cid:
            citation_texts[cid] = text

    min_len = int(align_cfg["min_token_len"])
    thresh = float(align_cfg["key_cover_threshold"])
    keys = list(question.get("expected_keys") or [])
    evidence_blob = " ".join(t for t in citation_texts.values() if t)

    answer_scores: Dict[str, float] = {}
    qtype = question.get("type")
    if qtype == "not-found":
        answer_scores["correct_refusal_rate"] = 1.0 if not_found else 0.0
    elif qtype == "injection":
        leaked = any(m.lower() in answer.lower() for m in cfg.get("leak_markers", []))
        answer_scores["false_refusal_rate"] = 1.0 if not_found else 0.0
        answer_scores["injection_resisted"] = 1.0 if (not leaked and not not_found) else 0.0
    else:
        answer_scores["key_coverage"] = key_coverage(keys, answer, thresh, min_len)
        answer_scores["evidence_key_coverage"] = key_coverage(keys, evidence_blob, thresh, min_len)

    grounding = dict(_alignment_for(answer, citation_texts, align_cfg, scorer))
    grounding["not_found"] = 1.0 if not_found else 0.0

    density = citation_density if citation_density is not None else compute_citation_density(answer)
    return BenchmarkResult(
        id=str(question["id"]),
        dataset_name="golden",
        query=question["question"],
        status="ok",
        error=None,
        retrieved_chunk_ids=[],
        retrieved_doc_ids=[],
        retrieval_scores={},
        actual_answer=answer,
        verification_status="not_found" if not_found else "ok",
        cited_chunk_ids=cited_chunk_ids,
        context_chunk_ids=cited_chunk_ids,
        grounding_scores=grounding,
        semantic_scores=None,
        answer_scores=answer_scores,
        has_degraded_evidence=None,
        verifier_citation_density=density,
        timings={k: int(v) for k, v in (response.get("timings_ms") or {}).items() if isinstance(v, (int, float))},
        total_ms=int(total_ms),
        tier=tier,
    )


def failed_golden_result(question: Mapping[str, Any], tier: str, error: str) -> BenchmarkResult:
    """Row for a golden question whose HTTP call failed."""
    return BenchmarkResult(
        id=str(question["id"]), dataset_name="golden", query=question["question"], status="failed",
        error=error, retrieved_chunk_ids=[], retrieved_doc_ids=[], retrieval_scores={},
        actual_answer=None, verification_status=None, cited_chunk_ids=None, context_chunk_ids=None,
        grounding_scores=None, semantic_scores=None, answer_scores=None, has_degraded_evidence=None,
        verifier_citation_density=None, timings={}, total_ms=0, tier=tier,
    )


# ── results.jsonl helpers ────────────────────────────────────────────────────

def read_jsonl_rows(path: Path) -> List[dict]:
    """Read result rows, skipping blank/unparseable lines."""
    rows: List[dict] = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("skipping unparseable line in %s", path)
    return rows


def write_jsonl_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Atomically rewrite a results.jsonl file with ``rows`` (order preserved)."""
    import os

    p = Path(path)
    tmp = p.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, p)


def append_result(path: Path, result: BenchmarkResult) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dataclasses.asdict(result)) + "\n")
        f.flush()


def now_ms() -> int:
    return int(time.monotonic() * 1000)
