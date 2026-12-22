"""Benchmark evaluation runner.

Core evaluation loop with per-item safety, JSONL write, resume, and Ollama health check.

Per BENCHMARK_SPEC.md CP-B03.
"""

import dataclasses
import json
import logging
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, TYPE_CHECKING

import httpx

from ..config import CKBConfig, RAGConfig
from ..index.bm25_store import BM25Store
from ..index.qdrant_store import QdrantStore
from ..models.schemas import LastTurnAnchors, SessionState
from ..query.pipeline import answer_query
from ..query.planner import build_retrieval_plan
from ..query.reranker import rerank
from ..query.retriever import retrieve_candidates
from ..query.session import create_session
from ..query.understanding import understand_query
from .metrics_grounding import compute_grounding_scores
from .metrics_answer import compute_answer_scores
from .metrics_retrieval import compute_retrieval_scores
from .models import BenchmarkItem, BenchmarkResult

if TYPE_CHECKING:
    from .semantic_deepeval import OllamaJudge

log = logging.getLogger(__name__)


class OllamaUnreachableError(Exception):
    """Raised when Ollama is unreachable after max wait time."""
    pass


# ── Public interface ─────────────────────────────────────────────────────────

def run_benchmark(
    items: List[BenchmarkItem],
    mode: str,                    # "retrieval_only" | "full_pipeline"
    ckb_id: str,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    eval_config: dict,
    run_dir: Path,
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],   # canonical_url → dataset_doc_id
    ckb_base: Path,
    tier: str = "",                   # CP-S03: label written to every results.jsonl row
) -> List[BenchmarkResult]:
    """Run benchmark evaluation loop.

    Returns list of BenchmarkResult (both completed-now and previously-cached).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.jsonl"

    # Resume: load completed IDs
    completed_ids: set = set()
    all_results: List[BenchmarkResult] = []
    if results_path.exists():
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        row = json.loads(line)
                        completed_ids.add(row["id"])
                        all_results.append(_dict_to_result(row))
                    except Exception:
                        pass
        log.info("Resuming: %d items already completed", len(completed_ids))

    remaining_items = [it for it in items if it.id not in completed_ids]
    log.info(
        "Running %d items (mode=%s, ckb=%s, %d already done)",
        len(remaining_items), mode, ckb_id, len(completed_ids),
    )

    # Build runtime_ro once for retrieval-only mode (keep_alive override)
    runtime_ro: dict = {}
    if mode == "retrieval_only":
        runtime_ro = {
            **ckb_config.runtime,
            "embedding": {
                **ckb_config.runtime.get("embedding", {}),
                "query_keep_alive": eval_config["retrieval_only_keep_alive"],
            },
        }

    # Build judge for full-pipeline + DeepEval
    judge = None
    if mode == "full_pipeline" and eval_config.get("deepeval_enabled"):
        try:
            from .semantic_deepeval import OllamaJudge as _OllamaJudge
            ollama_host = ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434")
            judge = _OllamaJudge(
                model_id=eval_config["deepeval_judge_model"],
                host=ollama_host,
            )
        except ImportError:
            log.warning("DeepEval not installed — semantic scoring disabled")

    start_time = time.time()
    failed_count = 0
    total = len(remaining_items)

    with open(results_path, "a", encoding="utf-8") as results_file:
        for i, item in enumerate(remaining_items):
            # Ollama health check (full-pipeline only)
            if mode == "full_pipeline" and i % eval_config["ollama_health_check_interval"] == 0:
                ollama_host = ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434")
                _check_ollama_health(eval_config, ollama_host, run_dir)

            try:
                result = _run_item(
                    item=item,
                    mode=mode,
                    ckb_id=ckb_id,
                    ckb_config=ckb_config,
                    rag_config=rag_config,
                    eval_config=eval_config,
                    bm25_stores=bm25_stores,
                    qdrant_store=qdrant_store,
                    conn=conn,
                    doc_id_map_inv=doc_id_map_inv,
                    runtime_ro=runtime_ro,
                    judge=judge,
                    ckb_base=ckb_base,
                )
            except Exception as e:
                log.exception("Item %s failed: %s", item.id, e)
                result = BenchmarkResult(
                    id=item.id,
                    dataset_name=item.dataset_name,
                    query=item.query,
                    status="failed",
                    error=str(e),
                    retrieved_chunk_ids=[],
                    retrieved_doc_ids=[],
                    retrieval_scores={},
                    actual_answer=None,
                    verification_status=None,
                    cited_chunk_ids=None,
                    context_chunk_ids=None,
                    grounding_scores=None,
                    semantic_scores=None,
                    answer_scores=None,
                    has_degraded_evidence=None,
                    verifier_citation_density=None,
                    timings={},
                    total_ms=0,
                )
                failed_count += 1

            result.tier = tier
            _append_result(results_file, result)
            all_results.append(result)
            _update_progress(run_dir, i + 1, total, failed_count, start_time)

    log.info(
        "Benchmark run complete: %d total, %d failed",
        len(all_results), failed_count,
    )
    return all_results


# ── Internal helpers ─────────────────────────────────────────────────────────

def _run_item(
    item: BenchmarkItem,
    mode: str,
    ckb_id: str,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    eval_config: dict,
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],
    runtime_ro: dict,
    judge: Optional["OllamaJudge"],
    ckb_base: Path,
) -> BenchmarkResult:
    """Run a single benchmark item."""
    t0 = time.monotonic()

    if mode == "retrieval_only":
        return _run_retrieval_only(
            item, ckb_id, ckb_config, rag_config, bm25_stores, qdrant_store,
            conn, doc_id_map_inv, runtime_ro, eval_config, t0,
        )
    else:
        return _run_full_pipeline(
            item, ckb_id, ckb_config, rag_config, bm25_stores, qdrant_store,
            conn, doc_id_map_inv, eval_config, judge, ckb_base, t0,
        )


def _run_retrieval_only(
    item: BenchmarkItem,
    ckb_id: str,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],
    runtime_ro: dict,
    eval_config: dict,
    t0: float,
) -> BenchmarkResult:
    """Run retrieval-only pipeline (no Ollama generation)."""
    timings: Dict[str, int] = {}

    # Build SessionState directly (bypass create_session to avoid Ollama check)
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    session = SessionState(
        session_id=str(uuid.uuid4()),
        ckb_ids=[ckb_id],
        answer_mode="long",
        topic_stack=[],
        entity_registry=[],
        last_turn_anchors=LastTurnAnchors(
            last_cited_chunk_ids=[],
            last_cited_doc_ids=[],
            last_outline=None,
        ),
        turn_count=0,
        created_at=now,
        last_updated_at=now,
    )

    # Step 2: understand
    t_step = time.monotonic()
    qur = understand_query(item.query, session)
    timings["understand"] = int((time.monotonic() - t_step) * 1000)

    # Step 3: plan
    t_step = time.monotonic()
    plan = build_retrieval_plan(qur, session, rag_config)
    timings["plan"] = int((time.monotonic() - t_step) * 1000)

    # Step 4: retrieve (using runtime_ro — keep embed model loaded)
    t_step = time.monotonic()
    conns = {ckb_id: conn}
    candidates = retrieve_candidates(plan, bm25_stores, [qdrant_store], conns, runtime_ro)
    timings["retrieve"] = int((time.monotonic() - t_step) * 1000)

    # Step 5: rerank
    t_step = time.monotonic()
    evidence = rerank(plan, candidates, conns)
    timings["rerank"] = int((time.monotonic() - t_step) * 1000)

    # Extract chunk IDs from evidence
    retrieved_chunk_ids = [e.chunk_id for e in evidence.evidence]

    # Map chunk IDs → dataset doc IDs
    retrieved_doc_ids = _chunk_ids_to_dataset_doc_ids(retrieved_chunk_ids, conn, doc_id_map_inv)

    # Compute retrieval metrics
    item_qrels = item.metadata.get("qrels", {})
    retrieval_scores = compute_retrieval_scores(
        retrieved_doc_ids, item_qrels, eval_config["retrieval_k_values"]
    )

    total_ms = int((time.monotonic() - t0) * 1000)
    timings["total"] = total_ms

    return BenchmarkResult(
        id=item.id,
        dataset_name=item.dataset_name,
        query=item.query,
        status="ok",
        error=None,
        retrieved_chunk_ids=retrieved_chunk_ids,
        retrieved_doc_ids=retrieved_doc_ids,
        retrieval_scores=retrieval_scores,
        actual_answer=None,
        verification_status=None,
        cited_chunk_ids=None,
        context_chunk_ids=None,
        grounding_scores=None,
        semantic_scores=None,
        answer_scores=None,
        has_degraded_evidence=None,
        verifier_citation_density=None,
        timings=timings,
        total_ms=total_ms,
    )


def _run_full_pipeline(
    item: BenchmarkItem,
    ckb_id: str,
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    bm25_stores: Dict[str, BM25Store],
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],
    eval_config: dict,
    judge: Optional["OllamaJudge"],
    ckb_base: Path,
    t0: float,
) -> BenchmarkResult:
    """Run full pipeline with generation and optional DeepEval judging."""
    session = create_session(
        ckb_ids=[ckb_id],
        answer_mode=eval_config.get("answer_mode", "long"),   # CP-S03: tier override; default unchanged
        ckb_config=ckb_config.runtime,
        rag_config=rag_config,
    )

    turn = answer_query(
        item.query, session, ckb_config, rag_config,
        bm25_stores, [qdrant_store], {ckb_id: conn},
    )

    # Extract fields from TurnResult
    retrieved_chunk_ids = [e.chunk_id for e in turn.evidence.evidence]
    retrieved_doc_ids = _chunk_ids_to_dataset_doc_ids(retrieved_chunk_ids, conn, doc_id_map_inv)

    cited_chunk_ids = [e.chunk_id for e in turn.bundle.citation_index]
    context_chunk_ids = cited_chunk_ids  # both from citation_index

    actual_answer = turn.verified.final_text
    verification_status = turn.verified.status
    has_degraded_evidence = turn.verified.has_degraded_evidence
    verifier_citation_density = turn.verified.citation_density
    timings = dict(turn.step_timings_ms)
    total_ms = sum(timings.values())

    result = BenchmarkResult(
        id=item.id,
        dataset_name=item.dataset_name,
        query=item.query,
        status="ok",
        error=None,
        retrieved_chunk_ids=retrieved_chunk_ids,
        retrieved_doc_ids=retrieved_doc_ids,
        retrieval_scores={},  # full-pipeline datasets have no per-query qrels
        actual_answer=actual_answer,
        verification_status=verification_status,
        cited_chunk_ids=cited_chunk_ids,
        context_chunk_ids=context_chunk_ids,
        grounding_scores=None,
        semantic_scores=None,
        answer_scores=None,
        has_degraded_evidence=has_degraded_evidence,
        verifier_citation_density=verifier_citation_density,
        timings=timings,
        total_ms=total_ms,
    )

    # Grounding scores
    result.grounding_scores = compute_grounding_scores(result, item)

    # Answer scores (only when expected answer exists)
    if item.expected_answer:
        result.answer_scores = compute_answer_scores(actual_answer or "", item.expected_answer)

    # DeepEval judging
    if eval_config.get("deepeval_enabled") and judge is not None and actual_answer:
        try:
            from .semantic_deepeval import compute_semantic_scores
            context_texts = _load_chunk_texts(cited_chunk_ids, conn, ckb_base)
            result.semantic_scores = compute_semantic_scores(
                item.query, actual_answer, item.expected_answer,
                context_texts, judge,
            )
        except Exception as e:
            log.warning("DeepEval scoring failed for %s: %s", item.id, e)
            result.semantic_scores = {
                "answer_relevance": -1.0,
                "faithfulness": -1.0,
                "contextual_precision": -1.0,
            }

    return result


def _chunk_ids_to_dataset_doc_ids(
    chunk_ids: List[str],
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],  # canonical_url → dataset_doc_id
) -> List[str]:
    """Map chunk_ids → canonical_urls via SQLite, then → dataset doc_ids via inverted manifest."""
    if not chunk_ids:
        return []
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"""
        SELECT c.chunk_id, s.canonical_url
        FROM chunk c
        JOIN doc d ON d.doc_id = c.doc_id
        JOIN source s ON s.source_id = d.source_id
        WHERE c.chunk_id IN ({placeholders})
        """,
        chunk_ids,
    ).fetchall()
    chunk_to_url = {row["chunk_id"]: row["canonical_url"] for row in rows}
    seen: Dict[str, None] = {}
    for cid in chunk_ids:
        url = chunk_to_url.get(cid)
        if url and url in doc_id_map_inv:
            did = doc_id_map_inv[url]
            if did not in seen:
                seen[did] = None
    return list(seen.keys())


def _load_chunk_texts(
    chunk_ids: List[str],
    conn: sqlite3.Connection,
    ckb_base: Path,
) -> List[str]:
    """Return text_norm for each chunk_id in input order. Missing IDs return empty string."""
    if not chunk_ids:
        return []
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"SELECT chunk_id, text_norm, text_norm_path FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchall()
    text_map = {}
    for row in rows:
        if row["text_norm_path"]:
            text_map[row["chunk_id"]] = (ckb_base / row["text_norm_path"]).read_text(encoding="utf-8")
        else:
            text_map[row["chunk_id"]] = row["text_norm"] or ""
    return [text_map.get(cid, "") for cid in chunk_ids]


def _check_ollama_health(eval_config: dict, ollama_host: str, run_dir: Path) -> None:
    """Check Ollama liveness. Raises OllamaUnreachableError after ollama_max_wait_s."""
    timeout_s = eval_config["ollama_health_check_timeout_s"]
    max_wait_s = eval_config["ollama_max_wait_s"]

    url = f"{ollama_host}/api/tags"
    try:
        resp = httpx.get(url, timeout=timeout_s)
        if resp.status_code == 200:
            return  # healthy
    except Exception:
        pass

    # Unhealthy — exponential backoff
    log.warning("Ollama unreachable at %s — waiting ...", url)
    wait = 5
    total_waited = 0
    while total_waited < max_wait_s:
        time.sleep(wait)
        total_waited += wait
        try:
            resp = httpx.get(url, timeout=timeout_s)
            if resp.status_code == 200:
                log.info("Ollama recovered after %ds", total_waited)
                return
        except Exception:
            pass
        wait = min(wait * 2, 40)

    # Write interrupted marker
    interrupted = {
        "reason": "ollama_unreachable",
        "ollama_host": ollama_host,
        "waited_s": total_waited,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "run_interrupted.json").write_text(json.dumps(interrupted, indent=2))
    raise OllamaUnreachableError(f"Ollama unreachable after {total_waited}s at {url}")


def _append_result(results_file, result: BenchmarkResult) -> None:
    """Append result to JSONL file and flush immediately."""
    results_file.write(json.dumps(dataclasses.asdict(result)) + "\n")
    results_file.flush()


def _update_progress(
    run_dir: Path,
    completed: int,
    total: int,
    failed_count: int,
    start_time: float,
) -> None:
    """Write progress.json."""
    elapsed_s = time.time() - start_time
    if completed > 0:
        per_item_s = elapsed_s / completed
        remaining = total - completed
        estimated_remaining_s = int(per_item_s * remaining)
    else:
        estimated_remaining_s = 0

    progress = {
        "completed": completed,
        "total": total,
        "elapsed_s": int(elapsed_s),
        "estimated_remaining_s": estimated_remaining_s,
        "failed_count": failed_count,
    }
    try:
        (run_dir / "progress.json").write_text(json.dumps(progress, indent=2))
    except Exception:
        pass  # non-fatal


def _dict_to_result(row: dict) -> BenchmarkResult:
    """Reconstruct BenchmarkResult from a JSONL row dict."""
    return BenchmarkResult(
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
        tier=row.get("tier", "") or "",
    )
