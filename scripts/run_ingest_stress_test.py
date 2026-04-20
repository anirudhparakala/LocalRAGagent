"""Ingest stress test — diverse PDFs and URLs across two CKBs.

Creates two persistent CKBs:
  stress_legal   — government/legal PDFs + legal web pages
  stress_science — AI/scientific PDFs + science/tech web pages

Then runs a retrieval sanity check (2 queries per CKB) to confirm
ingested content is actually findable.

Usage:
    python scripts/run_ingest_stress_test.py
    python scripts/run_ingest_stress_test.py --skip-retrieval
    python scripts/run_ingest_stress_test.py --ckb legal     # one CKB only
    python scripts/run_ingest_stress_test.py --ckb science
"""

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import yaml

from rag.config import CKBConfig, RAGConfig
from rag.db.connection import get_db
from rag.db.ops_chunk import bulk_insert_chunks
from rag.db.ops_doc import insert_doc
from rag.db.ops_edge import bulk_insert_edges
from rag.db.ops_ingest_run import insert_ingest_run, update_ingest_run, upsert_ckb
from rag.db.ops_metrics import insert_metrics_source
from rag.db.ops_source import insert_source, update_source_status
from rag.db.schema import create_all_tables
from rag.index.bm25_store import BM25Store
from rag.index.embedder import embed_chunks
from rag.index.metadata_denorm import denormalize_metadata
from rag.index.qdrant_store import QdrantStore
from rag.ingest.boilerplate import suppress_boilerplate
from rag.ingest.chunker import chunk_document
from rag.ingest.chunk_validator import validate_chunks
from rag.ingest.context_prefix import inject_context_prefixes
from rag.ingest.dedup import deduplicate_chunks
from rag.ingest.doc_type import detect_doc_type
from rag.ingest.fetcher import check_playwright_available
from rag.ingest.graph_builder import build_graph
from rag.ingest.normalize import normalize_text
from rag.ingest.orchestrator import run_ingest
from rag.ingest.parse_pdf import check_grobid_available
from rag.ingest.quality import evaluate_quality
from rag.ingest.rescue_pdf import pdf_rescue_ladder
from rag.models.ids import generate_doc_id, generate_ingest_run_id, generate_source_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Test source definitions
# ---------------------------------------------------------------------------

# Each entry: (label, path_or_url, expected_type)
#   expected_type: "pdf_local" | "html" | "pdf_url"

LEGAL_SOURCES = [
    # --- Local PDFs (bypass URL fetcher) ---
    ("gov-sunshine-manual",    ROOT / "pdfs" / "government-in-the-sunshine-manual.pdf",  "pdf_local"),
    ("law-enforcement-guide",  ROOT / "pdfs" / "law-enforcement-guide.pdf",               "pdf_local"),
    # --- URLs: stable, well-structured ---
    ("wikipedia-foia",         "https://en.wikipedia.org/wiki/Freedom_of_Information_Act_(United_States)", "html"),
    ("cornell-constitution",   "https://www.law.cornell.edu/constitution/constitution.overview.html",      "html"),
    # --- URL: government site, verbose + boilerplate ---
    ("federal-register-ai",    "https://www.federalregister.gov/documents/2024/01/09/2023-28232/artificial-intelligence-and-civil-rights", "html"),
]

SCIENCE_SOURCES = [
    # --- Local PDFs ---
    ("ai-now-report",   ROOT / "pdfs" / "Informe-AI-Now.pdf",  "pdf_local"),
    ("scientific-paper", ROOT / "pdfs" / "scientific.pdf",      "pdf_local"),
    # --- URLs: stable, structured HTML ---
    ("arxiv-attention-abstract", "https://arxiv.org/abs/1706.03762",                        "html"),
    ("wikipedia-llm",            "https://en.wikipedia.org/wiki/Large_language_model",      "html"),
    # --- URL: PDF served directly (tests PDF-via-URL path) ---
    ("arxiv-attention-pdf",      "https://arxiv.org/pdf/1706.03762",                        "pdf_url"),
    # --- URL: Python docs (SPA-ish, tests rendering path) ---
    ("python-asyncio-docs",      "https://docs.python.org/3/library/asyncio.html",          "html"),
]

# ---------------------------------------------------------------------------
# Retrieval sanity checks — 2 queries per CKB with expected keywords
# ---------------------------------------------------------------------------

LEGAL_QUERIES = [
    (
        "What are the main exemptions from public disclosure under the Freedom of Information Act?",
        ["exemption", "disclosure", "national security", "privacy", "agency"],
    ),
    (
        "What does the Government in the Sunshine Act require regarding agency meetings?",
        ["meeting", "public", "open", "agency", "notice"],
    ),
]

SCIENCE_QUERIES = [
    (
        "How does the attention mechanism work in transformer neural networks?",
        ["attention", "query", "key", "value", "transformer", "weight"],
    ),
    (
        "What are the main concerns about AI systems raised in recent AI policy reports?",
        ["bias", "accountability", "surveillance", "workers", "civil rights", "algorithmic"],
    ),
]

CKB_DEFINITIONS = {
    "legal":   ("stress_legal",   "Stress Test — Legal & Government",   LEGAL_SOURCES,   LEGAL_QUERIES),
    "science": ("stress_science", "Stress Test — Science & AI Research", SCIENCE_SOURCES, SCIENCE_QUERIES),
}


# ---------------------------------------------------------------------------
# Local PDF ingestion (replicates pipeline.process_source stages 2b–15)
# ---------------------------------------------------------------------------

def _ingest_local_pdf(
    pdf_path: Path,
    label: str,
    ckb_id: str,
    ingest_run_id: str,
    config: CKBConfig,
    conn,
    qdrant_store: QdrantStore,
    grobid_available: bool,
    lexnlp_available: bool,
) -> dict:
    """Process a local PDF file through the full ingest pipeline.

    Mirrors pipeline.process_source() from Stage 2b onwards, skipping the
    URL fetcher.  Inserts source/doc rows with a synthetic canonical_url so
    IDs are stable across reruns of the same file.

    Returns a result dict: {label, status, quality_tier, chunk_count, timings, error}.
    """
    pipeline_start = time.time()
    timings = {}

    canonical_url = f"local://{pdf_path.name}"

    try:
        raw_bytes = pdf_path.read_bytes()
    except OSError as e:
        return {"label": label, "status": "failed", "quality_tier": None,
                "chunk_count": 0, "timings": {}, "error": f"file_read_error: {e}"}

    # Skip if already ingested in a previous run (same canonical_url)
    existing = conn.execute(
        "SELECT source_id, status FROM source WHERE canonical_url = ? AND ckb_id = ?",
        (canonical_url, ckb_id),
    ).fetchone()
    if existing and existing["status"] == "done":
        chunk_count = conn.execute(
            "SELECT COUNT(*) FROM chunk c JOIN doc d ON d.doc_id = c.doc_id "
            "WHERE d.source_id = ? AND d.active = 1",
            (existing["source_id"],),
        ).fetchone()[0]
        log.info("[%s] already ingested (%d chunks) — skipping", label, chunk_count)
        return {"label": label, "status": "skipped", "quality_tier": "OK",
                "chunk_count": chunk_count, "timings": {}, "error": None,
                "parser_used": "cached"}

    # Insert source row (synthetic local domain)
    source_id = insert_source(
        conn, ckb_id=ckb_id, ingest_run_id=ingest_run_id,
        url_original=str(pdf_path), canonical_url=canonical_url,
        domain="local", status="pending",
    )
    doc_id = generate_doc_id(source_id, version=1)

    try:
        # Stage 2b: PDF rescue ladder
        update_source_status(conn, source_id, "parsing")
        parse_start = time.time()
        rescue_result = pdf_rescue_ladder(
            raw_bytes, source_id, ckb_id, config,
            grobid_available=grobid_available, elapsed_time=0,
        )
        timings["parse_time_ms"] = int((time.time() - parse_start) * 1000)

        if not rescue_result.viable:
            update_source_status(conn, source_id, "failed", error_reason="viability_failed")
            insert_metrics_source(conn, source_id, ingest_run_id, timings,
                                  0, 0, "FAILED", 0.0, "viability_failed")
            return {"label": label, "status": "failed", "quality_tier": "FAILED",
                    "chunk_count": 0, "timings": timings, "error": "viability_failed"}

        # Stage 3: Normalize
        norm_start = time.time()
        text_raw, text_norm = normalize_text(rescue_result.elements, doc_id, ckb_id, config)
        timings["normalize_time_ms"] = int((time.time() - norm_start) * 1000)

        # Stage 4: Quality eval
        update_source_status(conn, source_id, "quality_eval")
        q_start = time.time()
        quality_result = evaluate_quality(
            text_raw, text_norm, rescue_result.elements,
            rescue_result.parser_used, config,
        )
        timings["quality_time_ms"] = int((time.time() - q_start) * 1000)
        quality_tier = quality_result.tier
        quality_score = quality_result.score

        if quality_tier == "FAILED":
            update_source_status(conn, source_id, "failed", error_reason="viability_failed")
            timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
            insert_metrics_source(conn, source_id, ingest_run_id, timings,
                                  0, len(text_raw), quality_tier, quality_score, "viability_failed")
            return {"label": label, "status": "failed", "quality_tier": quality_tier,
                    "chunk_count": 0, "timings": timings, "error": "quality_FAILED"}

        # Stage 5: Doc type + title
        doc_type = detect_doc_type(rescue_result.elements, text_norm, rescue_result.parser_used)
        title = next(
            (e.text.strip() for e in rescue_result.elements if e.element_type == "Title"),
            pdf_path.stem,
        )

        # Stage 6: Insert doc
        insert_doc(
            conn=conn, doc_id=doc_id, source_id=source_id, ckb_id=ckb_id,
            version=1, active=True, title=title, author=None,
            published_at=None, date_confidence=None, language="en",
            doc_type=doc_type, parser_used=rescue_result.parser_used,
            ocr_used=False, ocr_engine=None, ocr_pages_processed=None,
            quality_tier=quality_tier, quality_score=quality_score,
            quality_signals=quality_result.signals,
        )

        # Stage 7: Chunk
        update_source_status(conn, source_id, "chunking")
        chunk_start = time.time()
        chunks = chunk_document(
            elements=rescue_result.elements,
            doc_id=doc_id, ckb_id=ckb_id, config=config,
            doc_type=doc_type, url_final=canonical_url, title=title,
            table_structures=rescue_result.table_structures or None,
        )
        timings["chunk_time_ms"] = int((time.time() - chunk_start) * 1000)

        # Stage 8: Validate + dedup
        update_source_status(conn, source_id, "validating")
        repaired_chunks, _ = validate_chunks(chunks, config)
        dedup_start = time.time()
        deduplicate_chunks(repaired_chunks, config.runtime)
        timings["dedup_time_ms"] = int((time.time() - dedup_start) * 1000)

        # Stage 9: Insert chunks to SQLite
        inline_max = config.runtime.get("chunk_storage", {}).get("inline_max_chars", 10000)
        storage_base = config.ckb_base_dir / ckb_id / "chunks"
        storage_base.mkdir(parents=True, exist_ok=True)
        chunk_count = bulk_insert_chunks(conn, repaired_chunks, inline_max, storage_base)

        # Stage 9.5: Boilerplate
        update_source_status(conn, source_id, "boilerplate")
        bp_start = time.time()
        suppress_boilerplate(conn, repaired_chunks, "local", config.runtime)
        timings["boilerplate_time_ms"] = int((time.time() - bp_start) * 1000)

        # Stage 10: Denormalize + context prefix
        repaired_chunks = denormalize_metadata(conn, repaired_chunks)
        inject_context_prefixes(repaired_chunks, title, doc_type, config.runtime)

        # Stage 11: Embed
        update_source_status(conn, source_id, "indexing")
        embed_start = time.time()
        chunks_with_vectors = embed_chunks(repaired_chunks, config.runtime)
        timings["embed_time_ms"] = int((time.time() - embed_start) * 1000)

        # Stage 12: Qdrant upsert
        qdrant_start = time.time()
        qdrant_store.upsert(chunks_with_vectors)
        timings["qdrant_time_ms"] = int((time.time() - qdrant_start) * 1000)

        # Stage 12.5: Graph edges
        graph_start = time.time()
        try:
            edges = build_graph(
                repaired_chunks, config,
                grobid_available=grobid_available,
                lexnlp_available=lexnlp_available,
            )
            bulk_insert_edges(conn, edges)
        except Exception as e:
            log.warning("Graph build failed for %s (non-fatal): %s", pdf_path.name, e)
        timings["graph_time_ms"] = int((time.time() - graph_start) * 1000)

        # Stage 13-14: Done + metrics
        update_source_status(conn, source_id, "done")
        timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
        insert_metrics_source(
            conn, source_id, ingest_run_id, timings,
            chunk_count, len(text_raw), quality_tier, quality_score, None,
        )

        final_status = "done" if quality_tier == "OK" else "degraded"
        log.info(
            "[%s] %s → status=%s tier=%s parser=%s chunks=%d time=%dms",
            label, pdf_path.name, final_status, quality_tier,
            rescue_result.parser_used, chunk_count, timings["total_time_ms"],
        )
        return {
            "label": label, "status": final_status, "quality_tier": quality_tier,
            "chunk_count": chunk_count, "timings": timings, "error": None,
            "parser_used": rescue_result.parser_used,
        }

    except Exception as e:
        log.error("Unexpected error ingesting %s: %s", pdf_path.name, e, exc_info=True)
        timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
        update_source_status(conn, source_id, "failed", error_reason="pipeline_error")
        insert_metrics_source(conn, source_id, ingest_run_id, timings,
                              0, 0, None, None, "pipeline_error")
        return {"label": label, "status": "failed", "quality_tier": None,
                "chunk_count": 0, "timings": timings, "error": str(e)}


# ---------------------------------------------------------------------------
# Metrics query helpers
# ---------------------------------------------------------------------------

def _query_metrics(conn, ckb_id: str) -> List[dict]:
    """Read per-source ingest metrics from SQLite.

    Uses latest metrics_source row per source (MAX rowid) to avoid duplicates
    when a source was re-ingested across multiple runs.
    """
    rows = conn.execute("""
        SELECT
            s.url_original,
            s.status                          AS src_status,
            s.error_reason,
            d.parser_used,
            d.doc_type,
            d.quality_tier,
            COALESCE(m.chunk_count, 0)        AS chunks,
            COALESCE(m.extracted_chars, 0)    AS chars,
            COALESCE(m.fetch_time_ms, 0)      AS fetch_ms,
            COALESCE(m.parse_time_ms, 0)      AS parse_ms,
            COALESCE(m.embed_time_ms, 0)      AS embed_ms,
            COALESCE(m.graph_time_ms, 0)      AS graph_ms,
            COALESCE(m.total_time_ms, 0)      AS total_ms,
            COALESCE(m.failure_reason, s.error_reason) AS failure
        FROM source s
        LEFT JOIN doc d ON d.source_id = s.source_id AND d.active = 1
        LEFT JOIN (
            SELECT source_id, chunk_count, extracted_chars,
                   fetch_time_ms, parse_time_ms, embed_time_ms,
                   graph_time_ms, total_time_ms, failure_reason
            FROM metrics_source
            WHERE rowid IN (
                SELECT MAX(rowid) FROM metrics_source GROUP BY source_id
            )
        ) m ON m.source_id = s.source_id
        WHERE s.ckb_id = ?
        GROUP BY s.source_id
        ORDER BY COALESCE(m.total_time_ms, 0) DESC
    """, (ckb_id,)).fetchall()
    return [dict(r) for r in rows]


def _query_edge_counts(conn, ckb_id: str) -> dict:
    """Return edge type counts for a CKB."""
    rows = conn.execute("""
        SELECT e.edge_type, COUNT(*) AS cnt
        FROM edge e
        JOIN chunk c ON c.chunk_id = e.from_chunk_id
        WHERE c.ckb_id = ?
        GROUP BY e.edge_type
    """, (ckb_id,)).fetchall()
    return {r["edge_type"]: r["cnt"] for r in rows}


# ---------------------------------------------------------------------------
# Metrics report printer
# ---------------------------------------------------------------------------

_STATUS_ICON = {"done": "+", "degraded": "~", "failed": "X", "skipped": "-"}


def _print_metrics_report(ckb_id: str, ckb_name: str, metrics: List[dict], edge_counts: dict) -> None:
    """Print a formatted ingest metrics table to stdout."""
    ok = sum(1 for r in metrics if r["src_status"] == "done")
    deg = sum(1 for r in metrics if r["src_status"] == "degraded")
    fail = sum(1 for r in metrics if r["src_status"] == "failed")
    total_chunks = sum(r["chunks"] for r in metrics)

    print(f"\n{'='*80}")
    print(f"  CKB: {ckb_name}  ({ckb_id})")
    print(f"  Sources: {ok} ok  {deg} degraded  {fail} failed  |  Total chunks: {total_chunks}")
    print(f"{'='*80}")

    col_url    = 38
    col_status = 10
    col_tier   = 8
    col_parser = 14
    col_chunks = 7
    col_time   = 9
    col_fail   = 20

    header = (
        f"{'Source':<{col_url}} {'Status':<{col_status}} {'Tier':<{col_tier}}"
        f" {'Parser':<{col_parser}} {'Chunks':>{col_chunks}} {'Time(s)':>{col_time}}"
        f"  Failure"
    )
    print(header)
    print("-" * 80)

    for r in metrics:
        url = r["url_original"] or ""
        # Shorten URL for display
        display = url.replace("https://", "").replace("http://", "").replace("local://", "local:")
        if len(display) > col_url - 1:
            display = display[:col_url - 4] + "..."

        icon = _STATUS_ICON.get(r["src_status"], "?")
        status_str = f"{icon} {r['src_status'] or '?'}"
        tier = r["quality_tier"] or "-"
        parser = (r["parser_used"] or "-")[:col_parser]
        chunks = r["chunks"]
        total_s = r["total_ms"] / 1000
        failure = (r["failure"] or "")[:col_fail]

        print(
            f"{display:<{col_url}} {status_str:<{col_status}} {tier:<{col_tier}}"
            f" {parser:<{col_parser}} {chunks:>{col_chunks}} {total_s:>{col_time}.1f}s"
            f"  {failure}"
        )

    if edge_counts:
        print()
        edge_parts = "  ".join(f"{k}: {v}" for k, v in sorted(edge_counts.items()))
        print(f"  Graph edges — {edge_parts}")

    print()


# ---------------------------------------------------------------------------
# Retrieval check
# ---------------------------------------------------------------------------

def _run_retrieval_check(
    ckb_id: str,
    ckb_name: str,
    queries: List[tuple],
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
) -> None:
    """Run retrieval queries and print top results. No generation — retrieval only."""
    from datetime import datetime, timezone
    from rag.query.planner import build_retrieval_plan
    from rag.query.retriever import retrieve_candidates
    from rag.query.reranker import rerank
    from rag.query.understanding import understand_query
    from rag.models.schemas import SessionState, LastTurnAnchors

    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    bm25 = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
    try:
        bm25.load()
    except Exception as e:
        log.warning("BM25 load failed for %s: %s — dense-only", ckb_id, e)

    qdrant = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)

    print(f"\n{'='*80}")
    print(f"  Retrieval check — {ckb_name}")
    print(f"{'='*80}")

    for query_text, expected_keywords in queries:
        print(f"\n  Q: {query_text}")
        try:
            # Minimal session state for single-turn retrieval
            now = datetime.now(timezone.utc).isoformat()
            session = SessionState(
                session_id="stress-check",
                ckb_ids=[ckb_id],
                answer_mode="short",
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

            qur = understand_query(query_text, session)
            plan = build_retrieval_plan(qur, session, rag_config)
            candidates = retrieve_candidates(
                plan, {ckb_id: bm25}, qdrant, conn, ckb_config.runtime,
            )
            reranked = rerank(plan, candidates, conn)

            # Show top 3 chunks
            top = reranked.evidence[:3]
            if not top:
                print("    ✗ No results returned")
                continue

            # Check keyword coverage
            all_text = " ".join(e.chunk_id for e in top).lower()  # just IDs for now
            # Fetch actual text from DB
            chunk_ids = [e.chunk_id for e in top]
            rows = conn.execute(
                f"SELECT chunk_id, text_raw FROM chunk WHERE chunk_id IN ({','.join('?'*len(chunk_ids))})",
                chunk_ids,
            ).fetchall()
            id_to_text = {r["chunk_id"]: (r["text_raw"] or "") for r in rows}

            combined_text = " ".join(id_to_text.get(cid, "") for cid in chunk_ids).lower()
            matched = [kw for kw in expected_keywords if kw.lower() in combined_text]
            coverage = len(matched) / len(expected_keywords)

            kw_icon = "+" if coverage >= 0.5 else "~" if coverage > 0 else "X"
            print(f"    {kw_icon} Keyword coverage: {coverage:.0%}  ({len(matched)}/{len(expected_keywords)} keywords found)")
            print(f"    Top {len(top)} chunks retrieved:")
            for i, ev in enumerate(top, 1):
                snippet = id_to_text.get(ev.chunk_id, "")[:120].replace("\n", " ")
                print(f"      [{i}] {ev.chunk_id}  score={ev.rerank_score:.3f}")
                print(f"          \"{snippet}...\"")

        except Exception as e:
            print(f"    ✗ Retrieval error: {e}")
            log.error("Retrieval check failed for query '%s': %s", query_text[:60], e, exc_info=True)

    try:
        qdrant.close()
    except Exception:
        pass
    conn.close()


# ---------------------------------------------------------------------------
# CKB ingest runner
# ---------------------------------------------------------------------------

def _run_ckb(
    ckb_key: str,
    ckb_config: CKBConfig,
    skip_retrieval: bool,
    rag_config: Optional[RAGConfig],
) -> None:
    ckb_id, ckb_name, sources, queries = CKB_DEFINITIONS[ckb_key]

    log.info("=" * 60)
    log.info("Starting CKB: %s (%s)", ckb_name, ckb_id)
    log.info("=" * 60)

    # Capability checks (once per CKB)
    playwright_available = check_playwright_available()
    grobid_available = check_grobid_available(ckb_config)
    try:
        from rag.ingest.edge_extractors.lexnlp_extractor import check_lexnlp_available
        lexnlp_available = check_lexnlp_available()
    except ImportError:
        lexnlp_available = False
    log.info("playwright=%s  grobid=%s  lexnlp=%s",
             playwright_available, grobid_available, lexnlp_available)

    # Split sources
    local_pdfs = [(lbl, p) for lbl, p, t in sources if t == "pdf_local"]
    url_sources = [(lbl, str(p)) for lbl, p, t in sources if t in ("html", "pdf_url")]

    # --- 1. URL-based ingest (run_ingest handles BM25 rebuild internally) ---
    if url_sources:
        urls = [url for _, url in url_sources]
        log.info("Ingesting %d URLs via run_ingest ...", len(urls))
        result = run_ingest(ckb_id, urls, ckb_config, ckb_name=ckb_name)
        log.info(
            "URL ingest done: ok=%d degraded=%d failed=%d chunks=%d",
            result.sources_ok, result.sources_degraded,
            result.sources_failed, result.total_chunks,
        )

    # --- 2. Local PDF ingest (direct pipeline, no URL fetcher) ---
    if local_pdfs:
        db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
        conn = get_db(db_path)
        create_all_tables(conn)
        upsert_ckb(conn, ckb_id, ckb_name)

        ingest_run_id = generate_ingest_run_id()
        insert_ingest_run(conn, ingest_run_id, ckb_id, status="running")

        qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        qdrant_store.ensure_collection()

        local_results = []
        for label, pdf_path in local_pdfs:
            log.info("Ingesting local PDF [%s]: %s", label, pdf_path.name)
            res = _ingest_local_pdf(
                pdf_path=pdf_path, label=label,
                ckb_id=ckb_id, ingest_run_id=ingest_run_id,
                config=ckb_config, conn=conn,
                qdrant_store=qdrant_store,
                grobid_available=grobid_available,
                lexnlp_available=lexnlp_available,
            )
            local_results.append(res)

        qdrant_store.close()

        # Rebuild BM25 to include local PDFs
        log.info("Rebuilding BM25 index to include local PDFs ...")
        bm25 = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        bm25.build(conn)
        bm25.persist()
        log.info("BM25 index rebuilt")

        ok = sum(1 for r in local_results if r["status"] in ("done", "degraded"))
        fail = sum(1 for r in local_results if r["status"] == "failed")
        update_ingest_run(conn, ingest_run_id, status="completed", stats_json={
            "local_ok": ok, "local_failed": fail,
        })
        conn.close()

    # --- 3. Metrics report ---
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    metrics = _query_metrics(conn, ckb_id)
    edge_counts = _query_edge_counts(conn, ckb_id)
    conn.close()

    _print_metrics_report(ckb_id, ckb_name, metrics, edge_counts)

    # --- 4. Retrieval check ---
    if not skip_retrieval and rag_config is not None:
        _run_retrieval_check(ckb_id, ckb_name, queries, ckb_config, rag_config)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest stress test")
    parser.add_argument(
        "--ckb", choices=["legal", "science", "both"], default="both",
        help="Which CKB(s) to run (default: both)",
    )
    parser.add_argument(
        "--skip-retrieval", action="store_true",
        help="Skip the post-ingest retrieval sanity check",
    )
    args = parser.parse_args()

    # Load configs
    with open(ROOT / "config" / "ckb_config.yaml") as f:
        ckb_config = CKBConfig.from_dict(yaml.safe_load(f))

    rag_config = None
    if not args.skip_retrieval:
        try:
            with open(ROOT / "config" / "rag_config.yaml") as f:
                rag_config = RAGConfig.from_dict(yaml.safe_load(f))
        except Exception as e:
            log.warning("Could not load rag_config.yaml (%s) — skipping retrieval check", e)

    which = args.ckb
    run_both = which == "both"

    if run_both or which == "legal":
        _run_ckb("legal", ckb_config, args.skip_retrieval, rag_config)

    if run_both or which == "science":
        _run_ckb("science", ckb_config, args.skip_retrieval, rag_config)

    print("\nStress test complete.")


if __name__ == "__main__":
    main()
