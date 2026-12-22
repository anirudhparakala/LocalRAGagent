"""Ingest orchestrator: coordinates multi-URL ingest runs.

Per CP-06 specification.
"""

import sqlite3
import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path

from ..config import CKBConfig
from ..db.connection import get_db
from ..models.schemas import SourceSummary
from ..db.schema import create_all_tables
from ..db.ops_ingest_run import upsert_ckb, update_ckb_status, insert_ingest_run, update_ingest_run
from ..db.ops_source import insert_source, get_source_by_canonical_url, update_source_ingest_run
from ..models.ids import generate_ingest_run_id
from ..index.qdrant_store import QdrantStore
from ..index.bm25_store import BM25Store
from .canonicalize import canonicalize_url, extract_domain
from .pipeline import process_source, SourceResult
from .fetcher import check_playwright_available
from .parse_pdf import check_grobid_available
from .edge_extractors.lexnlp_extractor import check_lexnlp_available
from .manifest import write_manifest
from .report import generate_ingest_report
from .readiness import check_readiness

logger = logging.getLogger(__name__)


@dataclass
class IngestResult:
    """Result of full ingest run.

    Attributes:
        ckb_id: CKB identifier
        ingest_run_id: Ingest run identifier
        status: Overall status (completed or failed)
        sources_ok: Count of sources with quality_tier OK
        sources_degraded: Count of sources with quality_tier DEGRADED
        sources_failed: Count of sources that failed at any stage
        total_chunks: Total chunks inserted to SQLite
        total_time_ms: Wall-clock time for entire run
    """
    ckb_id: str
    ingest_run_id: str
    status: str
    sources_ok: int
    sources_degraded: int
    sources_failed: int
    total_chunks: int
    total_time_ms: int
    sources_skipped: int = 0
    source_results: List[SourceSummary] = field(default_factory=list)


def run_ingest(
    ckb_id: str,
    urls: List[str],
    config: CKBConfig,
    ckb_name: Optional[str] = None
) -> IngestResult:
    """Run complete ingest pipeline for multiple URLs.

    Orchestration flow (per CP-06 spec):
    1. Upsert CKB with build_status="building"
    2. Create ingest_run with status="running"
    3. Ensure Qdrant collection (once)
    4. For each URL:
       a. Canonicalize, generate source_id, insert source row
       b. Call process_source() pipeline
       c. Catch exceptions → mark source failed, continue
    5. Build BM25 index once (CKB-wide)
    6. Update ingest_run status="completed" with stats
    7. Update CKB build_status="ready" (or "failed" if 0 chunks)
    8. Return IngestResult

    Args:
        ckb_id: CKB identifier
        urls: List of URLs to ingest
        config: CKB configuration object
        ckb_name: Optional human-readable CKB name (defaults to ckb_id)

    Returns:
        IngestResult with stats and status
    """
    start_time = time.time()

    if ckb_name is None:
        ckb_name = ckb_id

    # Create database path and connection
    db_path = config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)

    try:
        # Ensure schema exists (create tables if first time)
        create_all_tables(conn)

        # Generate ingest run ID
        ingest_run_id = generate_ingest_run_id()

        logger.info("Starting ingest run %s for CKB %s with %d URLs", ingest_run_id, ckb_id, len(urls))

        # Check Playwright availability once (for rendered fetch in rescue ladder)
        playwright_available = check_playwright_available()
        logger.info("Playwright available: %s", playwright_available)

        # Check GROBID availability once (for scientific PDF parsing)
        grobid_available = check_grobid_available(config)
        logger.info("GROBID available: %s", grobid_available)

        # Check LexNLP availability once (for legal citation edge extraction)
        lexnlp_available = check_lexnlp_available()
        logger.info("LexNLP available: %s", lexnlp_available)

        # Step 1: Upsert CKB with building status
        upsert_ckb(conn, ckb_id, ckb_name)

        # Step 2: Create ingest run
        insert_ingest_run(conn, ingest_run_id, ckb_id, status="running")

        # Step 3: Initialize Qdrant collection — recreate if re-ingesting, ensure otherwise
        canonical_urls = [canonicalize_url(u) for u in urls]
        if not canonical_urls:
            has_prior_ingest = False
        else:
            placeholders = ",".join("?" * len(canonical_urls))
            has_prior_ingest = conn.execute(
                "SELECT COUNT(*) FROM source "
                "WHERE ckb_id = ? AND status IN ('done', 'degraded') "
                f"AND canonical_url IN ({placeholders})",
                [ckb_id, *canonical_urls],
            ).fetchone()[0] > 0

        # Initialize to None so the outer finally can safely check before closing.
        qdrant_store = None
        try:
            qdrant_store = QdrantStore(ckb_id, config.runtime, base_dir=config.ckb_base_dir)
            if has_prior_ingest:
                qdrant_store.recreate_collection()
            else:
                qdrant_store.ensure_collection()
        except Exception as e:
            logger.error("Failed to initialize Qdrant collection: %s", e)
            update_ingest_run(conn, ingest_run_id, status="failed", stats_json={"error": str(e)})
            update_ckb_status(conn, ckb_id, "failed")
            return IngestResult(
                ckb_id=ckb_id,
                ingest_run_id=ingest_run_id,
                status="failed",
                sources_ok=0,
                sources_degraded=0,
                sources_failed=len(urls),
                total_chunks=0,
                total_time_ms=int((time.time() - start_time) * 1000),
                source_results=[
                    SourceSummary(
                        url=u,
                        status="failed",
                        chunks_added=0,
                        error_reason="qdrant_init_failed",
                        quality_tier="n/a",
                    )
                    for u in urls
                ],
            )

        # Step 4: Process each URL
        source_results: List[SourceResult] = []

        # Per-domain rate limiting (Fix 2): track last dispatch time per domain
        domain_last_fetched: dict[str, float] = {}

        for url in urls:
            source_id = None  # reset per URL so except handler never sees a stale value
            try:
                # Canonicalize URL
                canonical_url = canonicalize_url(url)
                domain = extract_domain(canonical_url)

                # Per-domain rate limiting
                same_domain_delay_s = config.runtime['budgets'].get('same_domain_delay_s', 0.0)
                if same_domain_delay_s > 0:
                    gap = time.time() - domain_last_fetched.get(domain, 0.0)
                    if gap < same_domain_delay_s:
                        sleep_s = same_domain_delay_s - gap
                        logger.debug("Rate-limit sleep %.2fs for domain %s", sleep_s, domain)
                        time.sleep(sleep_s)
                domain_last_fetched[domain] = time.time()

                # Lookup-before-insert: re-use existing source if URL already ingested
                existing_source = get_source_by_canonical_url(conn, ckb_id, canonical_url)

                if existing_source is None:
                    source_id = insert_source(
                        conn,
                        ckb_id=ckb_id,
                        ingest_run_id=ingest_run_id,
                        url_original=url,
                        canonical_url=canonical_url,
                        domain=domain,
                        status="pending"
                    )
                    existing_content_hash = None
                else:
                    source_id = existing_source["source_id"]
                    existing_content_hash = existing_source.get("content_hash")
                    update_source_ingest_run(conn, source_id, ingest_run_id)
                    logger.info("Re-ingesting existing source %s (%s)", source_id, canonical_url)

                logger.info("Processing source %s: %s", source_id, url)

                # Run single-source pipeline
                result = process_source(
                    conn=conn,
                    source_id=source_id,
                    ckb_id=ckb_id,
                    ingest_run_id=ingest_run_id,
                    url=url,
                    config=config,
                    qdrant_store=qdrant_store,
                    playwright_available=playwright_available,
                    grobid_available=grobid_available,
                    lexnlp_available=lexnlp_available,
                    existing_content_hash=existing_content_hash,
                )

                source_results.append(result)
                logger.info("Source %s completed with status %s", source_id, result.status)

            except Exception as e:
                logger.error("Unexpected error processing URL %s: %s", url, e, exc_info=True)
                # Create a failed SourceResult for this URL
                source_results.append(SourceResult(
                    source_id=source_id if source_id is not None else "unknown",
                    doc_id=None,
                    status="failed",
                    quality_tier=None,
                    chunk_count=0,
                    error_reason=f"orchestrator_exception:{str(e)}",
                    timings={}
                ))

        # Build per-source summaries (one per URL, paired by index)
        _status_map = {"done": "completed", "degraded": "degraded", "failed": "failed", "skipped": "skipped"}
        _tier_map = {"OK": "nominal", "DEGRADED": "degraded"}
        summaries: List[SourceSummary] = []
        for url, sr in zip(urls, source_results):
            summaries.append(SourceSummary(
                url=url,
                status=_status_map.get(sr.status, sr.status),
                chunks_added=sr.chunk_count,
                error_reason=sr.error_reason,
                quality_tier=_tier_map.get(sr.quality_tier or "", "n/a"),
            ))

        # Step 5: Build BM25 index (once, CKB-wide) — with explicit timer
        bm25_start = time.time()
        try:
            logger.info("Building BM25 index for CKB %s", ckb_id)
            bm25_store = BM25Store(ckb_id, config.runtime, base_dir=config.ckb_base_dir)
            bm25_store.build(conn)
            bm25_store.persist()
            logger.info("BM25 index built and persisted")
        except Exception as e:
            logger.warning("BM25 build failed (soft dependency): %s", e)
        bm25_time_ms = int((time.time() - bm25_start) * 1000)

        # Compute source outcome counts (must be before manifest stats)
        sources_ok = sum(1 for r in source_results if r.status != "failed" and r.quality_tier == "OK")
        sources_degraded = sum(1 for r in source_results if r.status != "failed" and r.quality_tier == "DEGRADED")
        sources_failed = sum(1 for r in source_results if r.status == "failed")
        sources_skipped = sum(1 for r in source_results if r.status == "skipped")
        total_chunks = sum(r.chunk_count for r in source_results)

        # Compute total_time_ms once (ingest + BM25; manifest/report writing excluded)
        total_time_ms = int((time.time() - start_time) * 1000)

        # Step 5b: Write manifest
        manifest_stats = {
            "total_sources": len(urls),
            "ok_count": sources_ok,
            "degraded_count": sources_degraded,
            "failed_count": sources_failed,
            "skipped_count": sources_skipped,
            "duplicate_count": 0,
            "total_time_ms": total_time_ms,
            "bm25_time_ms": bm25_time_ms,
        }
        try:
            manifest_path = write_manifest(conn, ckb_id, ingest_run_id, config, manifest_stats)
            logger.info("Manifest written: %s", manifest_path)
        except Exception as e:
            logger.warning("Manifest write failed (non-fatal): %s", e)

        # Step 5c: Generate ingest report
        try:
            ingest_report = generate_ingest_report(conn, ingest_run_id)
            logger.info("Ingest report generated: %d sources", len(ingest_report.sources))
        except Exception as e:
            logger.warning("Ingest report generation failed (non-fatal): %s", e)

        # Step 6: Update ingest run — include bm25_time_ms in stats_json
        stats_json = {
            "sources_ok": sources_ok,
            "sources_degraded": sources_degraded,
            "sources_failed": sources_failed,
            "sources_skipped": sources_skipped,
            "total_chunks": total_chunks,
            "total_time_ms": total_time_ms,
            "bm25_time_ms": bm25_time_ms,
        }
        update_ingest_run(conn, ingest_run_id, status="completed", stats_json=stats_json)

        # Step 7: Update CKB status
        if check_readiness(conn, ckb_id, config, base_dir=config.ckb_base_dir):
            update_ckb_status(conn, ckb_id, "ready")
            final_status = "completed"
        else:
            update_ckb_status(conn, ckb_id, "failed")
            final_status = "failed"

        logger.info(
            "Ingest run %s completed: %d OK, %d DEGRADED, %d failed, %d total chunks",
            ingest_run_id, sources_ok, sources_degraded, sources_failed, total_chunks
        )

        return IngestResult(
            ckb_id=ckb_id,
            ingest_run_id=ingest_run_id,
            status=final_status,
            sources_ok=sources_ok,
            sources_degraded=sources_degraded,
            sources_failed=sources_failed,
            total_chunks=total_chunks,
            total_time_ms=total_time_ms,
            sources_skipped=sources_skipped,
            source_results=summaries,
        )

    finally:
        # Always release the Qdrant file lock — even if an exception fires mid-ingest.
        # This prevents portalocker.AlreadyLocked errors on the next query-time open.
        if qdrant_store is not None:
            qdrant_store.close()
        conn.close()
