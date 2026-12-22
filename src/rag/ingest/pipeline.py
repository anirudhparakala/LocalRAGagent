"""Single-source ingest pipeline with per-stage timing.

Per CP-06 specification.
"""

import html as _html_stdlib
import re
import sqlite3
import logging
import time
from dataclasses import dataclass
from typing import Optional, Dict
from pathlib import Path

import fitz

from ..config import CKBConfig
from ..db.ops_source import update_source_status, update_source_fetch_result
from ..db.ops_doc import insert_doc
from ..db.ops_chunk import bulk_insert_chunks
from ..db.ops_metrics import insert_metrics_source
from ..models.ids import generate_doc_id
from ..index.qdrant_store import QdrantStore
from ..index.embedder import embed_chunks, EmbedError
from ..index.metadata_denorm import denormalize_metadata
from .fetcher import basic_fetch, local_file_fetch, check_playwright_available, FetchError, FetchTimeoutError, FetchHTTPError, FetchTooLargeError, FetchBlockedSchemeError
from .cache import cache_fetch_result
from .rescue_html import html_rescue_ladder, RescueResult
from .api_fetcher import try_api_fetch, APIFetchResult
from .rescue_pdf import pdf_rescue_ladder
from .parse_pdf import check_grobid_available
from .table_handler import persist_tables_json
from .normalize import normalize_text
from .quality import evaluate_quality
from .doc_type import detect_doc_type
from .chunker import chunk_document
from .chunk_validator import validate_chunks
from .dedup import deduplicate_chunks
from .boilerplate import suppress_boilerplate
from .ocr import ocr_fallback, OCRTimeoutError, OCRError, OCRResult
from ..models.elements import DocumentElement
from .graph_builder import build_graph
from ..db.ops_edge import bulk_insert_edges
from .context_prefix import inject_context_prefixes
from .versioning import handle_reingest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# P1Q-01: Language detection (langdetect, optional dependency)
# ---------------------------------------------------------------------------
try:
    from langdetect import detect as _langdetect_detect
    from langdetect import DetectorFactory as _DetectorFactory
    from langdetect.lang_detect_exception import LangDetectException as _LangDetectException
    _DetectorFactory.seed = 0
    _LANGDETECT_AVAILABLE = True
except ImportError:
    _langdetect_detect = None
    _LangDetectException = Exception
    _LANGDETECT_AVAILABLE = False


def _extract_title_html(raw_bytes: bytes) -> Optional[str]:
    """Extract title from HTML <title> tag. Searches only the first 4 KB."""
    m = re.search(rb'<title[^>]*>(.*?)</title>', raw_bytes[:4096], re.I | re.S)
    if not m:
        return None
    raw = m.group(1).decode('utf-8', errors='replace').strip()
    title = _html_stdlib.unescape(raw)
    title = ' '.join(title.split())
    return title if len(title) >= 3 else None


def _extract_title_pdf(raw_bytes: bytes) -> Optional[str]:
    """Extract title from PDF: try metadata first, then largest-font cluster on page 1."""
    try:
        doc = fitz.open(stream=raw_bytes, filetype="pdf")

        # 1. PDF metadata title (set by author/tool)
        meta_title = (doc.metadata or {}).get('title', '').strip()
        if len(meta_title) >= 3:
            doc.close()
            return meta_title

        # 2. Fallback: largest-font text on first page (covers most academic PDFs and
        #    print-to-PDF documents where metadata is empty but the visual title exists)
        if len(doc) > 0:
            blocks = doc[0].get_text("dict")["blocks"]
            max_size = max(
                (span["size"] for b in blocks if "lines" in b
                 for line in b["lines"] for span in line["spans"] if span["text"].strip()),
                default=0.0,
            )
            if max_size > 0:
                threshold = max_size * 0.80
                parts = []
                for block in sorted(blocks, key=lambda b: b.get("bbox", (0, 0, 0, 0))[1]):
                    if "lines" not in block:
                        continue
                    seg = " ".join(
                        span["text"].strip()
                        for line in block["lines"]
                        for span in line["spans"]
                        if span["size"] >= threshold and span["text"].strip()
                    ).strip()
                    if seg:
                        parts.append(seg)
                        # Stop once we have a plausible title — avoids picking up
                        # section headings (e.g. "1 Introduction") that follow on page 1
                        if len(" ".join(parts)) >= 15:
                            break
                candidate = " ".join(" ".join(parts).split())
                if 5 <= len(candidate) <= 300:
                    doc.close()
                    return candidate

        doc.close()
    except Exception:
        pass
    return None


def _detect_language(text_norm: str) -> str:
    """Detect language from text_norm. Returns ISO 639-1 code, falls back to 'en'."""
    if not _LANGDETECT_AVAILABLE or len(text_norm) < 50:
        return "en"
    try:
        lang = _langdetect_detect(text_norm)
        logger.debug("Detected language: %s", lang)
        return lang
    except _LangDetectException:
        return "en"
    except Exception:
        return "en"


@dataclass
class SourceResult:
    """Result of single-source processing.

    Attributes:
        source_id: Source identifier
        doc_id: Document ID (None if source failed before doc creation)
        status: Terminal status (done, degraded, failed)
        quality_tier: Quality tier (OK, DEGRADED, FAILED, None if failed early)
        chunk_count: Number of chunks produced (0 if failed)
        error_reason: Error reason from failure taxonomy (None if successful)
        timings: Dict of per-stage timings in ms
    """
    source_id: str
    doc_id: Optional[str]
    status: str
    quality_tier: Optional[str]
    chunk_count: int
    error_reason: Optional[str]
    timings: Dict[str, int]


def process_source(
    conn: sqlite3.Connection,
    source_id: str,
    ckb_id: str,
    ingest_run_id: str,
    url: str,
    config: CKBConfig,
    qdrant_store: QdrantStore,
    playwright_available: bool = False,
    grobid_available: bool = False,
    lexnlp_available: bool = False,
    existing_content_hash: Optional[str] = None,
) -> SourceResult:
    """Process a single source through the full ingest pipeline.

    Sequential stages with per-stage timing (per CP-06/CP-08/CP-09 spec):
    1. Fetch → cache → update source
    1.5. Content type detection (HTML vs PDF)
    2a. If HTML: Rescue ladder (5 steps with viability gating) → DocumentElements
    2b. If PDF: PDF rescue ladder (3 steps + GROBID conditional + table augmentation) → DocumentElements + TableStructures
    3. Normalize → text_raw, text_norm
    4. Quality eval → QualityResult (abort if FAILED, cap DEGRADED if time_budget_hit)
    5. Doc type detection
    6. Insert doc row
    7. Chunk → ChunkRecords (table handler integration for PDFs)
    8. Validate → repaired chunks
    9. Insert chunks to SQLite
    10. Denormalize metadata
    11. Embed via Ollama
    12. Qdrant upsert
    13. Update source status=done
    14. Write metrics
    15. Return SourceResult

    Failure handling per architecture §7.1:
    - Fetch failures → retry with backoff, mark fetch_timeout/fetch_http_error/fetch_too_large
    - Parse failures (all rescue steps failed) → mark parse_error
    - Viability FAILED → mark viability_failed
    - Embed/Qdrant failures → mark embed_error/qdrant_error
    - Any exception caught → source marked failed, pipeline continues with next URL

    Args:
        conn: SQLite connection
        source_id: Source identifier
        ckb_id: CKB identifier
        ingest_run_id: Ingest run identifier
        url: URL to fetch
        config: CKB configuration object
        qdrant_store: QdrantStore instance (shared across sources)
        playwright_available: Whether Playwright is available (checked once at ingest start)
        grobid_available: Whether GROBID is available (checked once at ingest start)

    Returns:
        SourceResult with status, stats, and timings
    """
    pipeline_start = time.time()
    timings = {}
    doc_id = None
    quality_tier = None
    quality_score = None
    chunk_count = 0
    extracted_chars = 0
    ocr_result: Optional[OCRResult] = None

    try:
        # --- Stage 1: Fetch ---
        update_source_status(conn, source_id, "fetching")
        fetch_start = time.time()

        # Local file:// path — bypass HTTP fetch and canonicalization
        if url.startswith("file://"):
            file_path = Path(url[len("file://"):])
            fetch_result = local_file_fetch(file_path)
            fetch_method = "local"
            canonical_url = url
            domain = "local"
            cache_fetch_result(ckb_id, source_id, fetch_result.content_bytes, fetch_result.headers, base_dir=config.ckb_base_dir)
            update_source_fetch_result(
                conn, source_id, "fetching",
                fetch_result.url_final,
                fetch_result.content_hash,
                fetch_result.etag,
                fetch_result.last_modified,
            )
            timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
            api_fetch_result = None
        else:
            # API route check — short-circuit basic_fetch for known structured sources
            api_fetch_result = None

        if not url.startswith("file://") and api_fetch_result is None and config.runtime.get('api_fetcher', {}).get('enabled', False):
            api_fetch_result = try_api_fetch(url, config)

        if url.startswith("file://"):
            pass  # already handled above
        elif api_fetch_result is not None:
            # API path: fetch_result and elements already built
            fetch_result = api_fetch_result.fetch_result
            fetch_method = "api"
            cache_fetch_result(ckb_id, source_id, fetch_result.content_bytes, fetch_result.headers, base_dir=config.ckb_base_dir)
            update_source_fetch_result(
                conn, source_id, "fetching",
                fetch_result.url_final,
                fetch_result.content_hash,
                fetch_result.etag,
                fetch_result.last_modified
            )
            timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
            logger.debug("API fetch completed in %d ms (source: %s)",
                         timings["fetch_time_ms"], api_fetch_result.api_source)
        else:
            # Basic fetch path (unchanged)
            try:
                fetch_result = basic_fetch(url, config)
            except FetchTimeoutError as e:
                logger.warning("Fetch timeout for %s: %s", url, e)
                timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                update_source_status(conn, source_id, "failed", error_reason="fetch_timeout")
                insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "fetch_timeout")
                return SourceResult(source_id, None, "failed", None, 0, "fetch_timeout", timings)
            except FetchHTTPError as e:
                logger.warning("HTTP error for %s: %s", url, e)
                timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                update_source_status(conn, source_id, "failed", error_reason="fetch_http_error")
                insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "fetch_http_error")
                return SourceResult(source_id, None, "failed", None, 0, "fetch_http_error", timings)
            except FetchTooLargeError as e:
                logger.warning("Fetch too large for %s: %s", url, e)
                timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                update_source_status(conn, source_id, "failed", error_reason="fetch_too_large")
                insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "fetch_too_large")
                return SourceResult(source_id, None, "failed", None, 0, "fetch_too_large", timings)
            except FetchBlockedSchemeError as e:
                logger.warning("Blocked scheme for %s: %s", url, e)
                timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                update_source_status(conn, source_id, "failed", error_reason="fetch_blocked_scheme")
                insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "fetch_blocked_scheme")
                return SourceResult(source_id, None, "failed", None, 0, "fetch_blocked_scheme", timings)
            except FetchError as e:
                logger.warning("Fetch error for %s: %s", url, e)
                timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                update_source_status(conn, source_id, "failed", error_reason="fetch_connection_error")
                insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "fetch_connection_error")
                return SourceResult(source_id, None, "failed", None, 0, "fetch_connection_error", timings)

            # Cache fetch result
            cache_fetch_result(ckb_id, source_id, fetch_result.content_bytes, fetch_result.headers, base_dir=config.ckb_base_dir)

            # Update source with fetch metadata
            update_source_fetch_result(
                conn, source_id, "fetching",
                fetch_result.url_final,
                fetch_result.content_hash,
                fetch_result.etag,
                fetch_result.last_modified
            )

            timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
            logger.debug("Fetch completed in %d ms", timings["fetch_time_ms"])
            fetch_method = "basic"

        # --- Re-ingest / unchanged-content short-circuit ---
        if existing_content_hash is not None:
            if fetch_result.content_hash == existing_content_hash:
                logger.info("Source %s unchanged (content_hash match), skipping", source_id)
                update_source_status(conn, source_id, "done")
                return SourceResult(
                    source_id=source_id,
                    doc_id=None,
                    status="skipped",
                    quality_tier=None,
                    chunk_count=0,
                    error_reason=None,
                    timings={},
                )
            else:
                doc_version = handle_reingest(conn, source_id, ckb_id, qdrant_store)
        else:
            doc_version = 1

        # --- Stage 1.5: Content type detection ---
        content_type = _detect_content_type(fetch_result, url)
        logger.debug("Content type detected: %s", content_type)

        # --- Stage 2: Rescue ladder (HTML or PDF) ---
        update_source_status(conn, source_id, "parsing")
        parse_start = time.time()

        # Calculate elapsed time so far for time budget check
        elapsed_time = time.time() - pipeline_start

        if api_fetch_result is not None:
            # API path: bypass rescue ladder, use pre-built elements directly
            rescue_result = RescueResult(
                step_succeeded=1,
                parser_used="api",
                elements=api_fetch_result.elements,
                viable=True,
                rendered_used=False,
                time_budget_hit=False,
            )
        elif content_type == "docx":
            elements = _parse_docx(fetch_result.content_bytes)
            rescue_result = RescueResult(
                step_succeeded=1,
                parser_used="docx",
                elements=elements,
                viable=len(elements) > 0,
                rendered_used=False,
                time_budget_hit=False,
            )
        elif content_type == "pdf":
            rescue_result = pdf_rescue_ladder(
                raw_bytes=fetch_result.content_bytes,
                source_id=source_id,
                ckb_id=ckb_id,
                config=config,
                grobid_available=grobid_available,
                elapsed_time=elapsed_time
            )
        else:  # html
            rescue_result = html_rescue_ladder(
                url=url,
                raw_bytes=fetch_result.content_bytes,
                source_id=source_id,
                ckb_id=ckb_id,
                config=config,
                playwright_available=playwright_available,
                elapsed_time=elapsed_time
            )

        # Update fetch_method in source table: "rendered" if HTML SPA path was used
        if content_type == "html" and rescue_result.step_succeeded >= 3:
            fetch_method = "rendered"
        conn.execute(
            "UPDATE source SET fetch_method=? WHERE source_id=?",
            (fetch_method, source_id)
        )
        conn.commit()

        # Generate doc_id here (moved from Stage 3 — needed in OCR and viability-fail paths)
        doc_id = generate_doc_id(source_id, version=doc_version)

        # Check if rescue ladder produced viable output
        if not rescue_result.viable:
            # Always record parse time at block entry — all return paths need it
            timings["parse_time_ms"] = int((time.time() - parse_start) * 1000)

            ocr_eligible = (
                content_type == "pdf"
                and rescue_result.step_succeeded > 0
                and config.runtime.get("ocr", {}).get("enabled", True)
                and (time.time() - pipeline_start) < config.runtime["budgets"]["per_source_total_budget_s"]
            )
            if ocr_eligible:
                # Attempt OCR fallback before giving up
                ocr_start = time.time()
                try:
                    ocr_result = ocr_fallback(fetch_result.content_bytes, config)
                except OCRTimeoutError:
                    timings["ocr_time_ms"] = int((time.time() - ocr_start) * 1000)
                    timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                    update_source_status(conn, source_id, "failed", error_reason="ocr_timeout")
                    insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "ocr_timeout")
                    return SourceResult(source_id, None, "failed", None, 0, "ocr_timeout", timings)
                except OCRError:
                    timings["ocr_time_ms"] = int((time.time() - ocr_start) * 1000)
                    timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                    update_source_status(conn, source_id, "failed", error_reason="ocr_error")
                    insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "ocr_error")
                    return SourceResult(source_id, None, "failed", None, 0, "ocr_error", timings)

                timings["ocr_time_ms"] = int((time.time() - ocr_start) * 1000)

                if ocr_result.viable:
                    # Wrap OCR text as a single DocumentElement, then fall through to Stage 3
                    elements = [DocumentElement(
                        element_id=0,
                        element_type="paragraph",
                        text=ocr_result.text,
                        metadata={"ocr_source": True},
                    )]
                    parser_used = "tesseract"
                    time_budget_hit = False
                    # doc_id already set above; fall through to Stage 3 (normalize)
                else:
                    # OCR ran but still non-viable → persist partial doc row then fail
                    timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                    insert_doc(
                        conn=conn, doc_id=doc_id, source_id=source_id, ckb_id=ckb_id,
                        version=doc_version, active=False, title=None, author=None,
                        published_at=None, date_confidence=None, language="en",
                        doc_type="unknown", parser_used="tesseract",
                        ocr_used=True, ocr_engine="tesseract",
                        ocr_pages_processed=ocr_result.pages_processed,
                        quality_tier="FAILED", quality_score=0.0,
                        quality_signals=ocr_result.quality_signals,
                    )
                    update_source_status(conn, source_id, "failed", error_reason="viability_failed")
                    insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, "FAILED", 0.0, "viability_failed")
                    return SourceResult(source_id, doc_id, "failed", "FAILED", 0, "viability_failed", timings)
            else:
                # HTML, or total parse failure, or OCR disabled/budget exhausted
                timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
                if rescue_result.step_succeeded == 0:
                    update_source_status(conn, source_id, "failed", error_reason="parse_error")
                    insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, None, None, "parse_error")
                    return SourceResult(source_id, None, "failed", None, 0, "parse_error", timings)
                else:
                    update_source_status(conn, source_id, "failed", error_reason="viability_failed")
                    insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, 0, "FAILED", 0.0, "viability_failed")
                    return SourceResult(source_id, None, "failed", "FAILED", 0, "viability_failed", timings)
        else:
            # rescue_result.viable is True — assign from rescue ladder output
            elements = rescue_result.elements
            parser_used = rescue_result.parser_used
            time_budget_hit = rescue_result.time_budget_hit
            timings["parse_time_ms"] = int((time.time() - parse_start) * 1000)

        logger.debug(
            "Rescue ladder completed in %d ms: step=%d, parser=%s, elements=%d, time_budget_hit=%s",
            timings.get("parse_time_ms", 0),
            rescue_result.step_succeeded,
            parser_used,
            len(elements),
            time_budget_hit
        )

        # --- Stage 3: Normalize ---
        normalize_start = time.time()

        # doc_id was generated before the viability check block (see above)
        text_raw, text_norm = normalize_text(elements, doc_id, ckb_id, config)
        extracted_chars = len(text_raw)

        timings["normalize_time_ms"] = int((time.time() - normalize_start) * 1000)
        logger.debug("Normalize completed in %d ms, %d chars", timings["normalize_time_ms"], extracted_chars)

        # --- Stage 4: Quality eval ---
        update_source_status(conn, source_id, "quality_eval")
        quality_start = time.time()

        quality_result = evaluate_quality(text_raw, text_norm, elements, parser_used, config)
        quality_tier = quality_result.tier
        quality_score = quality_result.score

        # Cap quality_tier at DEGRADED if time budget was hit during rescue ladder
        if time_budget_hit and quality_tier == "OK":
            quality_tier = "DEGRADED"
            logger.info("Quality tier capped at DEGRADED due to time_budget_hit")

        # OCR quality tier override — OCR content is accepted as DEGRADED by default (§10.2)
        if ocr_result is not None and quality_tier == "OK":
            quality_tier = "DEGRADED"

        # OCR quality signals merge — keys ocr_char_count/ocr_alpha_ratio added to signals
        if ocr_result is not None:
            quality_result.signals.update(ocr_result.quality_signals)

        timings["quality_time_ms"] = int((time.time() - quality_start) * 1000)
        logger.debug("Quality: tier=%s score=%.2f in %d ms", quality_tier, quality_score, timings["quality_time_ms"])

        # Abort if FAILED (this should not happen since rescue_result.viable was True, but defensive check)
        if quality_tier == "FAILED":
            timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
            update_source_status(conn, source_id, "failed", error_reason="viability_failed")
            insert_metrics_source(conn, source_id, ingest_run_id, timings, 0, extracted_chars, quality_tier, quality_score, "viability_failed")
            return SourceResult(source_id, doc_id, "failed", quality_tier, 0, "viability_failed", timings)

        # --- Stage 5: Doc type detection ---
        doc_type = detect_doc_type(elements, text_norm, parser_used)
        logger.debug("Doc type: %s", doc_type)

        # --- Stage 5.5: Persist table structures (PDF only, non-OCR path) ---
        if rescue_result.table_structures and ocr_result is None:
            persist_tables_json(rescue_result.table_structures, doc_id, ckb_id, base_dir=config.ckb_base_dir)
            logger.debug("Persisted %d tables to JSON", len(rescue_result.table_structures))

        # --- Stage 6: Insert doc ---
        # Extract title using content-type-specific strategy, then fall back to element scan.
        # API path (arXiv/Wikipedia) already places the real title as a Title element.
        # PDF: PyMuPDF metadata is more reliable than GROBID section-heading heuristics.
        # HTML: element scan first (Unstructured occasionally gets it), then <title> tag.
        _elem_title = next(
            (e.text.strip() for e in elements if e.element_type == "Title"),
            None,
        )
        if api_fetch_result is not None:
            title = _elem_title
        elif content_type == "pdf":
            title = _extract_title_pdf(fetch_result.content_bytes) or _elem_title
            if title is None and elements:
                # Last resort: first non-empty short text block from the parsed elements
                title = next(
                    (e.text.strip()[:80] for e in elements[:5] if 5 <= len(e.text.strip()) <= 80),
                    None,
                )
        elif content_type == "html":
            title = _elem_title or _extract_title_html(fetch_result.content_bytes)
        else:
            title = _elem_title

        insert_doc(
            conn=conn,
            doc_id=doc_id,
            source_id=source_id,
            ckb_id=ckb_id,
            version=doc_version,
            active=True,
            title=title,
            author=None,
            published_at=None,
            date_confidence=None,
            language=_detect_language(text_norm),
            doc_type=doc_type,
            parser_used=parser_used,
            ocr_used=ocr_result is not None,
            ocr_engine="tesseract" if ocr_result is not None else None,
            ocr_pages_processed=ocr_result.pages_processed if ocr_result is not None else None,
            quality_tier=quality_tier,
            quality_score=quality_score,
            quality_signals=quality_result.signals,  # OCR signals already merged above
        )
        logger.debug("Inserted doc %s", doc_id)

        # --- Stage 7: Chunk ---
        update_source_status(conn, source_id, "chunking")
        chunk_start = time.time()

        chunks = chunk_document(
            elements=elements,
            doc_id=doc_id,
            ckb_id=ckb_id,
            config=config,
            doc_type=doc_type,
            url_final=fetch_result.url_final,
            title=title,
            table_structures=rescue_result.table_structures or None,
        )

        timings["chunk_time_ms"] = int((time.time() - chunk_start) * 1000)
        logger.debug("Chunking completed in %d ms, %d chunks", timings["chunk_time_ms"], len(chunks))

        # --- Stage 8: Validate ---
        update_source_status(conn, source_id, "validating")
        validate_start = time.time()

        repaired_chunks, validator_report = validate_chunks(chunks, config)
        validator_report.log_summary(doc_id)

        timings["validate_time_ms"] = int((time.time() - validate_start) * 1000)

        # --- Stage 8.5: Dedup ---
        update_source_status(conn, source_id, "dedup")
        dedup_start = time.time()
        dedup_result = deduplicate_chunks(repaired_chunks, config.runtime)
        timings["dedup_time_ms"] = int((time.time() - dedup_start) * 1000)
        logger.debug(
            "Dedup: %d duplicates, %d clusters in %d ms",
            dedup_result.duplicate_count, dedup_result.cluster_count, timings["dedup_time_ms"],
        )

        # --- Stage 8.7: Title prefix injection into text_norm for BM25 discrimination ---
        # Prepends the doc title to the first 3 non-duplicate chunks before SQLite write,
        # giving BM25 a document identity signal when multiple high-overlap docs coexist.
        if title:
            _injected = 0
            for _chunk in repaired_chunks:
                if _injected >= 3:
                    break
                if _chunk.duplicate_of_chunk_id is not None:
                    continue
                _chunk.text_norm = f"[{title}] {_chunk.text_norm}"
                _injected += 1

        # --- Stage 9: Insert chunks ---
        storage_base = config.ckb_base_dir / ckb_id / "chunks"
        inline_max_chars = config.runtime.get("chunk_storage", {}).get("inline_max_chars", 10000)
        chunk_count = bulk_insert_chunks(conn, repaired_chunks, inline_max_chars, storage_base)
        logger.debug("Inserted %d chunks to SQLite", chunk_count)

        # --- Stage 9.5: Boilerplate ---
        update_source_status(conn, source_id, "boilerplate")
        boilerplate_start = time.time()
        # Derive domain from source row (source_id is available; domain is not a pipeline param)
        _bp_cursor = conn.cursor()
        _bp_cursor.execute("SELECT domain FROM source WHERE source_id = ?", (source_id,))
        _domain_row = _bp_cursor.fetchone()
        _domain = _domain_row[0] if _domain_row else ""
        boilerplate_result = suppress_boilerplate(conn, repaired_chunks, _domain, config.runtime)
        timings["boilerplate_time_ms"] = int((time.time() - boilerplate_start) * 1000)
        logger.debug(
            "Boilerplate: %d flagged in %d ms",
            boilerplate_result.boilerplate_count, timings["boilerplate_time_ms"],
        )

        # --- Stage 10: Denormalize metadata ---
        repaired_chunks = denormalize_metadata(conn, repaired_chunks)
        logger.debug("Denormalized metadata for %d chunks", len(repaired_chunks))

        # --- Stage 10.5: Context prefix injection (P1Q-02) ---
        inject_context_prefixes(repaired_chunks, title, doc_type, config.runtime)

        # --- Stage 11: Embed ---
        update_source_status(conn, source_id, "indexing")
        embed_start = time.time()

        try:
            chunks_with_vectors = embed_chunks(repaired_chunks, config.runtime)
        except EmbedError as e:
            logger.error("Embed error for %s: %s", url, e)
            timings["embed_time_ms"] = int((time.time() - embed_start) * 1000)
            timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
            update_source_status(conn, source_id, "failed", error_reason="embed_error")
            insert_metrics_source(conn, source_id, ingest_run_id, timings, chunk_count, extracted_chars, quality_tier, quality_score, "embed_error")
            return SourceResult(source_id, doc_id, "failed", quality_tier, chunk_count, "embed_error", timings)

        timings["embed_time_ms"] = int((time.time() - embed_start) * 1000)
        logger.debug("Embedded %d chunks in %d ms", len(chunks_with_vectors), timings["embed_time_ms"])

        # --- Stage 12: Qdrant upsert ---
        qdrant_start = time.time()

        try:
            qdrant_store.upsert(chunks_with_vectors)
        except Exception as e:
            logger.error("Qdrant upsert error for %s: %s", url, e)
            timings["qdrant_time_ms"] = int((time.time() - qdrant_start) * 1000)
            timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
            update_source_status(conn, source_id, "failed", error_reason="qdrant_error")
            insert_metrics_source(conn, source_id, ingest_run_id, timings, chunk_count, extracted_chars, quality_tier, quality_score, "qdrant_error")
            return SourceResult(source_id, doc_id, "failed", quality_tier, chunk_count, "qdrant_error", timings)

        timings["qdrant_time_ms"] = int((time.time() - qdrant_start) * 1000)
        logger.debug("Qdrant upsert completed in %d ms", timings["qdrant_time_ms"])

        # --- Stage 12.5: Graph ---
        graph_start = time.time()  # defined before try so except block can always read it
        try:
            update_source_status(conn, source_id, "graph")
            edges = build_graph(
                repaired_chunks,
                config,
                grobid_available=grobid_available,
                lexnlp_available=lexnlp_available,
                conn=conn,
            )
            edge_count = bulk_insert_edges(conn, edges)
            timings["graph_time_ms"] = int((time.time() - graph_start) * 1000)
            logger.debug("Graph: %d edges built in %d ms", edge_count, timings["graph_time_ms"])
        except Exception as e:
            timings["graph_time_ms"] = int((time.time() - graph_start) * 1000)
            logger.warning("Graph build failed for %s (non-fatal): %s", source_id, e)

        # --- Stage 13: Update source status ---
        update_source_status(conn, source_id, "done")

        # --- Stage 14: Write metrics ---
        timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
        insert_metrics_source(
            conn, source_id, ingest_run_id, timings,
            chunk_count, extracted_chars,
            quality_tier, quality_score,
            failure_reason=None
        )

        # Determine final status (done vs degraded)
        final_status = "done" if quality_tier == "OK" else "degraded"

        logger.info(
            "Source %s completed: status=%s, tier=%s, chunks=%d, time=%d ms",
            source_id, final_status, quality_tier, chunk_count, timings["total_time_ms"]
        )

        return SourceResult(
            source_id=source_id,
            doc_id=doc_id,
            status=final_status,
            quality_tier=quality_tier,
            chunk_count=chunk_count,
            error_reason=None,
            timings=timings
        )

    except Exception as e:
        # Catch-all for unexpected errors
        logger.error("Unexpected error in pipeline for %s: %s", url, e, exc_info=True)
        timings["total_time_ms"] = int((time.time() - pipeline_start) * 1000)
        update_source_status(conn, source_id, "failed", error_reason="pipeline_error")
        insert_metrics_source(conn, source_id, ingest_run_id, timings, chunk_count, extracted_chars, quality_tier, quality_score, "pipeline_error")
        return SourceResult(source_id, doc_id, "failed", quality_tier, chunk_count, "pipeline_error", timings)


def _detect_content_type(fetch_result, url: str) -> str:
    """Detect content type: 'html' or 'pdf'.

    Cascade per §6.1:
    1. HTTP Content-Type header: 'application/pdf' → 'pdf'; 'text/html' → 'html'
    2. Magic bytes: first 5 bytes == b'%PDF-' → 'pdf'
    3. URL extension: '.pdf' → 'pdf'; '.html'/'.htm' → 'html'
    4. Default: 'html' (most web URLs serve HTML)

    Args:
        fetch_result: FetchResult from basic_fetch
        url: URL string

    Returns:
        'html' or 'pdf'
    """
    # 1. Check Content-Type header
    content_type_header = fetch_result.headers.get("content-type", "").lower()
    if "application/pdf" in content_type_header:
        return "pdf"
    if "text/html" in content_type_header:
        return "html"

    # 2. Check magic bytes
    if len(fetch_result.content_bytes) >= 5:
        if fetch_result.content_bytes[:5] == b'%PDF-':
            return "pdf"

    # 3. Check URL extension
    url_lower = url.lower()
    if url_lower.endswith('.pdf'):
        return "pdf"
    if url_lower.endswith('.html') or url_lower.endswith('.htm'):
        return "html"
    if url_lower.endswith('.docx'):
        return "docx"

    # 4. Default to HTML
    return "html"


def _parse_docx(raw_bytes: bytes):
    """Extract DocumentElements from DOCX bytes using python-docx."""
    from io import BytesIO
    from docx import Document as DocxDocument
    doc = DocxDocument(BytesIO(raw_bytes))
    elements = []
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if not text:
            continue
        etype = "Title" if para.style.name.startswith("Heading") else "NarrativeText"
        elements.append(DocumentElement(element_id=i, element_type=etype,
                                        text=text, metadata={}))
    return elements
