"""Integration test for CP-10 — Multi-format ingest with rescue ladders.

Tests end-to-end ingest of 3 mocked URLs (clean HTML, PDF, degraded HTML)
through run_ingest(), verifying all pipeline stages, rescue ladders, content
routing, status transitions, and index artifacts.

Mocking strategy:
- basic_fetch        → patched at consumption site (rag.ingest.pipeline)
- embed_chunks       → patched at consumption site (rag.ingest.pipeline)
- QdrantStore.upsert / ensure_collection → patch.object (no-op)
- check_grobid_available  → rag.ingest.orchestrator (returns False)
- check_playwright_available → rag.ingest.orchestrator (returns False)
- update_source_status → real function wrapped with spy
- html_rescue_ladder / pdf_rescue_ladder → real functions (spy call counts only)
- BM25Store → real (pure Python, runs in temp dir)
"""

import json
import os
import shutil
import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table as RLTable,
    TableStyle,
)

from rag.config import load_ckb_config
from rag.db.connection import get_db
from rag.db.ops_source import update_source_status as _real_update_status
from rag.index.bm25_store import BM25Store
from rag.index.qdrant_store import QdrantStore
from rag.index.embedder import EmbedError
from rag.ingest.orchestrator import run_ingest
from rag.ingest.fetcher import (
    FetchError,
    FetchTimeoutError,
    FetchHTTPError,
    FetchTooLargeError,
    FetchBlockedSchemeError,
)
from rag.ingest.pipeline import _detect_content_type
from rag.models.fetch import FetchResult

# ---------------------------------------------------------------------------
# HTML fixtures
# ---------------------------------------------------------------------------

_CLEAN_HTML = b"""<!DOCTYPE html>
<html>
<head><title>Clean Article on Machine Learning</title></head>
<body>
<h1>Introduction to Machine Learning</h1>
<p>Machine learning is a subset of artificial intelligence that enables computers to
learn from data without being explicitly programmed. This field has grown enormously
over the past decade, transforming industries from healthcare to finance.</p>

<h2>Supervised Learning</h2>
<p>Supervised learning involves training a model on labeled data, where each input
example is paired with the correct output. Common algorithms include linear regression,
logistic regression, support vector machines, and neural networks. The model learns
to map inputs to outputs by minimizing a loss function during training.</p>

<h2>Unsupervised Learning</h2>
<p>Unsupervised learning finds hidden patterns in data without labeled responses.
Clustering algorithms group similar data points together. Dimensionality reduction
methods like PCA compress data while preserving structure. These techniques are
essential for exploratory data analysis and representation learning.</p>

<h2>Reinforcement Learning</h2>
<p>Reinforcement learning trains agents through reward signals. An agent interacts
with an environment, takes actions, and receives rewards or penalties. The goal is
to learn a policy that maximizes cumulative reward. Applications include game playing,
robotics, and recommendation systems.</p>

<h2>Deep Learning</h2>
<p>Deep learning uses neural networks with many layers to learn hierarchical
representations. Convolutional neural networks excel at image recognition.
Recurrent networks handle sequences. Transformers power modern NLP systems.
GPU acceleration makes training feasible at scale.</p>

<ul>
<li>Classification: assign inputs to discrete categories</li>
<li>Regression: predict continuous numerical values</li>
<li>Clustering: group similar examples without labels</li>
<li>Generation: create new data samples matching a distribution</li>
</ul>

<p>The success of machine learning depends on data quality, feature engineering,
model architecture, and regularization techniques. Cross-validation and held-out
test sets provide unbiased performance estimates. Hyperparameter tuning optimizes
model configuration for the given task and dataset.</p>
</body>
</html>
"""

_DEGRADED_HTML = b"""<!DOCTYPE html>
<html>
<head><title>Mostly Boilerplate Page</title></head>
<body>
<nav>
  <a href="/">Home</a> | <a href="/about">About</a> | <a href="/contact">Contact</a>
  | <a href="/products">Products</a> | <a href="/services">Services</a>
</nav>
<script>
  var _gaq = _gaq || [];
  _gaq.push(['_setAccount', 'UA-XXXXX-X']);
  document.addEventListener('DOMContentLoaded', function() {
    var nav = document.querySelector('nav');
    nav.classList.add('loaded');
    var footer = document.querySelector('footer');
    footer.style.display = 'block';
    setTimeout(function() { nav.style.opacity = 1; }, 100);
  });
  function trackClick(e) { _gaq.push(['_trackEvent', 'click', e.target.id]); }
  document.querySelectorAll('a').forEach(function(a) {
    a.addEventListener('click', trackClick);
  });
</script>
<footer>
  <p>Copyright 2024 Example Corp. All rights reserved.</p>
  <p>Privacy Policy | Terms of Service | Cookie Policy | Sitemap</p>
  <nav>
    <a href="/legal">Legal</a> | <a href="/privacy">Privacy</a>
  </nav>
</footer>
</body>
</html>
"""


def _make_pdf_bytes() -> bytes:
    """Generate a real PDF with text and a table using reportlab."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Neural Network Architecture Study", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "Abstract: This paper examines modern neural network architectures and "
        "their applications in natural language processing and computer vision. "
        "We compare transformer-based models against convolutional and recurrent "
        "approaches across multiple benchmark datasets.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("1. Introduction", styles["Heading1"]))
    story.append(Paragraph(
        "Neural networks have revolutionized machine learning over the past decade. "
        "The introduction of attention mechanisms and transformer architectures has "
        "enabled breakthroughs in language understanding, image recognition, and "
        "multi-modal learning. This study evaluates key design choices affecting "
        "model capacity, training efficiency, and downstream task performance. "
        "We analyze depth, width, attention heads, and positional encoding strategies.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("2. Model Comparison", styles["Heading1"]))
    story.append(Paragraph(
        "Table 1 summarizes the architectures evaluated in this study. Each model "
        "was trained on identical data splits to ensure fair comparison of intrinsic "
        "architectural properties rather than data or compute advantages.",
        styles["Normal"]
    ))
    story.append(Spacer(1, 0.1 * inch))

    table_data = [
        ["Model", "Parameters", "Layers", "Attention Heads", "BLEU Score"],
        ["Transformer-Base", "65M", "6", "8", "27.3"],
        ["Transformer-Large", "213M", "12", "16", "28.9"],
        ["BERT-Base", "110M", "12", "12", "N/A"],
        ["GPT-2 Medium", "345M", "24", "16", "N/A"],
        ["T5-Small", "60M", "6", "8", "26.1"],
    ]
    tbl = RLTable(table_data, colWidths=[1.5 * inch] * 5)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 0.1 * inch))

    story.append(Paragraph("3. Conclusion", styles["Heading1"]))
    story.append(Paragraph(
        "Our experiments demonstrate that larger transformer models achieve "
        "superior performance on translation and summarization tasks. However, "
        "efficiency considerations favour smaller models for deployment at scale. "
        "Future work will explore sparse attention and mixture-of-experts to "
        "combine quality with reduced computational cost.",
        styles["Normal"]
    ))

    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HTML_URL = "http://example.com/article"
_PDF_URL = "http://example.com/paper.pdf"
_DEGRADED_URL = "http://example.com/mostly-nav"

_PDF_BYTES: bytes = _make_pdf_bytes()  # generated once at module load


def _fake_fetch(url: str, config) -> FetchResult:
    """Return fixture FetchResult based on URL."""
    if url == _PDF_URL:
        return FetchResult(
            url_final=url,
            status_code=200,
            headers={"content-type": "application/pdf"},
            content_bytes=_PDF_BYTES,
            content_hash="pdf_hash_fixture",
            etag=None,
            last_modified=None,
        )
    elif url == _DEGRADED_URL:
        return FetchResult(
            url_final=url,
            status_code=200,
            headers={"content-type": "text/html; charset=utf-8"},
            content_bytes=_DEGRADED_HTML,
            content_hash="degraded_html_hash_fixture",
            etag=None,
            last_modified=None,
        )
    else:  # clean HTML
        return FetchResult(
            url_final=url,
            status_code=200,
            headers={"content-type": "text/html; charset=utf-8"},
            content_bytes=_CLEAN_HTML,
            content_hash="clean_html_hash_fixture",
            etag=None,
            last_modified=None,
        )


def _fake_embed(chunks, config):
    """Return zero-vector embeddings for all chunks."""
    return [(chunk, [0.0] * 1024) for chunk in chunks]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    return load_ckb_config()


@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main integration test
# ---------------------------------------------------------------------------

def test_multi_format_ingest(config, temp_dir, monkeypatch):
    """End-to-end integration: 3 URLs (clean HTML, PDF, degraded HTML).

    Assertions 1–9 from CP-10 spec.
    """
    monkeypatch.chdir(temp_dir)

    ckb_id = "ckb_cp10_test"
    urls = [_HTML_URL, _PDF_URL, _DEGRADED_URL]

    # ------------------------------------------------------------------ spies
    status_calls: list[tuple[str, str]] = []

    def _spy_update_status(conn, source_id, status, error_reason=None):
        status_calls.append((source_id, status))
        return _real_update_status(conn, source_id, status, error_reason)

    html_ladder_calls: list[str] = []
    pdf_ladder_calls: list[str] = []

    from rag.ingest import rescue_html, rescue_pdf
    _real_html_ladder = rescue_html.html_rescue_ladder
    _real_pdf_ladder = rescue_pdf.pdf_rescue_ladder

    def _spy_html_ladder(*args, **kwargs):
        html_ladder_calls.append("called")
        return _real_html_ladder(*args, **kwargs)

    def _spy_pdf_ladder(*args, **kwargs):
        pdf_ladder_calls.append("called")
        return _real_pdf_ladder(*args, **kwargs)

    # ------------------------------------------------------------------ run
    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False) as mock_grobid,
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.update_source_status", side_effect=_spy_update_status),
        patch("rag.ingest.pipeline.html_rescue_ladder", side_effect=_spy_html_ladder),
        patch("rag.ingest.pipeline.pdf_rescue_ladder", side_effect=_spy_pdf_ladder),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert") as mock_upsert,
    ):
        result = run_ingest(ckb_id, urls, config)

    # ---- Assertion 1: all 3 sources reach terminal status ----------------
    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    assert db_path.exists(), "SQLite DB not created"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    rows = conn.execute("SELECT url_original, status FROM source ORDER BY url_original").fetchall()
    assert len(rows) == 3, f"Expected 3 source rows, got {len(rows)}"

    statuses = {r["url_original"]: r["status"] for r in rows}
    terminal = {"done", "degraded", "failed"}
    for url, status in statuses.items():
        assert status in terminal, f"Source {url} has non-terminal status '{status}'"

    # ---- Assertion 2: at least 2 sources have chunk_count > 0 -----------
    chunk_rows = conn.execute("""
        SELECT s.url_original, COUNT(c.chunk_id) as cnt
        FROM source s
        LEFT JOIN doc d ON d.source_id = s.source_id
        LEFT JOIN chunk c ON c.doc_id = d.doc_id
        GROUP BY s.source_id
    """).fetchall()
    sources_with_chunks = [r["url_original"] for r in chunk_rows if r["cnt"] > 0]
    assert len(sources_with_chunks) >= 2, (
        f"Expected ≥2 sources with chunks, got {len(sources_with_chunks)}: "
        f"{[(r['url_original'], r['cnt']) for r in chunk_rows]}"
    )

    # ---- Assertion 3: Qdrant upsert called at least twice ----------------
    assert mock_upsert.call_count >= 2, (
        f"Expected QdrantStore.upsert ≥2 calls, got {mock_upsert.call_count}"
    )

    # ---- Assertion 4: metrics_source rows exist for all 3 sources --------
    metrics_rows = conn.execute("SELECT COUNT(*) FROM metrics_source").fetchone()[0]
    assert metrics_rows == 3, f"Expected 3 metrics_source rows, got {metrics_rows}"

    # ---- Assertion 5: PDF source routed through pdf_rescue_ladder --------
    assert len(pdf_ladder_calls) >= 1, (
        f"Expected pdf_rescue_ladder called ≥1 time, got {len(pdf_ladder_calls)}"
    )

    # ---- Assertion 6: HTML sources routed through html_rescue_ladder -----
    assert len(html_ladder_calls) >= 2, (
        f"Expected html_rescue_ladder called ≥2 times, got {len(html_ladder_calls)}"
    )

    # ---- Assertion 7: check_grobid_available called exactly once ---------
    assert mock_grobid.call_count == 1, (
        f"Expected check_grobid_available called once, got {mock_grobid.call_count}"
    )

    # ---- Assertion 8: BM25 docmap contains chunk IDs from ≥2 doc_id prefixes
    bm25_docmap_path = Path(temp_dir) / "ckb" / ckb_id / "indexes" / "bm25" / "bm25_docmap.json"
    assert bm25_docmap_path.exists(), "BM25 docmap not written"
    docmap = json.loads(bm25_docmap_path.read_text(encoding="utf-8"))
    assert len(docmap) > 0, "BM25 docmap is empty"

    # chunk_id format: chk_<doc_id_prefix>_NNNN — extract doc prefix
    # doc_id format: doc_<source_id_prefix>_vN — first two segments unique per doc
    def _doc_prefix(chunk_id: str) -> str:
        # e.g. "chk_abc123_0001" → "abc123"
        parts = chunk_id.split("_")
        return parts[1] if len(parts) >= 2 else chunk_id

    doc_prefixes = {_doc_prefix(cid) for cid in docmap}
    assert len(doc_prefixes) >= 2, (
        f"Expected chunk IDs from ≥2 distinct docs in BM25 docmap, "
        f"got {len(doc_prefixes)}: {doc_prefixes}"
    )

    # ---- Assertion 9: status transition order for successful sources -----
    # pipeline.py always writes update_source_status("done") for successful sources
    # regardless of quality tier; 'degraded' only lives in SourceResult, not the DB.
    terminal_rows = conn.execute(
        "SELECT source_id, status FROM source WHERE status = 'done'"
    ).fetchall()
    successful_source_ids = [r["source_id"] for r in terminal_rows]

    assert len(successful_source_ids) >= 2, (
        f"Expected ≥2 successful sources for status-order check, "
        f"got {len(successful_source_ids)}"
    )

    for source_id in successful_source_ids:
        source_statuses = [s for sid, s in status_calls if sid == source_id]
        for required in ("quality_eval", "chunking", "validating", "indexing"):
            assert required in source_statuses, (
                f"Status '{required}' missing for source {source_id}: {source_statuses}"
            )
        qi = source_statuses.index("quality_eval")
        ci = source_statuses.index("chunking")
        vi = source_statuses.index("validating")
        ii = source_statuses.index("indexing")
        assert qi < ci < vi < ii, (
            f"Status order wrong for {source_id}: {source_statuses}"
        )

    conn.close()


# ---------------------------------------------------------------------------
# Supplementary: verify IngestResult shape
# ---------------------------------------------------------------------------

def test_ingest_result_shape(config, temp_dir, monkeypatch):
    """IngestResult has correct fields and non-negative counts."""
    monkeypatch.chdir(temp_dir)

    ckb_id = "ckb_cp10_shape"
    urls = [_HTML_URL]

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, urls, config)

    assert result.ckb_id == ckb_id
    assert result.ingest_run_id != ""
    assert result.status in ("completed", "failed")
    assert result.sources_ok + result.sources_degraded + result.sources_failed == 1
    assert result.total_chunks >= 0
    assert result.total_time_ms >= 0


# ---------------------------------------------------------------------------
# Supplementary: content type routing
# ---------------------------------------------------------------------------

def test_content_type_routing_pdf_magic_bytes(config, temp_dir, monkeypatch):
    """PDF magic bytes (%PDF-) correctly routes to pdf_rescue_ladder."""
    monkeypatch.chdir(temp_dir)

    ckb_id = "ckb_cp10_routing"
    pdf_ladder_calls: list = []

    from rag.ingest import rescue_pdf
    _real_pdf = rescue_pdf.pdf_rescue_ladder

    def _spy_pdf(*args, **kwargs):
        pdf_ladder_calls.append("called")
        return _real_pdf(*args, **kwargs)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.pdf_rescue_ladder", side_effect=_spy_pdf),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_PDF_URL], config)

    assert len(pdf_ladder_calls) == 1, "PDF URL must route to pdf_rescue_ladder exactly once"


# ---------------------------------------------------------------------------
# _detect_content_type unit tests (routing cascade)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("headers,content_bytes,url,expected", [
    # Priority 1: Content-Type header wins regardless of bytes/URL
    ({"content-type": "application/pdf"}, b"<html>not a pdf</html>", "http://x.com/page", "pdf"),
    ({"content-type": "text/html; charset=utf-8"}, b"%PDF-1.4 fake", "http://x.com/paper.pdf", "html"),
    # Priority 2: magic bytes when no decisive header
    ({"content-type": "application/octet-stream"}, b"%PDF-1.4 content", "http://x.com/doc", "pdf"),
    ({}, b"%PDF-1.4 data here", "http://x.com/file", "pdf"),
    # Priority 3: URL extension fallback
    ({}, b"<html>content</html>", "http://x.com/report.pdf", "pdf"),
    ({}, b"<html>content</html>", "http://x.com/page.html", "html"),
    ({}, b"<html>content</html>", "http://x.com/page.htm", "html"),
    # Priority 4: default to html
    ({}, b"<html>content</html>", "http://x.com/noextension", "html"),
    ({}, b"", "http://x.com/empty", "html"),
    # Edge: URL extension case-insensitive
    ({}, b"some data", "http://x.com/REPORT.PDF", "pdf"),
    # Edge: exactly 5 bytes = %PDF- → triggers magic bytes
    ({}, b"%PDF-", "http://x.com/file", "pdf"),
    # Edge: 4 bytes — too short for magic bytes, no header, no extension → html
    ({}, b"%PDF", "http://x.com/file", "html"),
])
def test_detect_content_type(headers, content_bytes, url, expected):
    """_detect_content_type routing cascade: header > magic bytes > URL ext > default html."""
    fr = FetchResult(
        url_final=url,
        status_code=200,
        headers=headers,
        content_bytes=content_bytes,
        content_hash="x",
        etag=None,
        last_modified=None,
    )
    assert _detect_content_type(fr, url) == expected


# ---------------------------------------------------------------------------
# Fetch failure: all error types (parametrized)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("exc_class,expected_error", [
    (FetchTimeoutError, "fetch_timeout"),
    (FetchHTTPError, "fetch_http_error"),
    (FetchTooLargeError, "fetch_too_large"),
    (FetchBlockedSchemeError, "fetch_blocked_scheme"),
    (FetchError, "fetch_error"),
])
def test_fetch_failure_each_type(exc_class, expected_error, config, temp_dir, monkeypatch):
    """Each fetch exception type marks source failed with correct error_reason and creates metrics row."""
    monkeypatch.chdir(temp_dir)
    ckb_id = f"ckb_cp10_{expected_error}"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=exc_class(f"simulated {expected_error}")),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.sources_failed == 1, f"Expected sources_failed=1 for {expected_error}"
    assert result.sources_ok == 0
    assert result.sources_degraded == 0
    assert result.total_chunks == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute("SELECT status, error_reason FROM source").fetchone()
    assert src is not None, "Source row must exist even for fetch failures"
    assert src["status"] == "failed"
    assert src["error_reason"] == expected_error, (
        f"Expected error_reason='{expected_error}', got '{src['error_reason']}'"
    )

    # Metrics row must be written even on fetch failure
    met = conn.execute(
        "SELECT failure_reason, total_time_ms FROM metrics_source"
    ).fetchone()
    assert met is not None, "metrics_source row must exist for failed source"
    assert met["failure_reason"] == expected_error
    assert met["total_time_ms"] >= 0

    conn.close()


# ---------------------------------------------------------------------------
# Fetch failure: status call sequence must NOT include pipeline stages
# ---------------------------------------------------------------------------

def test_fetch_failure_no_pipeline_stages_in_status(config, temp_dir, monkeypatch):
    """A source that fails at fetch should never receive quality_eval/chunking/validating/indexing."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_fetch_status_spy"

    status_calls: list[tuple[str, str]] = []

    def _spy_status(conn, source_id, status, error_reason=None):
        status_calls.append((source_id, status))
        return _real_update_status(conn, source_id, status, error_reason)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=FetchTimeoutError("timeout")),
        patch("rag.ingest.pipeline.update_source_status", side_effect=_spy_status),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    statuses = [s for _, s in status_calls]
    assert "fetching" in statuses, "Must enter fetching stage"
    assert "failed" in statuses, "Must reach failed terminal"

    pipeline_stages = ("quality_eval", "chunking", "validating", "indexing")
    for forbidden in pipeline_stages:
        assert forbidden not in statuses, (
            f"Stage '{forbidden}' must not appear when source fails at fetch. "
            f"Got: {statuses}"
        )


# ---------------------------------------------------------------------------
# Mixed success + fetch failure in same run
# ---------------------------------------------------------------------------

def test_mixed_success_and_fetch_failure(config, temp_dir, monkeypatch):
    """One successful HTML + one fetch timeout: pipeline continues, stats correct."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_mixed"

    def _mixed_fetch(url, config):
        if url == _PDF_URL:
            raise FetchTimeoutError("timeout on pdf")
        return _fake_fetch(url, config)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_mixed_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert") as mock_upsert,
    ):
        result = run_ingest(ckb_id, [_HTML_URL, _PDF_URL], config)

    assert result.sources_ok + result.sources_degraded >= 1, (
        "Clean HTML should be successfully processed (OK or DEGRADED)"
    )
    assert result.sources_failed == 1, "PDF timeout should count as failed"
    assert result.total_chunks > 0, "HTML source should have produced chunks"
    assert result.status == "completed", "Run should complete when at least one source has chunks"

    # Qdrant only called for the HTML source
    assert mock_upsert.call_count >= 1

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    statuses = {
        r["url_original"]: r["status"]
        for r in conn.execute("SELECT url_original, status FROM source").fetchall()
    }
    assert statuses[_HTML_URL] in ("done", "degraded"), (
        f"HTML source should be done/degraded, got {statuses[_HTML_URL]}"
    )
    assert statuses[_PDF_URL] == "failed", (
        f"PDF source should be failed, got {statuses[_PDF_URL]}"
    )

    # Error reason on failed source is fetch_timeout
    pdf_src = conn.execute(
        "SELECT error_reason FROM source WHERE url_original = ?", (_PDF_URL,)
    ).fetchone()
    assert pdf_src["error_reason"] == "fetch_timeout"

    # 2 metrics rows (one per source)
    metrics_count = conn.execute("SELECT COUNT(*) FROM metrics_source").fetchone()[0]
    assert metrics_count == 2

    conn.close()


# ---------------------------------------------------------------------------
# Embed error handling
# ---------------------------------------------------------------------------

def test_embed_error_marks_source_failed(config, temp_dir, monkeypatch):
    """EmbedError at indexing stage marks source embed_error; chunks already in SQLite."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_embed_fail"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=EmbedError("GPU OOM")),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.sources_failed == 1
    assert result.sources_ok == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute("SELECT status, error_reason FROM source").fetchone()
    assert src["status"] == "failed"
    assert src["error_reason"] == "embed_error"

    met = conn.execute("SELECT failure_reason FROM metrics_source").fetchone()
    assert met["failure_reason"] == "embed_error"

    # Chunks ARE in SQLite (chunking succeeded before embed was attempted)
    chunk_count_db = conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0]
    assert chunk_count_db > 0, (
        "Chunks must be persisted to SQLite before embed is attempted; "
        "embed failure should not roll back chunk inserts"
    )

    conn.close()


# ---------------------------------------------------------------------------
# Qdrant ensure_collection failure → early abort
# ---------------------------------------------------------------------------

def test_qdrant_init_failure_aborts_run(config, temp_dir, monkeypatch):
    """Qdrant ensure_collection failure causes immediate abort before any source is processed."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_qdrant_init_fail"
    urls = [_HTML_URL, _PDF_URL]

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch.object(
            QdrantStore, "ensure_collection",
            side_effect=Exception("Qdrant connection refused")
        ),
    ):
        result = run_ingest(ckb_id, urls, config)

    assert result.status == "failed"
    assert result.sources_failed == len(urls), (
        "All URLs should count as failed when Qdrant init aborts the run"
    )
    assert result.total_chunks == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    # No source rows: loop never ran
    source_count = conn.execute("SELECT COUNT(*) FROM source").fetchone()[0]
    assert source_count == 0, "No sources should be inserted when Qdrant init fails"

    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row["build_status"] == "failed"

    run_row = conn.execute("SELECT status FROM ingest_run").fetchone()
    assert run_row["status"] == "failed"

    conn.close()


# ---------------------------------------------------------------------------
# Quality tier: clean HTML must yield OK
# ---------------------------------------------------------------------------

def test_clean_html_quality_not_failed(config, temp_dir, monkeypatch):
    """Clean well-structured HTML must produce quality_tier=OK or DEGRADED (never FAILED) in the doc table.

    Note: f_len is normalised against f_len_cap_chars=50000 chars, so a short fixture
    (~1350 chars extracted) yields f_len≈0.027 and may score below ok_threshold=0.55,
    resulting in DEGRADED. Both OK and DEGRADED are acceptable — FAILED is not.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_quality_ok"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    # Source must succeed (OK or DEGRADED), never fail entirely
    assert result.sources_ok + result.sources_degraded == 1, (
        f"Clean HTML must be processed successfully (OK or DEGRADED), got {result}"
    )
    assert result.sources_failed == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    doc = conn.execute("SELECT quality_tier, quality_score FROM doc").fetchone()
    assert doc is not None, "Doc row must exist"
    assert doc["quality_tier"] in ("OK", "DEGRADED"), (
        f"Expected quality_tier OK or DEGRADED for clean HTML, got '{doc['quality_tier']}'"
    )
    assert doc["quality_score"] is not None
    assert 0.0 <= doc["quality_score"] <= 1.0

    conn.close()


# ---------------------------------------------------------------------------
# CKB build_status transitions
# ---------------------------------------------------------------------------

def test_ckb_status_ready_after_successful_ingest(config, temp_dir, monkeypatch):
    """CKB build_status must be 'ready' when at least one source contributes chunks."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_ckb_ready"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.status == "completed"

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row is not None
    assert ckb_row["build_status"] == "ready", (
        f"CKB must be 'ready' after chunks produced, got '{ckb_row['build_status']}'"
    )
    conn.close()


def test_ckb_status_failed_when_all_sources_fail(config, temp_dir, monkeypatch):
    """CKB build_status must be 'failed' when zero total chunks are produced."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_ckb_all_fail"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=FetchTimeoutError("timeout")),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL, _PDF_URL], config)

    assert result.total_chunks == 0
    assert result.status == "failed"

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row["build_status"] == "failed"
    conn.close()


# ---------------------------------------------------------------------------
# Empty URL list
# ---------------------------------------------------------------------------

def test_empty_url_list(config, temp_dir, monkeypatch):
    """Empty URL list: all counts are zero, CKB is marked failed (no chunks)."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_empty_urls"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [], config)

    assert result.sources_ok == 0
    assert result.sources_degraded == 0
    assert result.sources_failed == 0
    assert result.total_chunks == 0
    assert result.status == "failed"  # No chunks → failed

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    source_count = conn.execute("SELECT COUNT(*) FROM source").fetchone()[0]
    assert source_count == 0

    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row["build_status"] == "failed"
    conn.close()


# ---------------------------------------------------------------------------
# ingest_run table: status and stats_json after completion
# ---------------------------------------------------------------------------

def test_ingest_run_status_and_stats_in_db(config, temp_dir, monkeypatch):
    """After run, ingest_run.status='completed' and stats_json contains all expected keys."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_run_db"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    run_row = conn.execute(
        "SELECT status, stats_json FROM ingest_run WHERE ingest_run_id = ?",
        (result.ingest_run_id,),
    ).fetchone()
    assert run_row is not None
    assert run_row["status"] == "completed"

    stats = json.loads(run_row["stats_json"])
    for key in ("sources_ok", "sources_degraded", "sources_failed", "total_chunks", "total_time_ms"):
        assert key in stats, f"stats_json missing '{key}'"
    assert stats["total_time_ms"] >= 0

    conn.close()


# ---------------------------------------------------------------------------
# metrics_source: timing fields populated for successful source
# ---------------------------------------------------------------------------

def test_metrics_timing_fields_populated(config, temp_dir, monkeypatch):
    """metrics_source must have chunk_count, extracted_chars, quality fields for a successful source."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_metrics_fields"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    met = conn.execute("""
        SELECT fetch_time_ms, parse_time_ms, chunk_time_ms,
               total_time_ms, chunk_count, extracted_chars,
               quality_tier, quality_score, failure_reason
        FROM metrics_source
    """).fetchone()

    assert met is not None
    assert met["total_time_ms"] >= 0
    assert met["chunk_count"] > 0, "Successful source must have chunk_count > 0 in metrics"
    assert met["extracted_chars"] > 0, "Successful source must record extracted_chars"
    assert met["quality_tier"] in ("OK", "DEGRADED"), (
        f"Successful source must have OK or DEGRADED quality_tier, got '{met['quality_tier']}'"
    )
    assert met["quality_score"] is not None
    assert met["failure_reason"] is None  # No failure for successful source

    conn.close()


# ---------------------------------------------------------------------------
# Degraded HTML: must not be quality_tier=OK
# ---------------------------------------------------------------------------

def test_degraded_html_not_ok_quality(config, temp_dir, monkeypatch):
    """Mostly-boilerplate HTML must not be classified as quality_tier=OK."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_degraded_quality"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_DEGRADED_URL], config)

    assert result.sources_ok == 0, (
        "Mostly-boilerplate HTML should not yield sources_ok=1"
    )

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute(
        "SELECT status FROM source WHERE url_original = ?", (_DEGRADED_URL,)
    ).fetchone()
    assert src["status"] in ("failed", "degraded"), (
        f"Degraded HTML should be 'failed' or 'degraded', got '{src['status']}'"
    )
    conn.close()


# ---------------------------------------------------------------------------
# Duplicate URL in list: no crash, IngestResult valid
# ---------------------------------------------------------------------------

def test_duplicate_url_no_crash(config, temp_dir, monkeypatch):
    """Passing the same URL twice must not crash run_ingest; IngestResult is valid."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_dup_url"
    urls = [_HTML_URL, _HTML_URL]  # same URL twice

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, urls, config)

    # Must not raise; IngestResult fields must be valid types
    assert isinstance(result.sources_ok, int)
    assert isinstance(result.sources_failed, int)
    assert isinstance(result.total_chunks, int)
    assert result.sources_ok + result.sources_degraded + result.sources_failed == len(urls)
    assert result.ingest_run_id != ""


# ---------------------------------------------------------------------------
# Full pipeline status sequence for a successful source (isolated)
# ---------------------------------------------------------------------------

def test_successful_source_full_status_sequence(config, temp_dir, monkeypatch):
    """A source that processes fully must visit quality_eval→chunking→validating→indexing→done."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_full_status"

    status_calls: list[tuple[str, str]] = []

    def _spy_status(conn, source_id, status, error_reason=None):
        status_calls.append((source_id, status))
        return _real_update_status(conn, source_id, status, error_reason)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch("rag.ingest.pipeline.update_source_status", side_effect=_spy_status),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    all_statuses = [s for _, s in status_calls]

    # All required stages must appear
    for required in ("fetching", "parsing", "quality_eval", "chunking", "validating", "indexing"):
        assert required in all_statuses, (
            f"Stage '{required}' missing from status sequence: {all_statuses}"
        )

    # Terminal status must be 'done': pipeline.py calls update_source_status("done")
    # for all successful sources. Quality-based 'degraded' lives in SourceResult only.
    assert all_statuses[-1] == "done", (
        f"Final status written to DB must be 'done', got '{all_statuses[-1]}'"
    )

    # Strict ordering: quality_eval < chunking < validating < indexing
    qi = all_statuses.index("quality_eval")
    ci = all_statuses.index("chunking")
    vi = all_statuses.index("validating")
    ii = all_statuses.index("indexing")
    assert qi < ci < vi < ii, (
        f"Stage ordering violated: quality_eval={qi}, chunking={ci}, "
        f"validating={vi}, indexing={ii}"
    )


# ---------------------------------------------------------------------------
# Playwright check called exactly once per run
# ---------------------------------------------------------------------------

def test_playwright_check_called_once(config, temp_dir, monkeypatch):
    """check_playwright_available must be called exactly once per ingest run (not per URL)."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_playwright_once"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False) as mock_pw,
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL, _HTML_URL], config)

    assert mock_pw.call_count == 1, (
        f"check_playwright_available must be called once per run (not per URL), "
        f"got {mock_pw.call_count}"
    )


# ---------------------------------------------------------------------------
# parse_error: rescue ladder returns zero elements (all parsers crashed)
# ---------------------------------------------------------------------------

def test_parse_error_marks_source_failed(config, temp_dir, monkeypatch):
    """html_rescue_ladder returning step_succeeded=0 marks source 'parse_error'."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_parse_error"

    from rag.ingest.rescue_html import RescueResult

    all_parsers_crashed = RescueResult(
        step_succeeded=0,       # 0 = every rescue step threw an exception
        parser_used="none",
        elements=[],
        viable=False,
        rendered_used=False,
        time_budget_hit=False,
    )

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.html_rescue_ladder", return_value=all_parsers_crashed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.sources_failed == 1
    assert result.sources_ok == 0
    assert result.sources_degraded == 0
    assert result.total_chunks == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute("SELECT status, error_reason FROM source").fetchone()
    assert src is not None, "Source row must exist even after parse_error"
    assert src["status"] == "failed"
    assert src["error_reason"] == "parse_error", (
        f"Expected error_reason='parse_error', got '{src['error_reason']}'"
    )

    met = conn.execute(
        "SELECT failure_reason, chunk_count FROM metrics_source"
    ).fetchone()
    assert met is not None, "metrics_source row must be written for parse_error"
    assert met["failure_reason"] == "parse_error"
    assert met["chunk_count"] == 0

    conn.close()


# ---------------------------------------------------------------------------
# viability_failed: rescue ladder ran but all steps failed viability check
# ---------------------------------------------------------------------------

def test_viability_failed_marks_source_failed(config, temp_dir, monkeypatch):
    """html_rescue_ladder returning viable=False with step_succeeded>0 marks source 'viability_failed'."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_viability_failed"

    from rag.ingest.rescue_html import RescueResult

    # step_succeeded=2 means trafilatura ran but text was too short / non-viable
    non_viable = RescueResult(
        step_succeeded=2,
        parser_used="trafilatura",
        elements=[],
        viable=False,
        rendered_used=False,
        time_budget_hit=False,
    )

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.html_rescue_ladder", return_value=non_viable),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.sources_failed == 1
    assert result.sources_ok == 0
    assert result.sources_degraded == 0
    assert result.total_chunks == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute("SELECT status, error_reason FROM source").fetchone()
    assert src["status"] == "failed"
    assert src["error_reason"] == "viability_failed", (
        f"Expected error_reason='viability_failed', got '{src['error_reason']}'"
    )

    met = conn.execute(
        "SELECT failure_reason, quality_tier FROM metrics_source"
    ).fetchone()
    assert met is not None
    assert met["failure_reason"] == "viability_failed"
    # quality_tier is written as FAILED when viability check fails
    assert met["quality_tier"] == "FAILED"

    conn.close()


# ---------------------------------------------------------------------------
# qdrant_error: upsert failure (distinct from ensure_collection failure)
# ---------------------------------------------------------------------------

def test_qdrant_upsert_error_marks_source_failed(config, temp_dir, monkeypatch):
    """QdrantStore.upsert() failure marks source 'qdrant_error'; chunks remain in SQLite."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_qdrant_upsert_err"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert", side_effect=Exception("Qdrant write failed")),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    assert result.sources_failed == 1
    assert result.sources_ok == 0
    assert result.sources_degraded == 0

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    src = conn.execute("SELECT status, error_reason FROM source").fetchone()
    assert src["status"] == "failed"
    assert src["error_reason"] == "qdrant_error", (
        f"Expected error_reason='qdrant_error', got '{src['error_reason']}'"
    )

    met = conn.execute(
        "SELECT failure_reason, chunk_count FROM metrics_source"
    ).fetchone()
    assert met is not None
    assert met["failure_reason"] == "qdrant_error"

    # Chunking and SQLite insert (step 9) precede Qdrant upsert (step 12).
    # Chunks must survive in SQLite even when Qdrant upsert fails.
    chunk_count_db = conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0]
    assert chunk_count_db > 0, (
        "Chunks must be in SQLite before Qdrant upsert is attempted; "
        "upsert failure must not roll them back"
    )
    # chunk_count in metrics also reflects the chunks that were processed
    assert met["chunk_count"] > 0, (
        "metrics_source.chunk_count must reflect chunks produced before upsert failure"
    )

    conn.close()


# ---------------------------------------------------------------------------
# BM25 index is loadable and queryable after run (not just file-existence)
# ---------------------------------------------------------------------------

def test_bm25_loadable_and_queryable_after_run(config, temp_dir, monkeypatch):
    """BM25 index written during run must load cleanly and return ranked results."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_bm25_query"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    store = BM25Store(ckb_id, config.runtime, cache_root="ckb")
    store.load()  # must not raise

    # Query a term guaranteed to appear in _CLEAN_HTML
    results = store.query("machine learning", top_k=10)

    assert len(results) > 0, "BM25 query must return at least one result"
    for chunk_id, score in results:
        assert isinstance(chunk_id, str), f"chunk_id must be str, got {type(chunk_id)}"
        assert isinstance(score, float), f"score must be float, got {type(score)}"
        assert score >= 0.0, f"BM25 score must be non-negative, got {score}"

    # With a single-document corpus every token appears in most/all chunks,
    # so IDF ≈ 0 and BM25 scores are 0.0 — that is correct BM25 behaviour.
    # The contract here is: load() doesn't raise, query() returns typed (str, float)
    # tuples, and scores are non-negative. Score > 0 is only guaranteed with a
    # multi-document corpus (tested end-to-end in CP-14).


# ---------------------------------------------------------------------------
# Metadata denorm: chunk.metadata_json must contain all 10 denormalized fields
# ---------------------------------------------------------------------------

def test_chunk_metadata_denorm_fields_present(config, temp_dir, monkeypatch):
    """After successful ingest, every chunk.metadata_json must contain denormalized doc/source fields."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_denorm_fields"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    rows = conn.execute("SELECT chunk_id, metadata_json FROM chunk").fetchall()
    assert len(rows) > 0, "No chunks in SQLite after successful ingest"

    # Per ADR-0004 D1: these 8 fields (of 10) must always be non-null/non-empty
    required_fields = [
        "source_id", "doc_quality_score", "doc_quality_tier",
        "token_estimate", "doc_version", "url_final",
        "doc_type", "language",
    ]

    for row in rows:
        assert row["metadata_json"] is not None, (
            f"chunk {row['chunk_id']} has NULL metadata_json"
        )
        meta = json.loads(row["metadata_json"])

        for field in required_fields:
            assert field in meta, (
                f"chunk {row['chunk_id']} missing '{field}' in metadata_json. "
                f"Present keys: {sorted(meta.keys())}"
            )

        # Semantic spot-checks on the first chunk only (avoid repeating per-row)
        if row == rows[0]:
            assert meta["doc_quality_tier"] in ("OK", "DEGRADED"), (
                f"doc_quality_tier must be OK or DEGRADED, got '{meta['doc_quality_tier']}'"
            )
            assert isinstance(meta["doc_quality_score"], float), (
                f"doc_quality_score must be float, got {type(meta['doc_quality_score'])}"
            )
            assert isinstance(meta["token_estimate"], int) and meta["token_estimate"] > 0, (
                f"token_estimate must be positive int, got {meta['token_estimate']}"
            )
            assert isinstance(meta["url_final"], str) and "example.com" in meta["url_final"], (
                f"url_final must contain the ingested domain, got '{meta['url_final']}'"
            )
            assert meta["doc_version"] == 1, (
                f"First ingest must be doc_version=1, got {meta['doc_version']}"
            )

    conn.close()


# ---------------------------------------------------------------------------
# BM25 build failure is non-fatal (spec: log warning, do not fail the run)
# ---------------------------------------------------------------------------

def test_bm25_build_failure_is_nonfatal(config, temp_dir, monkeypatch):
    """BM25Store.build() raising must not fail the ingest run or CKB status.

    Per CP-06 spec: 'If BM25 build fails and there are chunks, log warning
    but don't fail the run — BM25 is a soft dependency for Phase 2.'
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_bm25_fail"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
        patch.object(BM25Store, "build", side_effect=Exception("BM25 index corrupted")),
    ):
        result = run_ingest(ckb_id, [_HTML_URL], config)

    # BM25 failure must not propagate to the run status
    assert result.status == "completed", (
        f"BM25 failure must not fail the run; got status='{result.status}'"
    )
    assert result.total_chunks > 0, "Chunks must be in SQLite despite BM25 failure"
    assert result.sources_ok + result.sources_degraded >= 1

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    # CKB must be ready because chunks exist — BM25 failure is non-fatal
    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row["build_status"] == "ready", (
        f"CKB must be 'ready' (chunks exist) even when BM25 fails; "
        f"got '{ckb_row['build_status']}'"
    )

    run_row = conn.execute("SELECT status FROM ingest_run").fetchone()
    assert run_row["status"] == "completed"

    conn.close()


# ---------------------------------------------------------------------------
# Cross-source qdrant_error isolation: source N+1 still processes
# ---------------------------------------------------------------------------

def test_qdrant_upsert_failure_does_not_block_next_source(config, temp_dir, monkeypatch):
    """QdrantStore.upsert() failure on source 1 must not prevent source 2 from processing.

    The orchestrator catches per-source exceptions and continues to the next URL.
    This test verifies that the catch-and-continue path works for Qdrant failures
    specifically (not just fetch failures as tested in test_mixed_success_and_fetch_failure).
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_qdrant_isolation"

    call_count = {"n": 0}

    def _fail_first_then_succeed(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise Exception("Qdrant write failed on first source")
        # second call: no-op (success)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert", side_effect=_fail_first_then_succeed),
    ):
        result = run_ingest(ckb_id, [_HTML_URL, _PDF_URL], config)

    assert result.sources_failed >= 1, "First source must count as failed (qdrant_error)"
    assert result.sources_ok + result.sources_degraded >= 1, (
        "Second source must succeed despite first source's qdrant_error"
    )
    assert result.status == "completed", (
        "Run must complete when at least one source contributes chunks"
    )

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    statuses = {
        r["url_original"]: r["status"]
        for r in conn.execute("SELECT url_original, status FROM source").fetchall()
    }
    assert statuses[_HTML_URL] == "failed", (
        f"HTML source (first) must be failed, got '{statuses[_HTML_URL]}'"
    )
    assert statuses[_PDF_URL] in ("done", "degraded"), (
        f"PDF source (second) must be done/degraded, got '{statuses[_PDF_URL]}'"
    )

    # Error reason for failed source
    html_src = conn.execute(
        "SELECT error_reason FROM source WHERE url_original = ?", (_HTML_URL,)
    ).fetchone()
    assert html_src["error_reason"] == "qdrant_error"

    # 2 metrics rows — one per source, including the failed one
    metrics_count = conn.execute("SELECT COUNT(*) FROM metrics_source").fetchone()[0]
    assert metrics_count == 2

    conn.close()


# ---------------------------------------------------------------------------
# Raw cache files written to disk (architecture §4.3)
# ---------------------------------------------------------------------------

def test_raw_cache_files_written_to_disk(config, temp_dir, monkeypatch):
    """After a successful fetch, basic_response.bin and headers.json must exist on disk.

    Verifies architecture §4.3: ckb/{ckb_id}/raw/{source_id}/basic_response.bin
    and headers.json are written by cache.py during Stage 1.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_cache_disk"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    # Resolve source_id from DB (deterministic: sha256(canonical_url)[:12])
    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row
    source_id = conn.execute("SELECT source_id FROM source").fetchone()["source_id"]
    conn.close()

    raw_dir = Path(temp_dir) / "ckb" / ckb_id / "raw" / source_id
    assert (raw_dir / "basic_response.bin").exists(), (
        f"basic_response.bin missing at {raw_dir}"
    )
    assert (raw_dir / "headers.json").exists(), (
        f"headers.json missing at {raw_dir}"
    )
    # Sanity: bin file contains the HTML bytes we fed in
    assert (raw_dir / "basic_response.bin").read_bytes() == _CLEAN_HTML


# ---------------------------------------------------------------------------
# Individual stage timing fields are non-negative (metrics_source completeness)
# ---------------------------------------------------------------------------

def test_metrics_individual_stage_timings_nonnegative(config, temp_dir, monkeypatch):
    """metrics_source must record non-negative ms values for every major pipeline stage.

    Complements test_metrics_timing_fields_populated which only checks total_time_ms
    and chunk_count. This test verifies fetch_time_ms, parse_time_ms, chunk_time_ms
    are all populated and non-negative, and that total_time_ms >= fetch_time_ms.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_stage_timings"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    met = conn.execute("""
        SELECT fetch_time_ms, parse_time_ms, chunk_time_ms, total_time_ms
        FROM metrics_source
    """).fetchone()
    assert met is not None

    for field in ("fetch_time_ms", "parse_time_ms", "chunk_time_ms", "total_time_ms"):
        assert met[field] is not None, f"metrics_source.{field} must not be NULL"
        assert met[field] >= 0, (
            f"metrics_source.{field} must be non-negative, got {met[field]}"
        )

    # total must encompass at least the fetch stage
    assert met["total_time_ms"] >= met["fetch_time_ms"], (
        f"total_time_ms ({met['total_time_ms']}) must be >= fetch_time_ms ({met['fetch_time_ms']})"
    )

    conn.close()


# ---------------------------------------------------------------------------
# Doc row field completeness after successful ingest
# ---------------------------------------------------------------------------

def test_doc_row_fields_populated(config, temp_dir, monkeypatch):
    """After successful ingest, the doc row must have all key fields set correctly."""
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp10_doc_row_fields"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        run_ingest(ckb_id, [_HTML_URL], config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    doc = conn.execute("""
        SELECT doc_id, source_id, ckb_id, version, active,
               language, doc_type, parser_used, quality_tier, quality_score
        FROM doc
    """).fetchone()
    assert doc is not None, "Doc row must exist after successful ingest"

    assert doc["ckb_id"] == ckb_id
    assert doc["version"] == 1, f"First ingest must be version=1, got {doc['version']}"
    assert doc["active"] == 1, "Doc must be active=1 after first ingest"
    assert doc["language"] not in (None, ""), "language must be set (non-null, non-empty)"
    assert doc["doc_type"] not in (None, ""), "doc_type must be set (non-null, non-empty)"
    assert doc["parser_used"] not in (None, ""), "parser_used must be set (non-null, non-empty)"
    assert doc["quality_tier"] in ("OK", "DEGRADED"), (
        f"quality_tier must be OK or DEGRADED, got '{doc['quality_tier']}'"
    )
    assert doc["quality_score"] is not None
    assert 0.0 <= doc["quality_score"] <= 1.0

    # doc_id and source_id must be correctly linked
    source_row = conn.execute(
        "SELECT source_id FROM source WHERE source_id = ?", (doc["source_id"],)
    ).fetchone()
    assert source_row is not None, (
        f"doc.source_id '{doc['source_id']}' has no matching row in source table"
    )

    conn.close()
