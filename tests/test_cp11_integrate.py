"""Integration: CP-10 + CP-11 = CP-01 through CP-11 full smoke path.

test_cp10_integrate.py already proves CP-01→CP-10 end-to-end.
This file adds the CP-11 layer on top:

  CP-11 additions under test:
  (a) Pipeline stages: 'dedup' and 'boilerplate' appear in status transitions.
  (b) Timing fields: dedup_time_ms and boilerplate_time_ms land in metrics_source.
  (c) Dedup flags: duplicate_of_chunk_id set in SQLite for near-dup chunks (within doc).
  (d) Boilerplate flags: boilerplate_flag set in SQLite after 5+ prior docs share text.
  (e) Embedder exclusion: Qdrant receives only canonical + non-boilerplate chunks.

Mocking strategy (mirrors test_cp10_integrate.py):
  basic_fetch                    → patched (fixture bytes, no real HTTP)
  embed_chunks                   → patched with fake vectors for (a)(b)(c)(d)
  rag.index.embedder.httpx.Client → patched for (e) so real embed_chunks logic runs
  QdrantStore.upsert / ensure_collection → no-op / spy
  check_grobid_available / check_playwright_available → patched False
  deduplicate_chunks, suppress_boilerplate, BM25Store → REAL (pure Python)
"""

import json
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
from rag.ingest.orchestrator import run_ingest
from rag.models.fetch import FetchResult

# ---------------------------------------------------------------------------
# Reused HTML/PDF fixtures (same as test_cp10_integrate.py)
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


def _make_pdf_bytes() -> bytes:
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Neural Network Architecture Study", styles["Title"]),
        Spacer(1, 0.2 * inch),
        Paragraph(
            "Abstract: This paper examines modern neural network architectures and "
            "their applications in natural language processing and computer vision. "
            "We compare transformer-based models against convolutional and recurrent "
            "approaches across multiple benchmark datasets.",
            styles["Normal"],
        ),
        Spacer(1, 0.1 * inch),
        Paragraph("1. Introduction", styles["Heading1"]),
        Paragraph(
            "Neural networks have revolutionized machine learning over the past decade. "
            "The introduction of attention mechanisms and transformer architectures has "
            "enabled breakthroughs in language understanding, image recognition, and "
            "multi-modal learning. This study evaluates key design choices affecting "
            "model capacity, training efficiency, and downstream task performance. "
            "We analyze depth, width, attention heads, and positional encoding strategies.",
            styles["Normal"],
        ),
        Spacer(1, 0.1 * inch),
        Paragraph("2. Conclusion", styles["Heading1"]),
        Paragraph(
            "Our experiments demonstrate that larger transformer models achieve "
            "superior performance on translation and summarization tasks. However, "
            "efficiency considerations favour smaller models for deployment at scale.",
            styles["Normal"],
        ),
    ]
    doc.build(story)
    return buf.getvalue()


_PDF_BYTES: bytes = _make_pdf_bytes()

# ---------------------------------------------------------------------------
# Near-duplicate HTML fixture  (CP-11 dedup test)
#
# Two paragraphs that differ in ONE word: "accelerated" vs "improved".
# Each paragraph is ~1625 chars (~406 tokens).
# Together ~3250 chars (>max_tokens*4 = 3200 chars), so the chunker MUST
# produce separate chunks for them regardless of heading-flush behaviour.
# ---------------------------------------------------------------------------

_NDP_SENT1 = (
    "The transformer architecture revolutionized natural language processing by "
    "introducing self-attention that allows every token to attend to every other "
    "token in the sequence simultaneously, capturing both local syntactic patterns "
    "and long-range semantic relationships without sequential processing constraints. "
)
_NDP_SENT2 = (
    "The multi-head attention mechanism enables the model to jointly attend to "
    "information from different representation subspaces at different positions, "
    "providing richer contextual representations than any single attention head "
    "could capture alone, which has proven essential for handling the full diversity "
    "of linguistic phenomena present in natural language text across domains. "
)
_NDP_SENT3 = (
    "Residual connections and layer normalization stabilize training across the deep "
    "stack of transformer blocks by ensuring smooth gradient flow and preventing the "
    "vanishing gradient problem that plagued earlier deep architectures, while "
    "position-wise feed-forward networks add nonlinear expressive capacity at each "
    "sequence position independently of the attention sub-layer outputs. "
)
_NDP_SENT4_A = (
    "Pre-training on massive corpora followed by fine-tuning has accelerated "
    "convergence and established the transformer as the dominant backbone for "
    "sequence modelling in both academic research and large-scale industry deployments. "
)
_NDP_SENT4_B = (
    "Pre-training on massive corpora followed by fine-tuning has improved "
    "convergence and established the transformer as the dominant backbone for "
    "sequence modelling in both academic research and large-scale industry deployments. "
)
_NDP_SENT5 = (
    "Applications spanning machine translation, abstractive summarisation, "
    "open-domain question answering, code generation, image captioning, and "
    "speech recognition have all demonstrated substantial quality improvements "
    "following the adoption of transformer-based architectures as the standard "
    "backbone for sequence modelling in modern AI systems and production pipelines. "
)

_NDP_PARA_A = _NDP_SENT1 + _NDP_SENT2 + _NDP_SENT3 + _NDP_SENT4_A + _NDP_SENT5
_NDP_PARA_B = _NDP_SENT1 + _NDP_SENT2 + _NDP_SENT3 + _NDP_SENT4_B + _NDP_SENT5

# The "Broader Context" section is intentionally omitted.
# With only Para A and Para B present, the chunker produces exactly 2 chunks:
#   chunk0 = Para A alone   (406 tokens)
#   chunk1 = Para B alone   (406 tokens)
# If the context paragraphs were included they would merge with Para B into a
# single 766-token chunk, making chunk1's token bag different enough from
# chunk0's that SimHash Hamming > threshold → dedup would not fire.
_NEAR_DUP_HTML = f"""<!DOCTYPE html>
<html>
<head><title>Transformer Architecture Analysis</title></head>
<body>
<h1>Transformer Architecture Analysis</h1>
<h2>Variant Alpha</h2>
<p>{_NDP_PARA_A}</p>
<h2>Variant Beta</h2>
<p>{_NDP_PARA_B}</p>
</body>
</html>
""".encode("utf-8")

# ---------------------------------------------------------------------------
# Boilerplate HTML fixtures  (CP-11 boilerplate test)
#
# Each of 6 pages has:
#   - unique_content: 5 paragraphs × ~400 chars (≈500 tokens total)
#   - boilerplate paragraph: ~1400 chars (≈350 tokens)
#
# Total per page: ≈850 tokens > max_tokens(800).
# Therefore, when the boilerplate paragraph arrives, the unique-content buffer
# is flushed first (adding it would exceed max_tokens), and the boilerplate
# becomes a standalone chunk — identical text_norm across all 6 pages.
#
# After 5 prior pages are processed, the 6th page's boilerplate chunk is
# flagged because freq(boilerplate_text) = 5 >= min_docs_floor(5).
# ---------------------------------------------------------------------------

_UNIQUE_SENT = (
    "Information retrieval systems have evolved from Boolean keyword search to "
    "sophisticated semantic understanding architectures that leverage transformer "
    "embeddings and approximate nearest-neighbour algorithms to retrieve documents "
    "by meaning rather than literal keyword overlap, enabling more accurate and "
    "contextually appropriate results for complex natural language queries. "
)  # ~375 chars

_BOILERPLATE_POLICY = (
    "Cookie and Data Privacy Notice: "
    "This website uses browser cookies, local storage, web beacons, and related "
    "tracking technologies operated by us and our authorised third-party partners "
    "to deliver core functionality, personalise your experience, analyse traffic "
    "patterns, serve interest-based advertisements, measure campaign performance, "
    "and support fraud prevention and security operations across all digital "
    "properties operated by our organisation and its subsidiaries. "
    "By continuing to use this site you expressly consent to the placement of "
    "cookies and the processing of your data as described in our Privacy Policy, "
    "which covers data categories collected, legal bases for processing, retention "
    "periods, international data transfers, and your rights as a data subject "
    "under applicable regulations including the General Data Protection Regulation, "
    "the California Consumer Privacy Act, the UK Data Protection Act 2018, and "
    "other relevant data protection frameworks applicable in your jurisdiction. "
    "You may withdraw consent at any time, access a copy of your personal data, "
    "request correction of inaccurate information, or request erasure subject to "
    "applicable legal retention requirements, by contacting our Data Protection "
    "Officer through the dedicated form linked in the legal section of our website. "
    "Cookie preferences can also be managed through your browser settings or our "
    "consent management platform accessible via the Privacy Settings link located "
    "in the footer navigation of every page on this website."
)  # ~1400 chars ≈ 350 tokens


def _boilerplate_page(n: int) -> bytes:
    """HTML page with 5 unique paragraphs + 1 boilerplate paragraph."""
    unique_paras = "\n".join(
        f"<p>{_UNIQUE_SENT} Document {n}, section {j}, covers index structures, "
        f"query expansion, relevance feedback, and evaluation metrics in detail.</p>"
        for j in range(1, 6)
    )
    return f"""<!DOCTYPE html>
<html>
<head><title>Information Retrieval Systems Document {n}</title></head>
<body>
<h1>Information Retrieval Systems Document {n}</h1>
{unique_paras}
<h2>Site Policies</h2>
<p>{_BOILERPLATE_POLICY}</p>
</body>
</html>""".encode("utf-8")


# ---------------------------------------------------------------------------
# URL constants
# ---------------------------------------------------------------------------

_HTML_URL = "http://example.com/article"
_PDF_URL = "http://example.com/paper.pdf"
_NEAR_DUP_URL = "http://example.com/near-dup-doc"
_BOILERPLATE_URLS = [f"http://example.com/bp-page-{i}" for i in range(1, 7)]

# ---------------------------------------------------------------------------
# Fake fetch / embed helpers
# ---------------------------------------------------------------------------


def _fake_fetch(url: str, config) -> FetchResult:
    """Route fixture bytes by URL pattern."""
    if url == _PDF_URL:
        content, ctype = _PDF_BYTES, {"content-type": "application/pdf"}
        chash = "pdf_hash_fixture"
    elif url == _NEAR_DUP_URL:
        content, ctype = _NEAR_DUP_HTML, {"content-type": "text/html; charset=utf-8"}
        chash = "near_dup_hash_fixture"
    elif url.startswith("http://example.com/bp-page-"):
        n = int(url.split("-")[-1])
        content = _boilerplate_page(n)
        ctype = {"content-type": "text/html; charset=utf-8"}
        chash = f"bp_page_{n}_hash"
    else:  # clean HTML
        content, ctype = _CLEAN_HTML, {"content-type": "text/html; charset=utf-8"}
        chash = "clean_html_hash_fixture"
    return FetchResult(
        url_final=url,
        status_code=200,
        headers=ctype,
        content_bytes=content,
        content_hash=chash,
        etag=None,
        last_modified=None,
    )


def _fake_embed(chunks, config):
    """Return zero-vector embeddings for all eligible chunks (mirrors real skip logic)."""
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
# Test 1 — Full CP-01→CP-11 smoke path
# ---------------------------------------------------------------------------


def test_full_pipeline_cp01_to_cp11(config, temp_dir, monkeypatch):
    """End-to-end smoke: 3 URLs (clean HTML + PDF + near-dup HTML).

    Verifies all 11 checkpoints are exercised in a single run_ingest call.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp11_smoke"
    urls = [_HTML_URL, _PDF_URL, _NEAR_DUP_URL]

    status_calls: list[tuple[str, str]] = []

    def _spy_status(conn, source_id, status, error_reason=None):
        status_calls.append((source_id, status))
        return _real_update_status(conn, source_id, status, error_reason)

    pdf_ladder_calls: list = []
    from rag.ingest import rescue_pdf
    _real_pdf = rescue_pdf.pdf_rescue_ladder

    def _spy_pdf(*a, **kw):
        pdf_ladder_calls.append("called")
        return _real_pdf(*a, **kw)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch("rag.ingest.pipeline.update_source_status", side_effect=_spy_status),
        patch("rag.ingest.pipeline.pdf_rescue_ladder", side_effect=_spy_pdf),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert") as mock_upsert,
    ):
        result = run_ingest(ckb_id, urls, config)

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    assert db_path.exists(), "SQLite DB not created"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    # --- CP-01: all 9 tables exist ---
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    for tbl in ("ckb", "ingest_run", "source", "doc", "chunk",
                "edge", "metrics_source", "session", "turn_trace"):
        assert tbl in tables, f"Table '{tbl}' missing (CP-01)"

    # --- CP-02: source rows have canonical_url and content_hash ---
    src_rows = conn.execute(
        "SELECT canonical_url, content_hash FROM source"
    ).fetchall()
    assert len(src_rows) == 3
    for row in src_rows:
        assert row["canonical_url"] not in (None, ""), "canonical_url must be set (CP-02)"
        assert row["content_hash"] not in (None, ""), "content_hash must be set (CP-02)"

    # --- CP-03: doc rows exist with quality_tier ---
    doc_rows = conn.execute(
        "SELECT quality_tier, quality_score, language FROM doc"
    ).fetchall()
    assert len(doc_rows) >= 1, "At least 1 doc row expected (CP-03)"
    for row in doc_rows:
        assert row["quality_tier"] in ("OK", "DEGRADED", "FAILED"), (
            f"Unexpected quality_tier: {row['quality_tier']} (CP-03)"
        )

    # --- CP-04: chunk rows exist with correct ID format ---
    import re
    chunk_rows = conn.execute("SELECT chunk_id FROM chunk").fetchall()
    assert len(chunk_rows) > 0, "No chunks produced (CP-04)"
    # Actual format: chk_{hex}_{version}_{index:04d}
    # e.g. chk_40039d8f8fae_001_0000 — underscores appear in the middle segments.
    chunk_id_pattern = re.compile(r"^chk_[a-z0-9_]+_\d{4}$")
    for row in chunk_rows:
        assert chunk_id_pattern.match(row["chunk_id"]), (
            f"chunk_id '{row['chunk_id']}' does not match expected format (CP-04)"
        )

    # --- CP-05: Qdrant upsert called; BM25 docmap loadable ---
    assert mock_upsert.call_count >= 1, "QdrantStore.upsert never called (CP-05)"
    bm25_docmap = Path(temp_dir) / "ckb" / ckb_id / "indexes" / "bm25" / "bm25_docmap.json"
    assert bm25_docmap.exists(), "BM25 docmap not written (CP-05)"
    docmap_data = json.loads(bm25_docmap.read_text(encoding="utf-8"))
    assert len(docmap_data) > 0, "BM25 docmap is empty (CP-05)"

    # --- CP-06: IngestResult shape; CKB status ready ---
    assert result.ckb_id == ckb_id
    assert result.ingest_run_id != ""
    assert result.status in ("completed", "failed")
    assert result.total_chunks > 0, "No chunks in IngestResult (CP-06)"
    assert result.total_time_ms >= 0

    ckb_row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id = ?", (ckb_id,)
    ).fetchone()
    assert ckb_row["build_status"] == "ready", (
        f"CKB build_status must be 'ready', got '{ckb_row['build_status']}' (CP-06)"
    )

    run_row = conn.execute("SELECT status FROM ingest_run").fetchone()
    assert run_row["status"] == "completed", "ingest_run status must be completed (CP-06)"

    # --- CP-07: pipeline stage order for successful sources ---
    done_sources = conn.execute(
        "SELECT source_id FROM source WHERE status = 'done'"
    ).fetchall()
    assert len(done_sources) >= 1, "At least 1 source must complete successfully (CP-07)"
    for src in done_sources:
        src_statuses = [s for sid, s in status_calls if sid == src["source_id"]]
        for stage in ("quality_eval", "chunking", "validating", "indexing"):
            assert stage in src_statuses, (
                f"Stage '{stage}' missing for source {src['source_id']} (CP-07)"
            )
        qi = src_statuses.index("quality_eval")
        ci = src_statuses.index("chunking")
        vi = src_statuses.index("validating")
        ii = src_statuses.index("indexing")
        assert qi < ci < vi < ii, f"Stage order violated for {src['source_id']} (CP-07)"

    # --- CP-08: PDF rescue ladder invoked for the PDF URL ---
    assert len(pdf_ladder_calls) >= 1, "pdf_rescue_ladder never called (CP-08)"

    # --- CP-10: both HTML and PDF sources contributed chunks ---
    chunk_counts = conn.execute("""
        SELECT s.url_original, COUNT(c.chunk_id) AS cnt
        FROM source s
        LEFT JOIN doc d ON d.source_id = s.source_id
        LEFT JOIN chunk c ON c.doc_id = d.doc_id
        GROUP BY s.source_id
    """).fetchall()
    sources_with_chunks = [r["url_original"] for r in chunk_counts if r["cnt"] > 0]
    assert len(sources_with_chunks) >= 2, (
        f"Expected ≥2 sources with chunks (HTML+PDF), got {len(sources_with_chunks)} (CP-10)"
    )

    # --- CP-11a: 'dedup' and 'boilerplate' stages appear in status transitions ---
    all_statuses = [s for _, s in status_calls]
    assert "dedup" in all_statuses, (
        f"'dedup' stage missing from status transitions (CP-11). Got: {set(all_statuses)}"
    )
    assert "boilerplate" in all_statuses, (
        f"'boilerplate' stage missing from status transitions (CP-11). Got: {set(all_statuses)}"
    )

    # --- CP-11b: dedup_time_ms and boilerplate_time_ms in metrics_source ---
    met_rows = conn.execute(
        "SELECT dedup_time_ms, boilerplate_time_ms FROM metrics_source WHERE failure_reason IS NULL"
    ).fetchall()
    assert len(met_rows) >= 1, "No successful metrics_source rows (CP-11)"
    for row in met_rows:
        assert row["dedup_time_ms"] is not None and row["dedup_time_ms"] >= 0, (
            f"dedup_time_ms invalid: {row['dedup_time_ms']} (CP-11)"
        )
        assert row["boilerplate_time_ms"] is not None and row["boilerplate_time_ms"] >= 0, (
            f"boilerplate_time_ms invalid: {row['boilerplate_time_ms']} (CP-11)"
        )

    conn.close()


# ---------------------------------------------------------------------------
# Test 2 — CP-11 dedup: duplicate_of_chunk_id written to SQLite
# ---------------------------------------------------------------------------


def test_cp11_dedup_flags_written_to_sqlite(config, temp_dir, monkeypatch):
    """Near-duplicate paragraphs within a single document produce
    duplicate_of_chunk_id != NULL in the chunk table.

    The near-dup HTML contains two paragraphs that differ in one word.
    Each paragraph is ~1625 chars (>400 tokens); together they exceed
    max_tokens (800 tokens), so the chunker produces separate chunks.
    SimHash Hamming distance between them must be ≤ hamming_threshold(3).
    deduplicate_chunks marks one as canonical and the other as duplicate.
    bulk_insert_chunks writes duplicate_of_chunk_id to SQLite.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp11_dedup"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, [_NEAR_DUP_URL], config)

    assert result.sources_ok + result.sources_degraded >= 1, (
        f"Near-dup HTML source must succeed, got {result}"
    )

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    all_chunks = conn.execute(
        "SELECT chunk_id, duplicate_of_chunk_id, text_norm FROM chunk ORDER BY chunk_index"
    ).fetchall()
    assert len(all_chunks) >= 2, (
        f"Expected ≥2 chunks from near-dup HTML, got {len(all_chunks)}"
    )

    # At least one chunk must be flagged as a duplicate
    duplicate_chunks = [r for r in all_chunks if r["duplicate_of_chunk_id"] is not None]
    assert len(duplicate_chunks) >= 1, (
        "Expected ≥1 chunk with duplicate_of_chunk_id set in SQLite (CP-11 dedup). "
        f"All chunks: {[(r['chunk_id'], r['duplicate_of_chunk_id']) for r in all_chunks]}"
    )

    # The canonical chunk pointed to must also exist in the table
    canonical_ids = {r["chunk_id"] for r in all_chunks}
    for dup in duplicate_chunks:
        assert dup["duplicate_of_chunk_id"] in canonical_ids, (
            f"duplicate_of_chunk_id '{dup['duplicate_of_chunk_id']}' not found in chunk table"
        )
        # The canonical must NOT itself be marked as a duplicate
        canon = next(r for r in all_chunks if r["chunk_id"] == dup["duplicate_of_chunk_id"])
        assert canon["duplicate_of_chunk_id"] is None, (
            f"Canonical chunk {canon['chunk_id']} must not itself be a duplicate"
        )

    # metrics_source: dedup_time_ms must be recorded and non-negative
    met = conn.execute("SELECT dedup_time_ms FROM metrics_source").fetchone()
    assert met is not None
    assert met["dedup_time_ms"] >= 0, (
        f"dedup_time_ms must be >= 0, got {met['dedup_time_ms']}"
    )

    conn.close()


# ---------------------------------------------------------------------------
# Test 3 — CP-11 boilerplate: boilerplate_flag written to SQLite
# ---------------------------------------------------------------------------


def test_cp11_boilerplate_flags_written_to_sqlite(config, temp_dir, monkeypatch):
    """After 5 prior docs on the same domain contain the same text,
    the 6th source's matching chunk is flagged with boilerplate_flag=1.

    All 6 URLs are processed in a SINGLE run_ingest call (same ckb_id).
    Because the pipeline processes URLs sequentially, by the time URL-6
    is processed, URLs 1–5 are already committed to SQLite.
    suppress_boilerplate queries prior docs on the same domain (example.com)
    and finds freq=5 >= min_docs_floor(5), triggering the flag.
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp11_boilerplate"

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=_fake_embed),
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert"),
    ):
        result = run_ingest(ckb_id, _BOILERPLATE_URLS, config)

    # At least the first 5 sources must succeed for the 6th to see prior docs.
    assert result.sources_ok + result.sources_degraded >= 5, (
        f"Expected ≥5 sources to succeed (needed for boilerplate threshold). "
        f"Got ok={result.sources_ok}, degraded={result.sources_degraded}, "
        f"failed={result.sources_failed}"
    )

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    # At least one chunk in the whole run must be boilerplate-flagged.
    bp_count = conn.execute(
        "SELECT COUNT(*) FROM chunk WHERE boilerplate_flag = 1"
    ).fetchone()[0]
    assert bp_count >= 1, (
        "Expected ≥1 chunk with boilerplate_flag=1 in SQLite after 6 pages "
        "sharing the same cookie-policy paragraph (CP-11 boilerplate). "
        "This means suppress_boilerplate did not fire or the boilerplate text "
        "was not chunked as a standalone chunk."
    )

    # The flagged chunk(s) must belong to sources from domain example.com
    bp_rows = conn.execute("""
        SELECT c.chunk_id, s.domain, s.url_original
        FROM chunk c
        JOIN doc d ON c.doc_id = d.doc_id
        JOIN source s ON d.source_id = s.source_id
        WHERE c.boilerplate_flag = 1
    """).fetchall()
    for row in bp_rows:
        assert row["domain"] == "example.com", (
            f"Boilerplate chunk {row['chunk_id']} belongs to unexpected domain "
            f"'{row['domain']}'"
        )

    # boilerplate_time_ms must be non-negative for all successful sources
    met_rows = conn.execute(
        "SELECT boilerplate_time_ms FROM metrics_source WHERE failure_reason IS NULL"
    ).fetchall()
    assert len(met_rows) >= 5, (
        f"Expected ≥5 successful metrics rows, got {len(met_rows)}"
    )
    for row in met_rows:
        assert row["boilerplate_time_ms"] >= 0, (
            f"boilerplate_time_ms must be >= 0, got {row['boilerplate_time_ms']}"
        )

    conn.close()


# ---------------------------------------------------------------------------
# Test 4 — CP-11 embedder exclusion: Qdrant only receives eligible chunks
# ---------------------------------------------------------------------------


def test_cp11_embedder_exclusion(config, temp_dir, monkeypatch):
    """Duplicate chunks (set by deduplicate_chunks) are excluded from
    embed_chunks and therefore never reach QdrantStore.upsert.

    Uses the real embed_chunks logic (httpx patched to avoid real Ollama),
    so the actual skip-duplicate / skip-boilerplate filtering is exercised.

    Assertion: chunks reaching Qdrant = total_chunks - duplicate_chunks.
    (No boilerplate expected for a single-URL ingest with no prior docs.)
    """
    monkeypatch.chdir(temp_dir)
    ckb_id = "ckb_cp11_excl"

    def _mock_embed_response():
        r = MagicMock()
        r.json.return_value = {"embedding": [0.0] * 1024}
        r.raise_for_status = MagicMock()
        return r

    qdrant_pairs: list = []

    def _capture_upsert(chunks_with_vectors):
        qdrant_pairs.extend(chunks_with_vectors)

    with (
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_fake_fetch),
        # Use REAL embed_chunks; patch httpx so no actual Ollama calls go out.
        patch("rag.index.embedder.httpx.Client") as mock_httpx,
        patch.object(QdrantStore, "ensure_collection"),
        patch.object(QdrantStore, "upsert", side_effect=_capture_upsert),
    ):
        mock_httpx.return_value.__enter__.return_value.post.return_value = (
            _mock_embed_response()
        )
        result = run_ingest(ckb_id, [_NEAR_DUP_URL], config)

    assert result.sources_ok + result.sources_degraded >= 1, (
        f"Near-dup HTML source must succeed: {result}"
    )

    db_path = Path(temp_dir) / "ckb" / ckb_id / "data.db"
    conn = get_db(db_path)
    conn.row_factory = __import__("sqlite3").Row

    total_chunks = conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0]
    duplicate_chunks = conn.execute(
        "SELECT COUNT(*) FROM chunk WHERE duplicate_of_chunk_id IS NOT NULL"
    ).fetchone()[0]
    boilerplate_chunks = conn.execute(
        "SELECT COUNT(*) FROM chunk WHERE boilerplate_flag = 1"
    ).fetchone()[0]
    empty_text_chunks = conn.execute(
        "SELECT COUNT(*) FROM chunk WHERE (text_norm IS NULL OR text_norm = '')"
    ).fetchone()[0]

    conn.close()

    excluded = duplicate_chunks + boilerplate_chunks + empty_text_chunks
    expected_qdrant = total_chunks - excluded

    assert len(qdrant_pairs) == expected_qdrant, (
        f"Qdrant received {len(qdrant_pairs)} chunks; expected {expected_qdrant} "
        f"(total={total_chunks}, duplicates={duplicate_chunks}, "
        f"boilerplate={boilerplate_chunks}, empty_text={empty_text_chunks}). "
        "embed_chunks is leaking flagged chunks to the index (CP-11 exclusion)."
    )
    # Sanity: at least one chunk was actually embedded (not all excluded)
    assert len(qdrant_pairs) >= 1, (
        "No chunks reached Qdrant — all were excluded, which suggests the "
        "dedup or boilerplate filter is too aggressive or the fixture produced "
        "no valid chunks."
    )
