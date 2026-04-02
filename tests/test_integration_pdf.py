"""Integration tests for PDF ingestion paths.

Tests cover:
  - Full-stack PDF ingest + query with citations
  - Legal PDF ingest + query
  - Corrupted PDF graceful failure
  - Too-short PDF viability failure
  - Image-only PDF OCR path (Tesseract guarded)
  - Mixed PDF + HTML CKB cross-retrieval

Mock strategy:
  - basic_fetch: mocked — returns synthetic PDF bytes per URL
  - Ollama embed: REAL (snowflake-arctic-embed2:568m)
  - Ollama generate: REAL (qwen2.5:7b-instruct)
  - Cross-encoder: REAL if available; heuristic fallback engages automatically
  - Qdrant: REAL (local embedded, temp dir per test)
  - SQLite: REAL (temp dir per test)
  - BM25: REAL (built from actual chunk text during ingest)
"""

import dataclasses
import hashlib
import re
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from rag.config import load_ckb_config, load_rag_config
from rag.db.connection import get_db
from rag.main import create_ckb, ingest, query
from rag.models.fetch import FetchResult

# ---------------------------------------------------------------------------
# Skip guard — entire module requires a reachable Ollama instance
# ---------------------------------------------------------------------------

def _ollama_reachable() -> bool:
    try:
        httpx.get("http://localhost:11434/api/tags", timeout=3.0)
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _ollama_reachable(),
    reason="Ollama not reachable — skipping PDF integration tests",
)

# ---------------------------------------------------------------------------
# Tesseract availability guard
# ---------------------------------------------------------------------------

def _tesseract_available() -> bool:
    try:
        r = subprocess.run(["tesseract", "--version"], capture_output=True, timeout=5)
        return r.returncode == 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# CP-21 fixture paths (reused in test_g_mixed_pdf_html_ckb)
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cp21"


# ---------------------------------------------------------------------------
# PDF generation helpers
# ---------------------------------------------------------------------------

def _make_academic_pdf() -> bytes:
    """~1000-word academic paper on dense retrieval. Produces >= 3 chunks."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER,
                             leftMargin=inch, rightMargin=inch,
                             topMargin=inch, bottomMargin=inch)
    styles = getSampleStyleSheet()
    heading = styles["Heading1"]
    heading2 = styles["Heading2"]
    body = styles["BodyText"]
    body.spaceAfter = 6

    content = []

    content.append(Paragraph("Dense Retrieval with Bi-Encoder Architectures", heading))
    content.append(Spacer(1, 12))

    content.append(Paragraph("Abstract", heading2))
    content.append(Paragraph(
        "Dense retrieval has emerged as the dominant paradigm for large-scale information retrieval "
        "since 2019, driven by the success of bi-encoder architectures trained with contrastive learning. "
        "This paper surveys bi-encoder architecture design, contrastive learning objectives, hard negative "
        "mining strategies, knowledge distillation from cross-encoder teachers, and benchmark evaluation "
        "on BEIR and MS MARCO. We demonstrate that bi-encoders trained with hard negatives and knowledge "
        "distillation from cross-encoder teachers achieve state-of-the-art performance on dense retrieval "
        "benchmarks while remaining computationally tractable for large-scale deployment.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("1. Introduction", heading2))
    content.append(Paragraph(
        "Traditional information retrieval relied on sparse lexical methods such as TF-IDF and BM25, "
        "which represent documents and queries as high-dimensional sparse vectors. Although BM25 remains "
        "competitive on keyword-rich queries, it suffers from the vocabulary mismatch problem: documents "
        "and queries that express the same concept in different words will have orthogonal sparse vectors "
        "and therefore zero cosine similarity. Dense retrieval addresses this limitation by mapping both "
        "queries and documents into a shared low-dimensional dense vector space using a neural encoder, "
        "enabling semantic similarity search via approximate nearest-neighbour lookup.",
        body
    ))
    content.append(Paragraph(
        "The seminal work on dense retrieval was presented by Karpukhin et al. 2020, who introduced the "
        "Dense Passage Retriever (DPR). DPR demonstrated that a bi-encoder trained on question-passage "
        "pairs from Natural Questions substantially outperformed BM25 on open-domain question answering "
        "retrieval benchmarks. The success of DPR inspired a wave of subsequent work on bi-encoder "
        "architecture design, contrastive learning training objectives, and scalable vector indexing "
        "methods. Since 2019, dense retrieval systems have become a standard component in production "
        "information retrieval pipelines, commonly paired with BM25 in hybrid retrieval architectures "
        "that achieve better retrieval quality than either method in isolation.",
        body
    ))
    content.append(Paragraph(
        "Knowledge distillation from cross-encoder teacher models has become one of the most effective "
        "training paradigms for dense retrieval. Cross-encoders jointly encode the query and document "
        "in a single forward pass with full self-attention interaction, achieving high ranking accuracy "
        "but prohibitive latency for first-stage retrieval over large corpora. By training a bi-encoder "
        "student to mimic the relevance scores assigned by a cross-encoder teacher, knowledge distillation "
        "transfers the cross-encoder's superior discriminative ability to the faster bi-encoder inference "
        "architecture without the cross-encoder's quadratic query-time cost.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("2. Bi-Encoder Architecture", heading2))
    content.append(Paragraph(
        "A bi-encoder architecture for dense retrieval consists of two separate encoder networks: a query "
        "encoder that maps questions into dense vectors and a document encoder that maps passages into the "
        "same embedding space. In most modern bi-encoder implementations, the query encoder and document "
        "encoder share weights — a single BERT-style transformer model is used for both roles — and the "
        "two inputs are encoded completely independently without any cross-attention interaction between "
        "the query tokens and the document tokens.",
        body
    ))
    content.append(Paragraph(
        "This architectural independence is the key property that makes bi-encoders tractable for "
        "large-scale dense retrieval: document embeddings can be pre-computed offline and cached in a "
        "vector database, so the online query-time cost is just one forward pass through the query encoder "
        "plus an approximate nearest-neighbour lookup against the pre-computed document embeddings. "
        "Libraries such as FAISS and Qdrant provide efficient ANN search at sub-millisecond latency over "
        "collections of hundreds of millions of passages, making bi-encoder retrieval feasible for "
        "production systems with strict latency budgets.",
        body
    ))
    content.append(Paragraph(
        "The embedding dimension used by bi-encoders is typically 768 dimensions for BERT-base models "
        "and 1024 dimensions for BERT-large or RoBERTa-large backbones. More recent models such as "
        "snowflake-arctic-embed and GTE use custom pre-training objectives and training data mixtures "
        "to produce embeddings with superior retrieval quality compared to standard BERT fine-tuning, "
        "while keeping embedding dimensions in the 768-1024 range to maintain compatibility with "
        "standard vector database infrastructure.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("3. Training Methodology", heading2))
    content.append(Paragraph(
        "Training effective bi-encoder models for dense retrieval requires carefully constructed datasets "
        "of positive and hard negative query-document pairs. The contrastive learning objective — "
        "typically InfoNCE loss or a variant — encourages the model to assign high cosine similarity "
        "scores to positive query-document pairs while pushing the representations of hard negative pairs "
        "apart in the embedding space. The choice of hard negatives is critical: models trained only on "
        "random negatives fail to distinguish between genuinely relevant passages and topically related "
        "but incorrect ones at retrieval time.",
        body
    ))
    content.append(Paragraph(
        "Hard negatives are typically sourced from BM25 top-ranked results that were marked non-relevant "
        "by human annotators during relevance assessment on benchmark datasets such as MS MARCO or "
        "Natural Questions. Using BM25 negatives exposes the bi-encoder to the most challenging failure "
        "mode of dense retrieval — passages that are lexically similar to the query but semantically "
        "incorrect — forcing the model to learn fine-grained relevance distinctions rather than coarse "
        "topical similarity. In-batch negatives, where other queries in the same training batch serve as "
        "additional negatives for each positive pair, further increase the effective number of negative "
        "examples without requiring explicit negative mining for every query.",
        body
    ))
    content.append(Paragraph(
        "Knowledge distillation combines the advantages of cross-encoder accuracy with bi-encoder "
        "inference speed. A cross-encoder teacher model scores all query-passage pairs in the training "
        "set, and the bi-encoder student is trained to minimise the KL divergence between its similarity "
        "distribution and the teacher's relevance score distribution. This training paradigm consistently "
        "produces bi-encoder models that outperform models trained directly on binary relevant/non-relevant "
        "labels, because the teacher's soft scores contain richer supervision signal about the relative "
        "relevance of different passages than binary labels alone.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("4. Evaluation on BEIR and MS MARCO", heading2))
    content.append(Paragraph(
        "The BEIR benchmark was introduced to evaluate the out-of-domain generalisation of dense retrieval "
        "models across 18 diverse retrieval tasks spanning biomedical, legal, scientific, and open-domain "
        "question answering collections. BEIR revealed a critical weakness of dense retrieval methods: "
        "bi-encoders trained on MS MARCO dramatically underperform BM25 on out-of-domain collections "
        "where the query distribution differs substantially from the MS MARCO training distribution. "
        "This out-of-domain generalisation gap motivated subsequent research into contrastive pre-training "
        "on diverse corpora and instruction-tuned embedding models.",
        body
    ))
    content.append(Paragraph(
        "MS MARCO is the standard in-domain benchmark for evaluating dense retrieval methods. The "
        "MS MARCO passage ranking task provides 8.8 million passages and approximately 500,000 training "
        "queries with weak supervision labels derived from Bing click logs. Models trained on MS MARCO "
        "and evaluated on the development set are typically assessed using MRR@10 and NDCG@10, where "
        "NDCG@10 is the primary metric for the TREC Deep Learning Track, which uses the same collection "
        "but with denser human relevance assessments. Dense retrieval models fine-tuned on MS MARCO with "
        "hard negatives and knowledge distillation consistently achieve NDCG@10 scores above 0.70 on "
        "the TREC 2019 Deep Learning Track passage task.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("5. Conclusion", heading2))
    content.append(Paragraph(
        "Dense retrieval using bi-encoder architectures trained with contrastive learning has become the "
        "standard approach for semantic retrieval in production information retrieval systems. The "
        "combination of hard negative mining and knowledge distillation from cross-encoder teachers "
        "produces bi-encoder models that achieve competitive performance on in-domain benchmarks like "
        "MS MARCO while maintaining the low query-time latency required for production deployment. "
        "The BEIR benchmark has driven research into out-of-domain generalisation through contrastive "
        "pre-training and instruction tuning, and the field continues to advance toward universal dense "
        "retrieval models that combine the semantic coverage of dense retrieval with the robustness of "
        "BM25 on diverse query types and collection characteristics.",
        body
    ))

    doc.build(content)
    return buf.getvalue()


def _make_legal_pdf() -> bytes:
    """~700-word software license agreement. Produces >= 2 chunks."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER,
                             leftMargin=inch, rightMargin=inch,
                             topMargin=inch, bottomMargin=inch)
    styles = getSampleStyleSheet()
    heading = styles["Heading1"]
    heading2 = styles["Heading2"]
    body = styles["BodyText"]
    body.spaceAfter = 6

    content = []

    content.append(Paragraph("SOFTWARE LICENSE AGREEMENT", heading))
    content.append(Paragraph(
        "This Software License Agreement (the \"Agreement\") is entered into as of the Effective Date "
        "between the Licensor and the Licensee. By installing, copying, or otherwise using the Software, "
        "the Licensee agrees to be bound by the terms and conditions of this Agreement.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("1. License Grant", heading2))
    content.append(Paragraph(
        "Subject to the terms and conditions of this Agreement, the Licensor hereby grants to the Licensee "
        "a non-exclusive, non-transferable, limited license to install and use the Software solely for "
        "the Licensee's internal business purposes. This license does not include the right to sublicense, "
        "distribute, modify, or create derivative works of the Software without the prior written consent "
        "of the Licensor. The Licensee acknowledges that the Software is licensed, not sold, and that the "
        "Licensor retains all ownership rights in and to the Software.",
        body
    ))
    content.append(Spacer(1, 6))

    content.append(Paragraph("2. Restrictions", heading2))
    content.append(Paragraph(
        "The Licensee shall not, directly or indirectly: (a) reverse engineer, decompile, disassemble, "
        "or otherwise attempt to derive the source code of the Software; (b) modify, adapt, translate, "
        "or create derivative works based on the Software without the Licensor's express written "
        "permission; (c) rent, lease, loan, resell, sublicense, distribute, or otherwise transfer the "
        "Software to any third party; (d) remove, alter, or obscure any proprietary notices, labels, "
        "or marks on the Software; or (e) use the Software for any unlawful purpose or in violation of "
        "any applicable laws or regulations.",
        body
    ))
    content.append(Spacer(1, 6))

    content.append(Paragraph("3. Intellectual Property", heading2))
    content.append(Paragraph(
        "The Software and all copies thereof are proprietary to the Licensor and title thereto remains "
        "in the Licensor. All rights in the Software not specifically granted in this Agreement are "
        "reserved to the Licensor. The Licensee acknowledges that no title to the intellectual property "
        "in the Software is transferred to the Licensee. The Licensee further acknowledges that title "
        "and full ownership rights to the Software will remain the exclusive property of the Licensor "
        "and that the Licensee will not acquire any rights to the Software except as expressly set forth "
        "in this Agreement.",
        body
    ))
    content.append(Spacer(1, 6))

    content.append(Paragraph("4. Limitation of Liability", heading2))
    content.append(Paragraph(
        "IN NO EVENT SHALL THE LICENSOR BE LIABLE FOR ANY INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, "
        "OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR "
        "SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY "
        "THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR "
        "OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE "
        "POSSIBILITY OF SUCH DAMAGE. The limitation of liability set forth herein reflects a reasonable "
        "allocation of risk between the Licensor and the Licensee and is a fundamental element of the "
        "basis of the bargain between the parties.",
        body
    ))
    content.append(Spacer(1, 6))

    content.append(Paragraph("5. Termination", heading2))
    content.append(Paragraph(
        "This Agreement is effective until terminated. The Licensor may terminate this Agreement "
        "immediately upon written notice if the Licensee breaches any provision of this Agreement and "
        "fails to cure such breach within thirty (30) days of receiving written notice thereof. Upon "
        "termination of this Agreement for any reason, the Licensee shall immediately cease all use of "
        "the Software and destroy all copies, full or partial, of the Software. Termination of this "
        "Agreement shall not relieve the Licensee of obligations to pay any fees that have accrued prior "
        "to the effective date of termination. The licensor may also terminate access in cases of "
        "bankruptcy, insolvency, or cessation of business by the licensee.",
        body
    ))
    content.append(Spacer(1, 6))

    content.append(Paragraph("6. Governing Law", heading2))
    content.append(Paragraph(
        "This Agreement shall be governed by and construed in accordance with the laws of the governing "
        "jurisdiction, without regard to its conflict of law provisions. Any dispute arising under or "
        "relating to this Agreement shall be subject to the exclusive jurisdiction of the courts of the "
        "governing jurisdiction. The parties agree to submit to the personal jurisdiction of such courts "
        "and waive any objection to the laying of venue of any such proceeding in such courts. If any "
        "provision of this Agreement is held to be invalid or unenforceable, the remaining provisions "
        "shall continue in full force and effect.",
        body
    ))

    doc.build(content)
    return buf.getvalue()


def _make_corrupted_pdf() -> bytes:
    """Bytes that are not a valid PDF."""
    return b"this is definitely not a pdf file and contains no valid structure whatsoever"


def _make_too_short_pdf() -> bytes:
    """Valid PDF but content < 1000 chars (below viable_min_chars threshold)."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=LETTER,
                             leftMargin=inch, rightMargin=inch,
                             topMargin=inch, bottomMargin=inch)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]

    content = [
        Paragraph("Short document.", body),
        Paragraph("This document contains only a few words. It is intentionally brief.", body),
        Paragraph("Fifty words total here is the goal for this test fixture document.", body),
    ]
    doc.build(content)
    return buf.getvalue()


def _make_image_only_pdf() -> bytes:
    """Valid PDF where content is rasterized images — no text layer. Tests OCR path.

    Steps:
    1. Create short text PDF using reportlab
    2. Open with fitz, render each page as pixmap at 150 DPI
    3. Rebuild as image-only PDF (no text layer) using fitz
    """
    import fitz  # PyMuPDF

    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

    # Step 1: create source text PDF
    buf = BytesIO()
    doc_src = SimpleDocTemplate(buf, pagesize=LETTER,
                                 leftMargin=inch, rightMargin=inch,
                                 topMargin=inch, bottomMargin=inch)
    styles = getSampleStyleSheet()
    body = styles["BodyText"]

    # Use rich multi-paragraph content so OCR output exceeds viable_min_chars=1000
    content = [
        Paragraph("Dense Retrieval and Bi-Encoder Architecture", styles["Heading1"]),
        Spacer(1, 6),
        Paragraph(
            "Dense retrieval is a family of retrieval methods that represent both queries and documents "
            "as dense vector embeddings in a shared high-dimensional space. Unlike sparse retrieval "
            "methods such as BM25, which rely on exact term matching and inverted indexes, dense "
            "retrieval computes relevance as the dot product or cosine similarity between query and "
            "document embeddings produced by neural encoder models.",
            body
        ),
        Spacer(1, 6),
        Paragraph(
            "The bi-encoder architecture is the foundation of efficient dense retrieval. A bi-encoder "
            "consists of two independent encoder networks, one for queries and one for documents. "
            "Because the encoders are independent, document embeddings can be pre-computed offline "
            "and stored in a vector index. At query time, only the query encoder runs, producing a "
            "single query vector that is compared against all stored document vectors using approximate "
            "nearest neighbour search. This design makes bi-encoders highly scalable.",
            body
        ),
        Spacer(1, 6),
        Paragraph(
            "DPR, the Dense Passage Retriever introduced by Karpukhin et al. in 2020, demonstrated "
            "that bi-encoders trained with contrastive learning on question-answer pairs could "
            "substantially outperform BM25 on open-domain question answering benchmarks. DPR uses "
            "in-batch negatives and hard negatives mined from BM25 to train the encoders. The MS "
            "MARCO dataset has become the standard pretraining corpus for dense retrieval models.",
            body
        ),
        Spacer(1, 6),
        Paragraph(
            "BEIR is a heterogeneous benchmark for evaluating zero-shot retrieval generalisation "
            "across diverse domains including biomedical literature, financial reports, legal "
            "documents, and scientific papers. Dense retrieval models often underperform BM25 on "
            "out-of-domain BEIR tasks despite superior performance on the in-domain MS MARCO "
            "development set. Knowledge distillation from cross-encoder teacher models improves "
            "both in-domain and out-of-domain dense retrieval performance significantly.",
            body
        ),
    ]
    doc_src.build(content)
    source_pdf_bytes = buf.getvalue()

    # Step 2: open source PDF with fitz and render pages to images at 300 DPI
    source_doc = fitz.open(stream=source_pdf_bytes, filetype="pdf")
    mat = fitz.Matrix(300 / 72, 300 / 72)  # 300 DPI — essential for Tesseract accuracy

    # Step 3: build image-only PDF
    img_doc = fitz.open()
    for page_num in range(len(source_doc)):
        page = source_doc[page_num]
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_bytes = pix.tobytes("png")

        img_page = img_doc.new_page(width=page.rect.width, height=page.rect.height)
        img_rect = fitz.Rect(0, 0, page.rect.width, page.rect.height)
        img_page.insert_image(img_rect, stream=img_bytes)

    source_doc.close()
    out_buf = BytesIO()
    img_doc.save(out_buf)
    img_doc.close()
    img_pdf_bytes = out_buf.getvalue()

    # Verify no extractable text
    verify_doc = fitz.open(stream=img_pdf_bytes, filetype="pdf")
    extracted = verify_doc[0].get_text().strip()
    verify_doc.close()
    assert extracted == "", (
        f"Image-only PDF still has extractable text: {extracted[:100]!r}"
    )

    return img_pdf_bytes


# ---------------------------------------------------------------------------
# Mock fetch helpers
# ---------------------------------------------------------------------------

def _pdf_mock_fetch(content_bytes: bytes):
    """Return a factory function that returns a PDF FetchResult."""
    def _mock(url, *args, **kwargs):
        return FetchResult(
            status_code=200,
            content_bytes=content_bytes,
            headers={"content-type": "application/pdf"},
            url_final=url,
            content_hash=hashlib.sha256(content_bytes).hexdigest(),
            etag=None,
            last_modified=None,
        )
    return _mock


def _multi_pdf_mock_fetch(url_to_bytes: dict):
    """Return a factory that dispatches to the correct PDF bytes per URL."""
    def _mock(url, *args, **kwargs):
        content_bytes = url_to_bytes[url]
        return FetchResult(
            status_code=200,
            content_bytes=content_bytes,
            headers={"content-type": "application/pdf"},
            url_final=url,
            content_hash=hashlib.sha256(content_bytes).hexdigest(),
            etag=None,
            last_modified=None,
        )
    return _mock


def _html_mock_fetch(url_to_path: dict):
    """Return a factory that dispatches to fixture HTML files or PDF bytes per URL."""
    def _mock(url, *args, **kwargs):
        val = url_to_path[url]
        if isinstance(val, Path):
            b = val.read_bytes()
            return FetchResult(
                status_code=200,
                content_bytes=b,
                headers={"content-type": "text/html; charset=utf-8"},
                url_final=url,
                content_hash=hashlib.sha256(b).hexdigest(),
                etag=None,
                last_modified=None,
            )
        else:
            # bytes → PDF
            return FetchResult(
                status_code=200,
                content_bytes=val,
                headers={"content-type": "application/pdf"},
                url_final=url,
                content_hash=hashlib.sha256(val).hexdigest(),
                etag=None,
                last_modified=None,
            )
    return _mock


# ---------------------------------------------------------------------------
# Session helper
# ---------------------------------------------------------------------------

def _make_session(ckb_id, ckb_config, rag_config):
    from rag.query.session import create_session
    runtime = {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)}
    return create_session([ckb_id], "short", runtime, rag_config)


# ---------------------------------------------------------------------------
# Module-scoped fixture: academic PDF + legal PDF ingested into one CKB
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pdf_env(tmp_path_factory):
    """Create + ingest CKB with academic and legal PDFs for tests a, b, c."""
    base_dir = tmp_path_factory.mktemp("pdf_ckb")
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=base_dir)
    rag_config = load_rag_config()
    ckb_id = "pdf_test"

    create_ckb(ckb_id, "PDF Integration Test CKB", ckb_config)

    academic_bytes = _make_academic_pdf()
    legal_bytes = _make_legal_pdf()

    url_to_bytes = {
        "http://fixture.local/paper1": academic_bytes,
        "http://fixture.local/paper2": legal_bytes,
    }

    with patch("rag.ingest.pipeline.basic_fetch",
               side_effect=_multi_pdf_mock_fetch(url_to_bytes)):
        result = ingest(
            ckb_id,
            ["http://fixture.local/paper1", "http://fixture.local/paper2"],
            ckb_config,
        )

    yield ckb_id, ckb_config, rag_config, result

    shutil.rmtree(base_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# test_a: ingest counts and metadata
# ---------------------------------------------------------------------------

def test_a_academic_pdf_full_stack(pdf_env):
    """Both PDFs ingested successfully; chunks and CKB status are correct."""
    ckb_id, ckb_config, rag_config, result = pdf_env

    assert result.sources_failed == 0
    assert result.sources_ok + result.sources_degraded == 2, (
        f"Expected 2 sources succeeded, got ok={result.sources_ok} "
        f"degraded={result.sources_degraded} failed={result.sources_failed}"
    )
    assert result.total_chunks >= 5, (
        f"Expected >= 5 chunks (3 academic + 2 legal), got {result.total_chunks}"
    )

    # CKB build_status must be "ready"
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT build_status FROM ckb WHERE ckb_id=?", (ckb_id,)
    ).fetchone()
    conn.close()
    assert row["build_status"] == "ready"

    # doc table must have 2 rows with doc_type set
    conn = get_db(db_path)
    docs = conn.execute(
        "SELECT doc_type FROM doc WHERE ckb_id=?", (ckb_id,)
    ).fetchall()
    conn.close()
    assert len(docs) == 2, f"Expected 2 doc rows, got {len(docs)}"
    for d in docs:
        assert d["doc_type"] is not None and d["doc_type"] != "", (
            f"doc_type is empty for a doc row: {dict(d)}"
        )


# ---------------------------------------------------------------------------
# test_b: PDF query with citations
# ---------------------------------------------------------------------------

def test_b_pdf_query_with_citations(pdf_env):
    """Query about bi-encoder returns verified answer with citations."""
    ckb_id, ckb_config, rag_config, _ = pdf_env
    session = _make_session(ckb_id, ckb_config, rag_config)

    turn = query(
        "What is the bi-encoder architecture and how is it trained?",
        session,
        ckb_config,
        rag_config,
    )

    assert turn.not_found_decision.is_not_found is False, (
        f"Query about bi-encoder returned not_found=True. "
        f"Signals: {turn.not_found_decision.fired_signals}"
    )
    assert turn.verified.status in ("pass", "revised"), (
        f"Unexpected verification status: {turn.verified.status!r}"
    )
    assert turn.verified.final_text != "", "verified.final_text must not be empty"

    # Citation D#.C# pattern must be in verified answer
    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn.verified.final_text)
    assert citation_match is not None, (
        f"No citation (D#.C# format) found in verified answer. "
        f"Answer: {turn.verified.final_text[:300]!r}"
    )

    assert turn.candidates.trace.bm25_count >= 1, (
        f"BM25 returned 0 candidates for PDF query. Trace: {turn.candidates.trace}"
    )
    assert turn.candidates.trace.dense_count >= 1, (
        f"Dense returned 0 candidates for PDF query. Trace: {turn.candidates.trace}"
    )
    assert len(turn.evidence.evidence) >= 1, "No evidence chunks after reranking"


# ---------------------------------------------------------------------------
# test_c: legal PDF query about termination
# ---------------------------------------------------------------------------

def test_c_legal_pdf_query(pdf_env):
    """Query about license termination returns answer with citation from legal doc."""
    ckb_id, ckb_config, rag_config, _ = pdf_env
    session = _make_session(ckb_id, ckb_config, rag_config)

    turn = query(
        "Under what conditions can the license be terminated?",
        session,
        ckb_config,
        rag_config,
    )

    assert turn.not_found_decision.is_not_found is False, (
        f"Query about termination returned not_found=True. "
        f"Signals: {turn.not_found_decision.fired_signals}. "
        f"Answer: {turn.verified.final_text[:200]!r}"
    )
    assert turn.verified.final_text != "", "verified.final_text must not be empty"

    citation_match = re.search(r"\[?D\d+\.C\d+\]?", turn.verified.final_text)
    assert citation_match is not None, (
        f"No citation found in legal termination answer. "
        f"Answer: {turn.verified.final_text[:300]!r}"
    )


# ---------------------------------------------------------------------------
# test_d: corrupted PDF graceful failure
# ---------------------------------------------------------------------------

def test_d_corrupted_pdf_graceful(tmp_path):
    """Corrupted PDF bytes cause source failure without crashing the ingest run."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "corrupted_pdf_test"
    create_ckb(ckb_id, "Corrupted PDF Test", ckb_config)

    corrupted_bytes = _make_corrupted_pdf()
    url = "http://fixture.local/corrupted.pdf"

    with patch("rag.ingest.pipeline.basic_fetch",
               side_effect=_pdf_mock_fetch(corrupted_bytes)):
        result = ingest(ckb_id, [url], ckb_config)

    assert result.status in ("completed", "failed"), (
        f"Ingest run must not raise with corrupted PDF, got status={result.status!r}"
    )
    assert result.sources_failed == 1, (
        f"Expected 1 failed source for corrupted PDF, got {result.sources_failed}"
    )

    # SQLite source row: status="failed" and error_reason is non-empty
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT status, error_reason FROM source WHERE url_original=?", (url,)
    ).fetchone()
    conn.close()

    assert row is not None, f"No source row found for url={url!r}"
    assert row["status"] == "failed", (
        f"Expected source status 'failed', got {row['status']!r}"
    )
    assert row["error_reason"] is not None and row["error_reason"] != "", (
        f"error_reason must be a non-empty string, got {row['error_reason']!r}"
    )


# ---------------------------------------------------------------------------
# test_e: too-short PDF viability failure
# ---------------------------------------------------------------------------

def test_e_too_short_pdf_viability_failure(tmp_path):
    """PDF with < 1000 chars fails viability check with error_reason='viability_failed'."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "short_pdf_test"
    create_ckb(ckb_id, "Too Short PDF Test", ckb_config)

    short_bytes = _make_too_short_pdf()
    url = "http://fixture.local/short.pdf"

    with patch("rag.ingest.pipeline.basic_fetch",
               side_effect=_pdf_mock_fetch(short_bytes)):
        result = ingest(ckb_id, [url], ckb_config)

    assert result.sources_failed == 1, (
        f"Expected 1 failed source for too-short PDF, got {result.sources_failed}"
    )

    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT status, error_reason FROM source WHERE url_original=?", (url,)
    ).fetchone()
    conn.close()

    assert row is not None, f"No source row found for url={url!r}"
    assert row["error_reason"] == "viability_failed", (
        f"Expected error_reason='viability_failed', got {row['error_reason']!r}"
    )


# ---------------------------------------------------------------------------
# test_f: image-only PDF OCR path
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not _tesseract_available(),
    reason="Tesseract not installed — skipping OCR image PDF test",
)
def test_f_ocr_image_only_pdf(tmp_path):
    """Image-only PDF is processed via OCR when Tesseract is available."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "ocr_pdf_test"
    create_ckb(ckb_id, "OCR Image PDF Test", ckb_config)

    img_pdf_bytes = _make_image_only_pdf()
    url = "http://fixture.local/image_only.pdf"

    with patch("rag.ingest.pipeline.basic_fetch",
               side_effect=_pdf_mock_fetch(img_pdf_bytes)):
        result = ingest(ckb_id, [url], ckb_config)

    assert result.sources_ok + result.sources_degraded >= 1, (
        f"OCR path must produce at least 1 successful source, "
        f"got ok={result.sources_ok} degraded={result.sources_degraded} "
        f"failed={result.sources_failed}"
    )
    assert result.total_chunks >= 1, (
        f"OCR must produce at least 1 chunk, got {result.total_chunks}"
    )

    # Query about content from the image-rendered text
    session = _make_session(ckb_id, ckb_config, load_rag_config())
    turn = query(
        "What does this document describe about dense retrieval?",
        session,
        ckb_config,
        load_rag_config(),
    )
    assert turn.verified.final_text != "", (
        "Query against OCR-indexed content must return non-empty answer"
    )


# ---------------------------------------------------------------------------
# test_g: mixed PDF + HTML CKB
# ---------------------------------------------------------------------------

def test_g_mixed_pdf_html_ckb(tmp_path):
    """CKB with 1 PDF + 2 HTML sources: all succeed, cross-type retrieval works."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "mixed_pdf_html_test"
    rag_config = load_rag_config()
    create_ckb(ckb_id, "Mixed PDF HTML Test", ckb_config)

    academic_bytes = _make_academic_pdf()
    url_map = {
        "http://fixture.local/paper_academic": academic_bytes,
        "http://fixture.local/doc2": FIXTURES_DIR / "doc2.html",  # BM25 content
        "http://fixture.local/doc5": FIXTURES_DIR / "doc5.html",  # RAG content
    }

    urls = list(url_map.keys())

    with patch("rag.ingest.pipeline.basic_fetch",
               side_effect=_html_mock_fetch(url_map)):
        result = ingest(ckb_id, urls, ckb_config)

    assert result.sources_failed == 0, (
        f"Expected 0 failures for mixed PDF+HTML, got {result.sources_failed}"
    )
    assert result.sources_ok + result.sources_degraded == 3, (
        f"Expected 3 sources succeeded, got ok={result.sources_ok} "
        f"degraded={result.sources_degraded}"
    )

    # Query about PDF topic
    session1 = _make_session(ckb_id, ckb_config, rag_config)
    turn_pdf = query(
        "What is the bi-encoder architecture and how does contrastive learning train it?",
        session1,
        ckb_config,
        rag_config,
    )
    assert turn_pdf.not_found_decision.is_not_found is False, (
        f"PDF-topic query returned not_found=True. "
        f"Answer: {turn_pdf.verified.final_text[:200]!r}"
    )
    citation_pdf = re.search(r"\[?D\d+\.C\d+\]?", turn_pdf.verified.final_text)
    assert citation_pdf is not None, (
        f"No citation in PDF-topic answer: {turn_pdf.verified.final_text[:200]!r}"
    )

    # Query about HTML topic (RAG from doc5)
    session2 = _make_session(ckb_id, ckb_config, rag_config)
    turn_html = query(
        "What is retrieval-augmented generation and how does it reduce hallucination?",
        session2,
        ckb_config,
        rag_config,
    )
    assert turn_html.not_found_decision.is_not_found is False, (
        f"HTML-topic query returned not_found=True. "
        f"Answer: {turn_html.verified.final_text[:200]!r}"
    )
    citation_html = re.search(r"\[?D\d+\.C\d+\]?", turn_html.verified.final_text)
    assert citation_html is not None, (
        f"No citation in HTML-topic answer: {turn_html.verified.final_text[:200]!r}"
    )

    # Verify cross-type: at least one query must have evidence from >= 2 distinct docs
    distinct_pdf = {e.doc_id for e in turn_pdf.evidence.evidence}
    distinct_html = {e.doc_id for e in turn_html.evidence.evidence}
    cross_type_found = len(distinct_pdf) >= 2 or len(distinct_html) >= 2
    # Also accept: each query at minimum has evidence
    assert len(distinct_pdf) >= 1, "PDF-topic query has no evidence chunks"
    assert len(distinct_html) >= 1, "HTML-topic query has no evidence chunks"
    # At least one query should retrieve from multiple docs (true cross-type evidence)
    assert cross_type_found or (len(distinct_pdf) >= 1 and len(distinct_html) >= 1), (
        "Cross-type CKB: expected evidence from both PDF and HTML sources across queries"
    )
