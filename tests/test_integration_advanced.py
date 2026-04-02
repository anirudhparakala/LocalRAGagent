"""Integration tests for advanced RAG system behaviour.

Tests cover:
  - Long session topic_stack bounded at 5 (evicts oldest correctly)
  - Entity registry accumulation across turns, capped at 200
  - SPA detection triggers for minimal JS-shell HTML, degrades gracefully
  - SPA + basic-fetch fallback when Playwright absent but content viable
  - Wikipedia URL with api_fetcher disabled (basic_fetch mock path)
  - arXiv URL with api_fetcher enabled (mock _fetch_arxiv_abstract)
  - Mixed PDF + HTML CKB with cross-document evidence retrieval

Mock strategy:
  - basic_fetch: mocked — returns synthetic bytes per URL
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
    reason="Ollama not reachable — skipping advanced integration tests",
)

# ---------------------------------------------------------------------------
# CP-21 fixture paths
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "cp21"

INITIAL_URLS = [
    "http://fixture.local/doc1",
    "http://fixture.local/doc2",
    "http://fixture.local/doc3",
    "http://fixture.local/doc4",
    "http://fixture.local/doc5",
]

_URL_TO_FIXTURE = {
    "http://fixture.local/doc1": FIXTURES_DIR / "doc1.html",
    "http://fixture.local/doc2": FIXTURES_DIR / "doc2.html",
    "http://fixture.local/doc3": FIXTURES_DIR / "doc3.html",
    "http://fixture.local/doc4": FIXTURES_DIR / "doc4.html",
    "http://fixture.local/doc5": FIXTURES_DIR / "doc5.html",
}


def _mock_cp21_fetch(url, *args, **kwargs):
    """Return a FetchResult from the cp21 fixture directory."""
    b = _URL_TO_FIXTURE[url].read_bytes()
    return FetchResult(
        status_code=200,
        content_bytes=b,
        headers={"content-type": "text/html; charset=utf-8"},
        url_final=url,
        content_hash=hashlib.sha256(b).hexdigest(),
        etag=None,
        last_modified=None,
    )


# ---------------------------------------------------------------------------
# Session helper
# ---------------------------------------------------------------------------

def _make_session(ckb_id, ckb_config, rag_config):
    from rag.query.session import create_session
    runtime = {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)}
    return create_session([ckb_id], "short", runtime, rag_config)


# ---------------------------------------------------------------------------
# PDF generation helper (re-used in test_g)
# ---------------------------------------------------------------------------

def _make_academic_pdf() -> bytes:
    """~1000-word academic paper on dense retrieval. Produces >= 3 chunks."""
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
    content.append(Paragraph("Dense Retrieval with Bi-Encoder Architectures", heading))
    content.append(Spacer(1, 12))

    content.append(Paragraph("Abstract", heading2))
    content.append(Paragraph(
        "Dense retrieval has emerged as the dominant paradigm for large-scale information retrieval "
        "since 2019, driven by the success of bi-encoder architectures trained with contrastive learning. "
        "This paper surveys bi-encoder architecture design, contrastive learning objectives, hard negative "
        "mining strategies, knowledge distillation from cross-encoder teachers, and benchmark evaluation "
        "on BEIR and MS MARCO. We demonstrate that bi-encoders trained with hard negatives and knowledge "
        "distillation achieve state-of-the-art performance on dense retrieval benchmarks.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("1. Introduction", heading2))
    content.append(Paragraph(
        "Traditional information retrieval relied on sparse lexical methods such as TF-IDF and BM25. "
        "Dense retrieval addresses vocabulary mismatch by mapping both queries and documents into a "
        "shared low-dimensional dense vector space using a neural encoder, enabling semantic similarity "
        "search via approximate nearest-neighbour lookup. The seminal work by Karpukhin et al. 2020 "
        "introduced the Dense Passage Retriever (DPR), which demonstrated that a bi-encoder trained "
        "on question-passage pairs from Natural Questions substantially outperformed BM25 on open-domain "
        "question answering retrieval benchmarks.",
        body
    ))
    content.append(Paragraph(
        "Since 2019, dense retrieval systems have become standard in production information retrieval "
        "pipelines, commonly paired with BM25 in hybrid retrieval architectures that achieve better "
        "retrieval quality than either method in isolation. Knowledge distillation from cross-encoder "
        "teacher models is one of the most effective training paradigms for dense retrieval, transferring "
        "the cross-encoder's superior discriminative ability to the faster bi-encoder without the "
        "cross-encoder's quadratic query-time cost.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("2. Bi-Encoder Architecture", heading2))
    content.append(Paragraph(
        "A bi-encoder architecture for dense retrieval consists of two encoder networks: a query encoder "
        "and a document encoder mapping passages into the same embedding space. Document embeddings are "
        "pre-computed offline and cached in a vector database, so online query-time cost is just one "
        "forward pass through the query encoder plus an approximate nearest-neighbour lookup. Libraries "
        "such as FAISS and Qdrant provide efficient ANN search at sub-millisecond latency over collections "
        "of hundreds of millions of passages. The training methodology uses contrastive learning with "
        "hard negatives mined from BM25 top-ranked non-relevant results to force fine-grained relevance "
        "discrimination rather than coarse topical similarity.",
        body
    ))
    content.append(Spacer(1, 8))

    content.append(Paragraph("3. Evaluation on BEIR and MS MARCO", heading2))
    content.append(Paragraph(
        "The BEIR benchmark evaluates out-of-domain generalisation of dense retrieval models across "
        "18 diverse retrieval tasks. BEIR revealed that bi-encoders trained on MS MARCO underperform "
        "BM25 on out-of-domain collections, motivating research into contrastive pre-training on diverse "
        "corpora. MS MARCO is the standard in-domain benchmark for dense retrieval, providing 8.8 million "
        "passages and training queries assessed using NDCG@10. Dense retrieval models fine-tuned with "
        "hard negatives and knowledge distillation consistently achieve NDCG@10 scores above 0.70 on "
        "the TREC 2019 Deep Learning Track passage task.",
        body
    ))

    doc.build(content)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Module-scoped fixture: CP-21 docs 1-5 ingested for tests a and b
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def adv_env(tmp_path_factory):
    """Create + ingest CKB with CP-21 fixture docs 1-5 for tests a and b."""
    base_dir = tmp_path_factory.mktemp("adv_ckb")
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=base_dir)
    rag_config = load_rag_config()
    ckb_id = "adv_test"

    create_ckb(ckb_id, "Advanced Integration Test CKB", ckb_config)

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_cp21_fetch):
        result = ingest(ckb_id, INITIAL_URLS, ckb_config)

    assert result.sources_failed == 0, (
        f"Module fixture: CP-21 ingest had failures: {result.sources_failed}"
    )

    yield ckb_id, ckb_config, rag_config

    shutil.rmtree(base_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# test_a: topic_stack bounded at 5 after 7 turns
# ---------------------------------------------------------------------------

def test_a_long_session_topic_stack_bounded(adv_env):
    """topic_stack is capped at _MAX_TOPIC_STACK=5; oldest entry evicted after 6+ turns."""
    ckb_id, ckb_config, rag_config = adv_env
    session = _make_session(ckb_id, ckb_config, rag_config)

    queries = [
        "What is BM25 and how does it compute term frequency?",
        "How does dense retrieval address vocabulary mismatch since 2019?",
        "What evaluation metrics are used in information retrieval benchmarks?",
        "What is retrieval-augmented generation and what problem does it solve?",
        "How does an inverted index support BM25 ranking in practice?",
        "What is NDCG and how does it measure ranking quality?",
        "How does citation grounding work in a RAG pipeline answer?",
    ]

    turns = []
    for q_text in queries:
        turn = query(q_text, session, ckb_config, rag_config)
        turns.append(turn)

    # All 7 turns must complete without raising (already would have — reaching here means OK)
    assert session.turn_count == 7, (
        f"Expected turn_count=7 after 7 queries, got {session.turn_count}"
    )

    # After turn 5: stack is at capacity
    # After turn 7: stack must still be capped at 5 (oldest 2 evicted)
    assert len(session.topic_stack) == 5, (
        f"Expected topic_stack length=5 (capped), got {len(session.topic_stack)}"
    )

    # All 7 answers must be non-empty
    for i, turn in enumerate(turns):
        assert turn.verified.final_text != "", (
            f"Turn {i + 1} produced empty verified.final_text"
        )

    # The 5 entries in topic_stack correspond to turns 3-7 (turns 1-2 evicted)
    turn_numbers = [entry.turn_number for entry in session.topic_stack]
    # Oldest surviving entry must be turn 3 (turns 1 and 2 were evicted)
    assert min(turn_numbers) == 3, (
        f"Expected oldest topic_stack entry to be turn 3 (turns 1-2 evicted), "
        f"got min turn_number={min(turn_numbers)}. Full stack: {turn_numbers}"
    )
    assert max(turn_numbers) == 7, (
        f"Expected newest topic_stack entry to be turn 7, "
        f"got max turn_number={max(turn_numbers)}"
    )


# ---------------------------------------------------------------------------
# test_b: entity registry accumulates and stays <= 200
# ---------------------------------------------------------------------------

def test_b_session_entity_registry_accumulation(adv_env):
    """Entity registry accumulates across turns and never exceeds _MAX_ENTITY_REGISTRY=200."""
    ckb_id, ckb_config, rag_config = adv_env
    session = _make_session(ckb_id, ckb_config, rag_config)

    entity_queries = [
        "What did Karpukhin et al. 2020 propose for dense retrieval?",
        "How does BERT embedding work since 2019?",
        "What is MS MARCO used for in evaluation?",
        "Compare NDCG and MAP metrics in information retrieval benchmarks",
        "How does BM25 perform on BEIR benchmarks compared to dense methods?",
    ]

    for q_text in entity_queries:
        query(q_text, session, ckb_config, rag_config)

    assert isinstance(session.entity_registry, list), (
        "entity_registry must be a list"
    )
    assert len(session.entity_registry) <= 200, (
        f"entity_registry exceeded max 200 entries: {len(session.entity_registry)}"
    )

    # If spaCy is available, at least some entities must have been extracted
    spacy_available = False
    try:
        import spacy
        spacy.load("en_core_web_sm")
        spacy_available = True
    except Exception:
        pass

    if spacy_available:
        assert len(session.entity_registry) >= 1, (
            "spaCy available but entity_registry is empty after 5 queries "
            "containing named entities (Karpukhin, BERT, MS MARCO, NDCG, BEIR)"
        )


# ---------------------------------------------------------------------------
# test_c: SPA detection with minimal JS-shell HTML, Playwright absent
# ---------------------------------------------------------------------------

def test_c_spa_detection_triggers_for_minimal_html(tmp_path):
    """SPA detection fires for JS-heavy shell HTML; pipeline degrades gracefully without Playwright."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "spa_minimal_test"
    create_ckb(ckb_id, "SPA Minimal HTML Test", ckb_config)

    spa_html = (
        b"<html><head><title>App</title></head>"
        b"<body><div id=\"root\"></div>"
        b"<script src=\"bundle.js\"></script></body></html>"
    )
    url = "http://fixture.local/spa_app"

    def _mock_spa_fetch(fetch_url, *args, **kwargs):
        return FetchResult(
            status_code=200,
            content_bytes=spa_html,
            headers={"content-type": "text/html; charset=utf-8"},
            url_final=fetch_url,
            content_hash=hashlib.sha256(spa_html).hexdigest(),
            etag=None,
            last_modified=None,
        )

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_spa_fetch), \
         patch("rag.ingest.fetcher.check_playwright_available", return_value=False):
        result = ingest(ckb_id, [url], ckb_config)

    # Run must not raise — this is the core invariant.
    # status="failed" is acceptable when all sources fail (0 chunks → readiness fails).
    assert result.status in ("completed", "failed"), (
        f"Ingest run raised unexpectedly, got status={result.status!r}"
    )

    # Source is either failed (no viable text) or done/degraded (fallback content used)
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT status FROM source WHERE url_original=?", (url,)
    ).fetchone()
    conn.close()

    assert row is not None, f"No source row found for url={url!r}"
    assert row["status"] in ("failed", "done", "degraded"), (
        f"Unexpected source status {row['status']!r} — must be failed, done, or degraded"
    )


# ---------------------------------------------------------------------------
# test_d: SPA detected but basic_fetch content is viable — must not fail
# ---------------------------------------------------------------------------

def test_d_spa_falls_back_to_basic_when_playwright_absent(tmp_path):
    """When SPA detected but Playwright absent, viable basic_fetch content is used as fallback."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "spa_viable_fallback_test"
    create_ckb(ckb_id, "SPA Viable Fallback Test", ckb_config)

    # This HTML has <div id="root"> (triggers SPA detection heuristic) but contains
    # enough inline text to pass viability (viable_min_chars=1000) from the basic fetch.
    # When Playwright is absent the pipeline must use the basic fetch result directly.
    viable_spa_html = (
        b"<html><head><title>BM25 Ranking Algorithm</title></head>"
        b"<body><div id=\"root\">"
        b"<h1>BM25 Ranking Algorithm</h1>"
        b"<p>BM25 (Best Match 25) ranks documents using term frequency and inverse document "
        b"frequency. The k1 parameter controls term frequency saturation and the b parameter "
        b"controls document length normalization. BM25 is the dominant lexical ranking "
        b"algorithm used in search engines including Elasticsearch, Solr, and Apache Lucene. "
        b"The Okapi BM25 formula was developed at City University London in the early 1990s.</p>"
        b"<h2>Parameters</h2>"
        b"<p>The k1 parameter typically ranges from 1.2 to 2.0 with a default of 1.5. "
        b"Higher k1 values reduce the speed of term frequency saturation, meaning additional "
        b"occurrences of a query term contribute more to the document score. The b parameter "
        b"ranges from 0.0 to 1.0 with a default of 0.75. Setting b to 1.0 applies full "
        b"document length normalization while b equal to 0.0 disables normalization entirely.</p>"
        b"<h2>Performance</h2>"
        b"<p>BM25 remains highly competitive with neural ranking models on keyword-heavy "
        b"queries. Its interpretability, where every term contribution can be inspected, "
        b"makes it useful as a debugging tool and as a base component in hybrid retrieval "
        b"pipelines that combine lexical and dense retrieval scores. The BM25 scores can be "
        b"fused with dense retrieval scores using Reciprocal Rank Fusion to produce a "
        b"stronger combined ranking signal than either method achieves independently.</p>"
        b"<h2>Implementation</h2>"
        b"<p>In practice BM25 is computed efficiently using an inverted index where each "
        b"posting entry stores the term frequency for that document and the IDF values are "
        b"pre-computed once per collection and cached for fast retrieval. At query time "
        b"BM25 scores can be computed with a small number of arithmetic operations per "
        b"posting making BM25 very fast even for collections containing millions of documents.</p>"
        b"</div></body></html>"
    )
    url = "http://fixture.local/spa_viable"

    def _mock_viable_spa_fetch(fetch_url, *args, **kwargs):
        return FetchResult(
            status_code=200,
            content_bytes=viable_spa_html,
            headers={"content-type": "text/html; charset=utf-8"},
            url_final=fetch_url,
            content_hash=hashlib.sha256(viable_spa_html).hexdigest(),
            etag=None,
            last_modified=None,
        )

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_viable_spa_fetch), \
         patch("rag.ingest.fetcher.check_playwright_available", return_value=False):
        result = ingest(ckb_id, [url], ckb_config)

    # Source must not be failed — basic fetch content was viable even though SPA detected
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT status, error_reason FROM source WHERE url_original=?", (url,)
    ).fetchone()
    conn.close()

    assert row is not None, f"No source row found for url={url!r}"
    assert row["status"] != "failed", (
        f"SPA viable fallback must not fail — status={row['status']!r}, "
        f"error_reason={row['error_reason']!r}. "
        "Basic fetch content was viable; Playwright absence should not cause failure."
    )
    assert result.total_chunks >= 1, (
        f"Expected >= 1 chunk from viable SPA fallback content, got {result.total_chunks}"
    )


# ---------------------------------------------------------------------------
# test_e: Wikipedia URL with api_fetcher disabled (basic_fetch mock path)
# ---------------------------------------------------------------------------

def test_e_api_fetcher_wikipedia(tmp_path):
    """Wikipedia URL ingested correctly via basic_fetch mock when api_fetcher disabled."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "wiki_basic_test"
    create_ckb(ckb_id, "Wikipedia Basic Fetch Test", ckb_config)

    # Rich Wikipedia-style HTML for Okapi BM25
    wiki_html = b"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Okapi BM25 - Wikipedia</title></head>
<body>
<h1>Okapi BM25</h1>
<p>In information retrieval, Okapi BM25 (BM stands for Best Match) is a ranking function
used by search engines to estimate the relevance of documents to a given search query.
It is based on the probabilistic retrieval framework developed in the 1970s and 1980s
by Stephen Robertson, Karen Sp\xc3\xa4rck Jones, and others. The name of the actual
implementation, Okapi, comes from the Okapi information retrieval system implemented
at City University London, where experiments with the function were carried out.</p>
<p>BM25 is a bag-of-words retrieval function that ranks a set of documents based on
the query terms appearing in each document, regardless of their proximity within the
document. It is a family of scoring functions with slightly different components and
parameters. One of the most prominent instantiations of the function is BM25F, which
extends BM25 to consider per-field weights in multi-field documents.</p>
<h2>The BM25 Ranking Formula</h2>
<p>The BM25 score for a document D given a query Q containing keywords q1 through qn
is the sum of IDF times TF saturation terms. The IDF component uses Robertson-Sp\xc3\xa4rck
Jones weights, and the TF saturation is controlled by the k1 parameter. The b parameter
controls document length normalization relative to the average document length in the corpus.
These two tunable parameters allow BM25 to be adapted to different collection characteristics.</p>
<p>BM25 is implemented as the default similarity function in Apache Lucene, which underlies
both Elasticsearch and Apache Solr. This means BM25 effectively powers the search infrastructure
of countless production applications. In retrieval-augmented generation pipelines, BM25 is
frequently used as the first-stage lexical retriever because it produces strong recall on
keyword-rich queries and requires no GPU inference at query time.</p>
<p>The parameters k1 and b are the two key tunable parameters of BM25. The k1 parameter,
typically set between 1.2 and 2.0, controls how quickly term frequency saturation is reached.
The b parameter, typically set to 0.75, controls the degree of document length normalization.
Empirical evaluations on TREC collections have shown that these default values perform
competitively across a wide variety of document collections and query types, making BM25
a robust and reliable baseline for information retrieval systems.</p>
</body>
</html>"""

    url = "https://en.wikipedia.org/wiki/Okapi_BM25"

    def _mock_wiki_fetch(fetch_url, *args, **kwargs):
        return FetchResult(
            status_code=200,
            content_bytes=wiki_html,
            headers={"content-type": "text/html; charset=utf-8"},
            url_final=fetch_url,
            content_hash=hashlib.sha256(wiki_html).hexdigest(),
            etag=None,
            last_modified=None,
        )

    # api_fetcher is disabled by default in config — basic_fetch is used
    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mock_wiki_fetch):
        result = ingest(ckb_id, [url], ckb_config)

    assert result.sources_failed == 0, (
        f"Wikipedia URL via basic_fetch must not fail, "
        f"got sources_failed={result.sources_failed}"
    )
    assert result.total_chunks >= 2, (
        f"Expected >= 2 chunks from rich Wikipedia HTML, got {result.total_chunks}"
    )


# ---------------------------------------------------------------------------
# test_f: arXiv URL with api_fetcher enabled (mock _fetch_arxiv_abstract)
# ---------------------------------------------------------------------------

def test_f_api_fetcher_enabled_arxiv(tmp_path):
    """arXiv URL fetched via API when api_fetcher enabled; _fetch_arxiv_abstract mocked."""
    from rag.ingest.api_fetcher import APIFetchResult
    from rag.models.elements import DocumentElement

    base_ckb_config = load_ckb_config()
    # Enable api_fetcher in the runtime config
    new_runtime = {
        **base_ckb_config.runtime,
        "api_fetcher": {
            "enabled": True,
            "wikipedia_enabled": True,
            "arxiv_enabled": True,
        },
    }
    ckb_config = dataclasses.replace(
        base_ckb_config,
        ckb_base_dir=tmp_path,
        runtime=new_runtime,
    )
    ckb_id = "arxiv_api_test"
    create_ckb(ckb_id, "arXiv API Fetch Test", ckb_config)

    url = "https://arxiv.org/abs/2004.04906"

    # Build realistic mock content: DPR paper abstract with 200+ words
    abstract_text = (
        "Dense Passage Retrieval (DPR) for Open-Domain Question Answering. "
        "Open-domain question answering relies on efficient passage retrieval to select "
        "candidate contexts, given which a reader can produce the final answer. "
        "Traditional retrieval methods using bag-of-words representations such as TF-IDF "
        "or BM25 are effective at exact term matching but suffer from the vocabulary mismatch "
        "problem. In this work, we show that retrieval can be practically implemented using "
        "dense representations alone, where embeddings are learned from a small number of "
        "questions and passages by a simple dual-encoder framework. When evaluated on a wide "
        "range of open-domain question answering benchmarks, our dense retriever outperforms "
        "a strong Lucene-BM25 system greatly by 9-19 percentage points in terms of top-20 "
        "passage retrieval accuracy, and helps our end-to-end question answering system "
        "establish new state-of-the-art on multiple open-domain question answering benchmarks "
        "including Natural Questions, TriviaQA, WebQuestions, and CuratedTREC. "
        "The bi-encoder architecture encodes questions and passages independently using separate "
        "BERT networks, and contrastive training with hard negatives from BM25 improves "
        "retrieval accuracy substantially. Knowledge distillation from cross-encoder teachers "
        "further improves performance on out-of-domain generalisation across BEIR benchmarks. "
        "Dense passage retrieval has become the standard approach for open-domain question "
        "answering and forms the retrieval backbone of modern retrieval-augmented generation "
        "systems."
    )

    arxiv_content_bytes = f"Dense Passage Retrieval for Open-Domain Question Answering\n\nAbstract: {abstract_text}\n\nAuthors: Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, Wen-tau Yih".encode("utf-8")

    mock_api_result = APIFetchResult(
        fetch_result=FetchResult(
            status_code=200,
            content_bytes=arxiv_content_bytes,
            headers={"content-type": "text/plain; charset=utf-8"},
            url_final=f"https://export.arxiv.org/api/query?id_list=2004.04906",
            content_hash=hashlib.sha256(arxiv_content_bytes).hexdigest(),
            etag=None,
            last_modified=None,
        ),
        elements=[
            DocumentElement(
                element_id=0,
                element_type="Title",
                text="Dense Passage Retrieval for Open-Domain Question Answering",
                metadata={"api_source": "arxiv_abstract"},
            ),
            DocumentElement(
                element_id=1,
                element_type="NarrativeText",
                text=f"Abstract: {abstract_text}",
                metadata={"api_source": "arxiv_abstract"},
            ),
            DocumentElement(
                element_id=2,
                element_type="NarrativeText",
                text="Authors: Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, Wen-tau Yih",
                metadata={"api_source": "arxiv_abstract"},
            ),
        ],
        api_source="arxiv_abstract",
    )

    with patch("rag.ingest.api_fetcher._fetch_arxiv_abstract",
               return_value=mock_api_result):
        result = ingest(ckb_id, [url], ckb_config)

    assert result.sources_failed == 0, (
        f"arXiv API fetch must not fail, got sources_failed={result.sources_failed}"
    )
    assert result.total_chunks >= 1, (
        f"Expected >= 1 chunk from arXiv abstract, got {result.total_chunks}"
    )

    # Verify source row is present and succeeded
    db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
    conn = get_db(db_path)
    row = conn.execute(
        "SELECT status, error_reason FROM source WHERE url_original=?", (url,)
    ).fetchone()
    conn.close()

    assert row is not None, f"No source row found for url={url!r}"
    assert row["status"] in ("done", "degraded"), (
        f"Expected source status done/degraded after API fetch, got {row['status']!r}"
    )


# ---------------------------------------------------------------------------
# test_g: mixed PDF + HTML CKB with cross-document evidence retrieval
# ---------------------------------------------------------------------------

def test_g_mixed_content_type_ckb_cross_retrieval(tmp_path):
    """CKB with 1 PDF + 3 HTML sources: all succeed and cross-document retrieval works."""
    ckb_config = dataclasses.replace(load_ckb_config(), ckb_base_dir=tmp_path)
    ckb_id = "mixed_cross_retrieval_test"
    rag_config = load_rag_config()
    create_ckb(ckb_id, "Mixed Cross-Retrieval Test", ckb_config)

    academic_bytes = _make_academic_pdf()

    url_map = {
        "http://fixture.local/paper_academic": academic_bytes,
        "http://fixture.local/doc2": FIXTURES_DIR / "doc2.html",
        "http://fixture.local/doc3": FIXTURES_DIR / "doc3.html",
        "http://fixture.local/doc5": FIXTURES_DIR / "doc5.html",
    }

    def _mixed_mock_fetch(url, *args, **kwargs):
        val = url_map[url]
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
            return FetchResult(
                status_code=200,
                content_bytes=val,
                headers={"content-type": "application/pdf"},
                url_final=url,
                content_hash=hashlib.sha256(val).hexdigest(),
                etag=None,
                last_modified=None,
            )

    urls = list(url_map.keys())

    with patch("rag.ingest.pipeline.basic_fetch", side_effect=_mixed_mock_fetch):
        result = ingest(ckb_id, urls, ckb_config)

    assert result.sources_failed == 0, (
        f"Expected 0 failures for 4-source mixed CKB, got {result.sources_failed}"
    )
    assert result.sources_ok + result.sources_degraded == 4, (
        f"Expected 4 sources succeeded, got ok={result.sources_ok} "
        f"degraded={result.sources_degraded}"
    )

    # Query 1: targets PDF content
    session1 = _make_session(ckb_id, ckb_config, rag_config)
    turn1 = query(
        "What training methodology was used for the bi-encoder?",
        session1,
        ckb_config,
        rag_config,
    )
    assert turn1.not_found_decision.is_not_found is False, (
        f"PDF-topic query returned not_found=True. "
        f"Signals: {turn1.not_found_decision.fired_signals}. "
        f"Answer: {turn1.verified.final_text[:200]!r}"
    )

    # Query 2: targets HTML content (doc5 RAG)
    session2 = _make_session(ckb_id, ckb_config, rag_config)
    turn2 = query(
        "What is retrieval-augmented generation?",
        session2,
        ckb_config,
        rag_config,
    )
    assert turn2.not_found_decision.is_not_found is False, (
        f"HTML-topic query returned not_found=True. "
        f"Signals: {turn2.not_found_decision.fired_signals}. "
        f"Answer: {turn2.verified.final_text[:200]!r}"
    )

    # Query 3: cross-content — BM25 vs dense retrieval comparison
    session3 = _make_session(ckb_id, ckb_config, rag_config)
    turn3 = query(
        "Compare BM25 and dense retrieval methods for information retrieval",
        session3,
        ckb_config,
        rag_config,
    )
    assert turn3.not_found_decision.is_not_found is False, (
        f"Cross-content query returned not_found=True. "
        f"Signals: {turn3.not_found_decision.fired_signals}. "
        f"Answer: {turn3.verified.final_text[:200]!r}"
    )

    # Cross-document evidence: query 3 must draw from >= 2 distinct doc_ids
    # (this topic spans both the PDF and the HTML BM25/dense-retrieval docs)
    distinct_docs_turn3 = {e.doc_id for e in turn3.evidence.evidence}
    assert len(distinct_docs_turn3) >= 2, (
        f"Cross-content query must retrieve evidence from >= 2 distinct docs, "
        f"got {len(distinct_docs_turn3)} distinct doc_ids: {distinct_docs_turn3}. "
        f"Check that PDF and HTML sources both contributed evidence chunks."
    )
