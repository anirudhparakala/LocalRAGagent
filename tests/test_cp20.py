"""CP-20 tests: content versioning, add-later ingest, GROBID/LexNLP edge extractors.

Tests (a)–(e) per plan.md acceptance check.
"""

import hashlib
import json
import sqlite3
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from rag.config import CKBConfig
from rag.db.connection import get_db
from rag.db.ops_chunk import deactivate_chunks_by_doc
from rag.db.ops_edge import bulk_insert_edges, deactivate_edges_by_chunks
from rag.db.schema import create_all_tables
from rag.ingest.edge_extractors.grobid_extractor import extract_grobid_edges
from rag.ingest.edge_extractors.lexnlp_extractor import check_lexnlp_available, extract_lexnlp_edges
from rag.ingest.graph_builder import build_graph
from rag.ingest.orchestrator import run_ingest
from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.fetch import FetchResult
from rag.models.ids import generate_edge_id, generate_qdrant_point_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fetch_result(html: str, url: str = "http://example.com/page") -> FetchResult:
    b = html.encode()
    return FetchResult(
        status_code=200,
        content_bytes=b,
        headers={"content-type": "text/html"},
        url_final=url,
        content_hash=hashlib.sha256(b).hexdigest(),
        etag=None,
        last_modified=None,
    )


def _make_config(tmp_path: Path) -> CKBConfig:
    """Build a minimal CKBConfig pointing at tmp_path."""
    runtime = {
        "ckb_base_dir": str(tmp_path),
        "concurrency": {"fetch": 1, "render": 1, "parse": 1, "embed": 1, "embed_batch_size": 4},
        "budgets": {
            "fetch_timeout_s": 5,
            "fetch_retries": 0,
            "retry_backoff_s": [1],
            "render_timeout_s": 5,
            "parse_budget_s": 10,
            "per_source_total_budget_s": 30,
            "max_download_mb": 10,
            "same_domain_delay_s": 0.0,
            "unstructured_pdf_min_budget_s": 5,
        },
        "viability": {
            "viable_min_chars": 10,
            "alpha_min_ratio": 0.0,
            "boilerplate_dominance_ratio": 0.99,
            "api_viable_min_chars": 10,
        },
        "ocr": {"enabled": False, "trigger_min_chars": 500, "trigger_alpha_ratio": 0.35,
                "max_pages": 10, "budget_s": 30, "engine": "tesseract"},
        "chunking": {"target_tokens": 64, "overlap_tokens": 0, "max_tokens": 200,
                     "min_tokens": 1, "overlap_policy": "minimal"},
        "dedup": {"simhash_bits": 64, "hamming_threshold": 3,
                  "skip_embed_duplicates": True, "cluster_max_size": 50},
        "boilerplate": {"adaptive": False, "min_docs_floor": 100,
                        "min_freq_ratio": 0.99, "exclude_from_index": True},
        "graph": {"add_adjacency_edges": True, "add_parent_edges": True,
                  "suggested_edges_enabled": False,
                  "suggested_caps": {"per_chunk": 2, "per_doc": 100, "per_run": 5000}},
        "index": {"active_filter_required": True, "delete_old_doc_points": True},
        "spa_detection": {"text_min": 200},
        "quality": {
            "ok_threshold": 0.0,
            "weights": {"w_len": 0.15, "w_alpha": 0.20, "w_boiler": 0.15,
                        "w_repeat": 0.15, "w_struct": 0.15, "w_parse": 0.20},
            "feature_normalization": {
                "f_len_cap_chars": 50000, "f_alpha_floor": 0.0,
                "f_struct_richness_cap": 20, "f_boiler_min_compress": 0.10,
                "f_boiler_good_compress": 0.40, "f_ttr_cap": 0.70,
            },
            "parser_confidence_map": {
                "unstructured": 0.70, "trafilatura": 0.50, "pymupdf": 0.70,
                "pdfplumber": 0.55, "unstructured_pdf": 0.65, "tesseract": 0.40,
                "rendered_bonus": 0.10, "api": 1.0, "grobid": 0.95,
            },
        },
        "readiness": {"min_chunks": 1},
        "embedding": {
            "host": "http://localhost:11434",
            "model_id": "snowflake-arctic-embed2:568m",
            "dim": 1024,
            "context_tokens": 8192,
            "query_keep_alive": 0,
            "ingest_keep_alive": 0,
        },
        "bm25": {"algorithm": "okapi_bm25", "library": "rank_bm25", "k1": 1.5, "b": 0.75,
                 "stopword_filter": False, "stemming_enabled": False},
        "spacy": {"model": "en_core_web_sm"},
        "optional_services": {
            "grobid": {"enabled": False, "endpoint": "http://localhost:8070", "timeout_s": 5},
            "playwright": {"enabled": False},
            "lexnlp": {"enabled": False},
        },
        "api_fetcher": {"enabled": False, "wikipedia_enabled": False, "arxiv_enabled": False},
        "chunk_storage": {"inline_max_chars": 10000},
        "token_estimation": {"method": "char_ratio", "chars_per_token": 4},
        "context_prefix": {"enabled": False},
    }
    # Use direct constructor so ckb_base_dir is honoured — from_dict() reads
    # under the "ckb_config_yaml_defaults" key which tests don't supply.
    return CKBConfig(
        config_version="phase1_v1",
        runtime=runtime,
        ckb_base_dir=tmp_path,
    )


def _db_query(db_path: Path, sql: str, params=()):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# (a) Re-ingest with content change
# ---------------------------------------------------------------------------

URL_A = "http://example.com/page"
CKB_ID = "ckb_test20"


@pytest.fixture()
def config(tmp_path):
    return _make_config(tmp_path)


def _run_ingest_mocked(ckb_id, urls, config, html_content):
    """Run run_ingest with basic_fetch, embed_chunks, QdrantStore mocked."""
    fetch_result = _make_fetch_result(html_content)
    fake_vector = [0.0] * 1024

    with (
        patch("rag.ingest.pipeline.basic_fetch", return_value=fetch_result),
        patch("rag.ingest.pipeline.embed_chunks") as mock_embed,
        patch("rag.index.qdrant_store.QdrantStore.upsert"),
        patch("rag.index.qdrant_store.QdrantStore.delete") as mock_delete,
        patch("rag.index.qdrant_store.QdrantStore.ensure_collection"),
        patch("rag.index.bm25_store.BM25Store.build"),
        patch("rag.index.bm25_store.BM25Store.persist"),
        patch("rag.ingest.pipeline.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_lexnlp_available", return_value=False),
    ):
        # embed_chunks returns [(chunk, vector)] for each chunk passed
        mock_embed.side_effect = lambda chunks, runtime: [(c, fake_vector) for c in chunks]
        result = run_ingest(ckb_id, urls, config)
        return result, mock_delete


def test_a_reingest_content_change(config, tmp_path):
    """Re-ingest with changed content: old doc deactivated, new version created."""
    db_path = tmp_path / CKB_ID / "data.db"

    # First ingest
    result1, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")

    docs_v1 = _db_query(db_path, "SELECT * FROM doc")
    assert len(docs_v1) == 1
    assert docs_v1[0]["active"] == 1
    assert docs_v1[0]["version"] == 1
    chunks_v1 = _db_query(db_path, "SELECT * FROM chunk")
    assert len(chunks_v1) >= 1
    assert all(c["active"] == 1 for c in chunks_v1)

    # Second ingest — different content → different content_hash
    result2, mock_delete = _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "different " * 50 + "</p></body></html>")

    docs_after = _db_query(db_path, "SELECT * FROM doc ORDER BY version")
    assert len(docs_after) == 2, f"Expected 2 doc rows, got {len(docs_after)}"

    old_doc = next(d for d in docs_after if d["version"] == 1)
    new_doc = next(d for d in docs_after if d["version"] == 2)
    assert old_doc["active"] == 0, "Old doc should be deactivated"
    assert new_doc["active"] == 1, "New doc should be active"

    old_chunks = _db_query(db_path, "SELECT * FROM chunk WHERE doc_id=?", (old_doc["doc_id"],))
    new_chunks = _db_query(db_path, "SELECT * FROM chunk WHERE doc_id=?", (new_doc["doc_id"],))
    assert all(c["active"] == 0 for c in old_chunks), "Old chunks should be deactivated"
    assert all(c["active"] == 1 for c in new_chunks), "New chunks should be active"

    mock_delete.assert_called()
    call_args = mock_delete.call_args[0][0]
    assert len(call_args) > 0, "QdrantStore.delete should be called with non-empty list"

    # Result status should not be skipped
    assert result2.status in ("completed", "failed"), "Should not be skipped on changed content"


# ---------------------------------------------------------------------------
# (b) Unchanged content is skipped
# ---------------------------------------------------------------------------

def test_b_unchanged_content_skipped(config, tmp_path):
    """Re-ingest with same bytes: source skipped, no new doc, QdrantStore.delete not called."""
    db_path = tmp_path / CKB_ID / "data.db"
    html = "<html><body><p>" + "word " * 50 + "</p></body></html>"

    # First ingest
    _run_ingest_mocked(CKB_ID, [URL_A], config, html)
    docs_after_first = _db_query(db_path, "SELECT * FROM doc")
    assert len(docs_after_first) == 1

    # Second ingest — same bytes → same content_hash
    result2, mock_delete = _run_ingest_mocked(CKB_ID, [URL_A], config, html)

    docs_after_second = _db_query(db_path, "SELECT * FROM doc")
    assert len(docs_after_second) == 1, "No new doc should be created for unchanged content"

    chunks = _db_query(db_path, "SELECT * FROM chunk")
    assert all(c["active"] == 1 for c in chunks), "Original chunks should still be active"

    mock_delete.assert_not_called()
    assert result2.sources_skipped == 1


# ---------------------------------------------------------------------------
# (c) Add-later ingest (new URLs added on second run)
# ---------------------------------------------------------------------------

URL_B = "http://example.com/other"


def test_c_add_later_ingest(config, tmp_path):
    """First run with URL_A; second run with [URL_A (unchanged), URL_B (new)]."""
    db_path = tmp_path / CKB_ID / "data.db"
    html_a = "<html><body><p>" + "alpha " * 50 + "</p></body></html>"
    html_b = "<html><body><p>" + "beta " * 50 + "</p></body></html>"

    # First run: URL_A only
    fetch_a = _make_fetch_result(html_a, URL_A)
    with (
        patch("rag.ingest.pipeline.basic_fetch", return_value=fetch_a),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=lambda chunks, rt: [(c, [0.0]*1024) for c in chunks]),
        patch("rag.index.qdrant_store.QdrantStore.upsert"),
        patch("rag.index.qdrant_store.QdrantStore.delete"),
        patch("rag.index.qdrant_store.QdrantStore.ensure_collection"),
        patch("rag.index.bm25_store.BM25Store.build"),
        patch("rag.index.bm25_store.BM25Store.persist"),
        patch("rag.ingest.pipeline.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_lexnlp_available", return_value=False),
    ):
        run_ingest(CKB_ID, [URL_A], config)

    # Second run: URL_A (unchanged) + URL_B (new)
    fetch_b = _make_fetch_result(html_b, URL_B)

    def _side_effect_fetch(url, cfg):
        if "other" in url:
            return fetch_b
        return fetch_a  # same bytes → same hash → skipped

    with (
        patch("rag.ingest.pipeline.basic_fetch", side_effect=_side_effect_fetch),
        patch("rag.ingest.pipeline.embed_chunks", side_effect=lambda chunks, rt: [(c, [0.0]*1024) for c in chunks]),
        patch("rag.index.qdrant_store.QdrantStore.upsert"),
        patch("rag.index.qdrant_store.QdrantStore.delete"),
        patch("rag.index.qdrant_store.QdrantStore.ensure_collection"),
        patch("rag.index.bm25_store.BM25Store.build"),
        patch("rag.index.bm25_store.BM25Store.persist"),
        patch("rag.ingest.pipeline.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_lexnlp_available", return_value=False),
    ):
        result2 = run_ingest(CKB_ID, [URL_A, URL_B], config)

    # URL_A: exactly 1 doc row
    sources_a = _db_query(db_path, "SELECT * FROM source WHERE url_original=?", (URL_A,))
    docs_a = _db_query(db_path, "SELECT d.* FROM doc d JOIN source s ON d.source_id=s.source_id WHERE s.url_original=?", (URL_A,))
    assert len(sources_a) == 1, "URL_A should have exactly 1 source row"
    assert len(docs_a) == 1, "URL_A should have exactly 1 doc row (unchanged — no duplicate)"

    # URL_B: 1 doc row, not skipped
    docs_b = _db_query(db_path, "SELECT d.* FROM doc d JOIN source s ON d.source_id=s.source_id WHERE s.url_original=?", (URL_B,))
    assert len(docs_b) == 1, "URL_B should have 1 doc row"

    assert result2.sources_skipped == 1


# ---------------------------------------------------------------------------
# (d) GROBID mock: EdgeRecord(s) with provenance="grobid"
# ---------------------------------------------------------------------------

def _make_chunk(chunk_id: str, chunk_index: int, text: str, ckb_id: str = "ckb_test") -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        doc_id="doc_test",
        ckb_id=ckb_id,
        chunk_index=chunk_index,
        active=True,
        heading_path=[],
        chunk_type="paragraph",
        page=1,
        element_index_start=0,
        element_index_end=0,
        start_offset=0,
        end_offset=len(text),
        text_raw=text,
        text_norm=text,
        token_estimate=len(text) // 4,
        duplicate_of_chunk_id=None,
        boilerplate_flag=False,
        metadata_json={},
    )


def test_d_grobid_extractor_produces_cites_edges(config):
    """GROBID mock returns TEI XML with a bibr ref; extractor returns EdgeRecord(s)."""
    chunks = [
        _make_chunk("chk_001", 0, "introduction text"),
        _make_chunk("chk_002", 1, "as shown in [1] the results are clear"),
    ]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>as shown in "
        '<ref type="bibr">[1]</ref>'
        " the results are clear</p></body></text></TEI>"
    )

    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) >= 1
    edge = edges[0]
    assert edge.edge_type == "cites"
    assert edge.provenance == "grobid"
    assert edge.to_external_ref == "[1]"
    assert edge.to_chunk_id is None


# ---------------------------------------------------------------------------
# (e) LexNLP unavailable: graceful skip
# ---------------------------------------------------------------------------

def test_e_lexnlp_unavailable_graceful_skip(config):
    """check_lexnlp_available returns False without exception when lexnlp is absent."""
    # patch.dict with None causes 'import lexnlp' to raise ImportError regardless
    # of whether lexnlp is actually installed in the environment.
    with patch.dict("sys.modules", {"lexnlp": None}):
        available = check_lexnlp_available()

    assert available is False


def test_e_build_graph_no_lexnlp_edges(config):
    """build_graph with lexnlp_available=False produces no lexnlp-provenance edges."""
    chunks = [
        _make_chunk("chk_001", 0, "The court held per 42 U.S.C. § 1983."),
        _make_chunk("chk_002", 1, "See also Smith v. Jones, 123 F.3d 456 (2001)."),
    ]
    edges = build_graph(chunks, config, grobid_available=False, lexnlp_available=False)
    lexnlp_edges = [e for e in edges if e.provenance == "lexnlp"]
    assert lexnlp_edges == [], "No lexnlp edges should be produced when lexnlp_available=False"


# ---------------------------------------------------------------------------
# (a2) Triple re-ingest: v1 → v2 → v3 version accumulation
# ---------------------------------------------------------------------------

def test_a2_triple_reingest_version_accumulates(config, tmp_path):
    """Three ingests with different content each time: only v3 active, v1+v2 deactivated."""
    db_path = tmp_path / CKB_ID / "data.db"

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "alpha " * 50 + "</p></body></html>")
    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "beta " * 50 + "</p></body></html>")
    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "gamma " * 50 + "</p></body></html>")

    docs = _db_query(db_path, "SELECT * FROM doc ORDER BY version")
    assert len(docs) == 3, f"Expected 3 doc rows, got {len(docs)}"
    assert docs[0]["version"] == 1 and docs[0]["active"] == 0
    assert docs[1]["version"] == 2 and docs[1]["active"] == 0
    assert docs[2]["version"] == 3 and docs[2]["active"] == 1

    # Only v3 chunks active
    for doc in docs[:2]:
        old_chunks = _db_query(db_path, "SELECT active FROM chunk WHERE doc_id=?", (doc["doc_id"],))
        assert all(c["active"] == 0 for c in old_chunks), f"Doc v{doc['version']} chunks must be inactive"

    v3_chunks = _db_query(db_path, "SELECT active FROM chunk WHERE doc_id=?", (docs[2]["doc_id"],))
    assert all(c["active"] == 1 for c in v3_chunks)


# ---------------------------------------------------------------------------
# (a3) handle_reingest case (b): prior failed doc (active=0, no chunks)
# ---------------------------------------------------------------------------

def test_a3_prior_failed_doc_no_deactivation(config, tmp_path):
    """Case (b): prior doc with active=0 and no chunks → version=2 created, no Qdrant delete."""
    db_path = tmp_path / CKB_ID / "data.db"

    # First ingest creates doc v1 + chunks normally
    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")
    doc_v1 = _db_query(db_path, "SELECT * FROM doc")[0]

    # Simulate OCR non-viable failure state: doc.active=0, no chunks (pipeline exited early)
    conn = sqlite3.connect(str(db_path))
    conn.execute("UPDATE doc SET active=0 WHERE doc_id=?", (doc_v1["doc_id"],))
    conn.execute("DELETE FROM chunk WHERE doc_id=?", (doc_v1["doc_id"],))
    conn.commit()
    conn.close()

    # Re-ingest with different content → handle_reingest finds case (b), skips deactivation
    result2, mock_delete = _run_ingest_mocked(
        CKB_ID, [URL_A], config, "<html><body><p>" + "different " * 50 + "</p></body></html>"
    )

    docs_after = _db_query(db_path, "SELECT * FROM doc ORDER BY version")
    assert len(docs_after) == 2
    assert docs_after[0]["version"] == 1 and docs_after[0]["active"] == 0
    assert docs_after[1]["version"] == 2 and docs_after[1]["active"] == 1

    # Case (b) must not trigger Qdrant delete (no active chunks existed to clean up)
    mock_delete.assert_not_called()


# ---------------------------------------------------------------------------
# (a4) Edge cascade: edges from old chunks deactivated on re-ingest
# ---------------------------------------------------------------------------

def test_a4_edge_cascade_deactivated_on_reingest(config, tmp_path):
    """Edges attached to old chunks get active=0 when source is re-ingested with new content."""
    db_path = tmp_path / CKB_ID / "data.db"

    # First ingest — creates source, doc, chunks
    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")

    # Fetch the real chunk_id produced by the pipeline
    chunks = _db_query(db_path, "SELECT chunk_id, ckb_id FROM chunk WHERE active=1 LIMIT 1")
    assert chunks, "Expected at least one chunk after first ingest"
    chunk_id = chunks[0]["chunk_id"]
    ckb_id_db = chunks[0]["ckb_id"]

    # Manually attach a test edge to that chunk (simulates a citation edge from CP-12)
    conn = get_db(db_path)
    test_edge = EdgeRecord(
        edge_id=generate_edge_id(chunk_id, "10.1234/test", "references", "test"),
        ckb_id=ckb_id_db,
        from_chunk_id=chunk_id,
        to_chunk_id=None,
        to_external_ref="10.1234/test",
        edge_type="references",
        suggested=False,
        active=True,
        confidence=0.9,
        provenance="test",
        evidence_json=None,
        created_at="2026-01-01T00:00:00",
    )
    bulk_insert_edges(conn, [test_edge])
    conn.close()

    edge_before = _db_query(db_path, "SELECT active FROM edge WHERE from_chunk_id=?", (chunk_id,))
    assert edge_before[0]["active"] == 1

    # Re-ingest with different content → triggers handle_reingest → cascade deactivation
    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "different " * 50 + "</p></body></html>")

    edge_after = _db_query(db_path, "SELECT active FROM edge WHERE from_chunk_id=?", (chunk_id,))
    assert edge_after[0]["active"] == 0, "Edge from old chunk must be deactivated on re-ingest"


# ---------------------------------------------------------------------------
# (a5) source.content_hash updated after re-ingest with changed content
# ---------------------------------------------------------------------------

def test_a5_source_content_hash_updated(config, tmp_path):
    """After re-ingest with changed content, source.content_hash reflects the new bytes."""
    db_path = tmp_path / CKB_ID / "data.db"
    html_v2 = "<html><body><p>" + "different " * 50 + "</p></body></html>"
    expected_hash = hashlib.sha256(html_v2.encode()).hexdigest()

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")
    _run_ingest_mocked(CKB_ID, [URL_A], config, html_v2)

    sources = _db_query(db_path, "SELECT content_hash FROM source")
    assert len(sources) == 1
    assert sources[0]["content_hash"] == expected_hash, (
        f"source.content_hash should be {expected_hash[:12]}… after re-ingest, "
        f"got {str(sources[0]['content_hash'])[:12]}…"
    )


# ---------------------------------------------------------------------------
# (a6) source.ingest_run_id updated to the new run on re-ingest
# ---------------------------------------------------------------------------

def test_a6_source_ingest_run_updated(config, tmp_path):
    """After re-ingest with changed content, source.ingest_run_id refers to the new run."""
    db_path = tmp_path / CKB_ID / "data.db"

    result1, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")
    result2, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "different " * 50 + "</p></body></html>")

    sources = _db_query(db_path, "SELECT ingest_run_id FROM source")
    assert len(sources) == 1
    assert sources[0]["ingest_run_id"] == result2.ingest_run_id, (
        "source.ingest_run_id must be updated to the second run's ID"
    )
    assert sources[0]["ingest_run_id"] != result1.ingest_run_id


# ---------------------------------------------------------------------------
# (a7) All chunks deactivated on re-ingest of a multi-chunk doc
# ---------------------------------------------------------------------------

def test_a7_all_chunks_deactivated_multi_chunk(config, tmp_path):
    """Every chunk of a multi-chunk doc is deactivated — not just some — on re-ingest."""
    db_path = tmp_path / CKB_ID / "data.db"

    # Three paragraphs, each ~300 chars (>target_tokens=64*4=256) → at least 3 chunks
    para = "word " * 60
    html_v1 = f"<html><body><p>{para}</p><p>{para}</p><p>{para}</p></body></html>"
    html_v2 = f"<html><body><p>{'diff ' * 60}</p><p>{'text ' * 60}</p></body></html>"

    _run_ingest_mocked(CKB_ID, [URL_A], config, html_v1)
    chunks_v1 = _db_query(db_path, "SELECT doc_id FROM chunk WHERE active=1")
    assert len(chunks_v1) >= 2, f"Expected multiple chunks from multi-para doc, got {len(chunks_v1)}"
    old_doc_id = chunks_v1[0]["doc_id"]

    _run_ingest_mocked(CKB_ID, [URL_A], config, html_v2)

    old_chunks = _db_query(db_path, "SELECT active FROM chunk WHERE doc_id=?", (old_doc_id,))
    assert len(old_chunks) >= 2
    assert all(c["active"] == 0 for c in old_chunks), (
        f"ALL old chunks must be deactivated, active flags: {[c['active'] for c in old_chunks]}"
    )


# ---------------------------------------------------------------------------
# (a8) deactivate_edges_by_chunks: empty list guard (no SQLite syntax error)
# ---------------------------------------------------------------------------

def test_a8_deactivate_edges_empty_list_no_crash(tmp_path):
    """deactivate_edges_by_chunks([]) returns 0 and does not raise a SQLite syntax error."""
    db_path = tmp_path / "unit.db"
    conn = get_db(db_path)
    create_all_tables(conn)

    result = deactivate_edges_by_chunks(conn, [])
    conn.close()

    assert result == 0


# ---------------------------------------------------------------------------
# (b2) sources_skipped counter appears in the ingest_run stats_json
# ---------------------------------------------------------------------------

def test_b2_sources_skipped_in_stats_json(config, tmp_path):
    """sources_skipped is persisted in the ingest_run stats_json, not just IngestResult."""
    db_path = tmp_path / CKB_ID / "data.db"
    html = "<html><body><p>" + "word " * 50 + "</p></body></html>"

    _run_ingest_mocked(CKB_ID, [URL_A], config, html)
    result2, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, html)  # unchanged → skipped

    assert result2.sources_skipped == 1

    # The stats are also written into the ingest_run row (for manifest/report consumers)
    run_rows = _db_query(
        db_path,
        "SELECT stats_json FROM ingest_run WHERE ingest_run_id=?",
        (result2.ingest_run_id,),
    )
    assert run_rows, "ingest_run row must exist for the second run"
    stats = json.loads(run_rows[0]["stats_json"])
    assert "sources_skipped" in stats, "stats_json must contain sources_skipped key"
    assert stats["sources_skipped"] == 1


# ---------------------------------------------------------------------------
# (d2) GROBID: any network exception → returns [] without raising
# ---------------------------------------------------------------------------

def test_d2_grobid_network_error_returns_empty(config):
    """GROBID network failure (ConnectError) returns [] without raising."""
    chunks = [_make_chunk("chk_001", 0, "introduction text")]

    with patch(
        "rag.ingest.edge_extractors.grobid_extractor.httpx.post",
        side_effect=httpx.ConnectError("connection refused"),
    ):
        edges = extract_grobid_edges(chunks, config)

    assert edges == []


# ---------------------------------------------------------------------------
# (d3) GROBID: malformed TEI XML → returns [] without raising
# ---------------------------------------------------------------------------

def test_d3_grobid_malformed_xml_returns_empty(config):
    """GROBID response with unparseable XML returns [] without raising."""
    chunks = [_make_chunk("chk_001", 0, "text")]

    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = "<<NOT VALID XML AT ALL %%% "

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert edges == []


# ---------------------------------------------------------------------------
# (d5) GROBID: all EdgeRecord fields are correct
# ---------------------------------------------------------------------------

def test_d5_grobid_edge_fields_complete(config):
    """GROBID EdgeRecord has correct confidence, active, suggested, ckb_id, to_chunk_id."""
    chunks = [_make_chunk("chk_001", 0, "as shown in [2]", ckb_id="ckb_fields_test")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>as shown in "
        '<ref type="bibr">[2]</ref>'
        "</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) >= 1
    e = edges[0]
    assert e.edge_type == "cites"
    assert e.provenance == "grobid"
    assert e.confidence == 0.9
    assert e.suggested is False
    assert e.active is True
    assert e.ckb_id == "ckb_fields_test"
    assert e.to_chunk_id is None
    assert e.to_external_ref == "[2]"
    assert e.edge_id.startswith("edge_")


# ---------------------------------------------------------------------------
# (d6) GROBID: edge_id is deterministic — same input produces same edge_id
# ---------------------------------------------------------------------------

def test_d6_grobid_edge_id_deterministic(config):
    """Calling extract_grobid_edges twice with identical input yields identical edge_ids."""
    chunks = [_make_chunk("chk_001", 0, "see [3]")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>see "
        '<ref type="bibr">[3]</ref>'
        "</p></body></text></TEI>"
    )

    def _mock_post(*args, **kwargs):
        r = MagicMock()
        r.raise_for_status.return_value = None
        r.text = tei_xml
        return r

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", side_effect=_mock_post):
        edges1 = extract_grobid_edges(chunks, config)

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", side_effect=_mock_post):
        edges2 = extract_grobid_edges(chunks, config)

    assert edges1 and edges2
    assert edges1[0].edge_id == edges2[0].edge_id, "edge_id must be deterministic for same input"


# ---------------------------------------------------------------------------
# (d7) GROBID wiring: build_graph with grobid_available=True includes GROBID edges
# ---------------------------------------------------------------------------

def test_d7_grobid_wiring_in_build_graph(config):
    """build_graph with grobid_available=True calls the GROBID extractor and includes its edges."""
    chunks = [
        _make_chunk("chk_001", 0, "Introduction"),
        _make_chunk("chk_002", 1, "See [1] for details"),
    ]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>See "
        '<ref type="bibr">[1]</ref>'
        " for details</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = build_graph(chunks, config, grobid_available=True, lexnlp_available=False)

    grobid_edges = [e for e in edges if e.provenance == "grobid"]
    assert len(grobid_edges) >= 1, (
        "build_graph must include GROBID edges when grobid_available=True"
    )


# ---------------------------------------------------------------------------
# (d2b) GROBID: HTTP error status (raise_for_status fires) → returns []
# ---------------------------------------------------------------------------

def test_d2b_grobid_http_error_status_returns_empty(config):
    """GROBID HTTP 500 response (raise_for_status raises) returns [] without raising."""
    chunks = [_make_chunk("chk_001", 0, "text")]

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = Exception("HTTP 500 Internal Server Error")

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert edges == []


# ---------------------------------------------------------------------------
# (d2c) GROBID: char-level offset resolves ref to correct chunk
# ---------------------------------------------------------------------------

def test_d2c_grobid_offset_resolution_maps_to_correct_chunk(config):
    """When <ref start=N> is present, from_chunk_id resolves to the chunk whose span contains N."""
    # chunk0: "introduction" (12 chars), offset 0–11
    # separator: \n\n (2 chars)
    # chunk1: "as shown in [1]" (15 chars), offset 14–28
    chunks = [
        _make_chunk("chk_001", 0, "introduction"),
        _make_chunk("chk_002", 1, "as shown in [1]"),
    ]

    # start="14" falls inside chunk1's span (cumulative_offset=14)
    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>as shown in "
        '<ref type="bibr" start="14">[1]</ref>'
        "</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) == 1
    assert edges[0].from_chunk_id == "chk_002", (
        f"start=14 falls in chunk1's span (offset 14–28); expected chk_002, got {edges[0].from_chunk_id}"
    )


# ---------------------------------------------------------------------------
# (d2d) GROBID: all bibr refs extracted, not just the first
# ---------------------------------------------------------------------------

def test_d2d_grobid_multiple_refs_all_extracted(config):
    """All <ref type='bibr'> elements are extracted — not only the first one."""
    chunks = [_make_chunk("chk_001", 0, "text with refs [1] [2] [3]")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>text with refs "
        '<ref type="bibr">[1]</ref> '
        '<ref type="bibr">[2]</ref> '
        '<ref type="bibr">[3]</ref>'
        "</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) == 3, f"Expected 3 edges for 3 bibr refs, got {len(edges)}"
    refs = {e.to_external_ref for e in edges}
    assert refs == {"[1]", "[2]", "[3]"}


# ---------------------------------------------------------------------------
# (d2e) GROBID: bibr ref with empty text is silently skipped
# ---------------------------------------------------------------------------

def test_d2e_grobid_empty_ref_text_filtered(config):
    """A <ref type='bibr'/> with no text content is skipped; valid refs still extracted."""
    chunks = [_make_chunk("chk_001", 0, "text")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>text "
        '<ref type="bibr"/>'          # empty — should be skipped
        '<ref type="bibr">[1]</ref>'  # valid
        "</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) == 1
    assert edges[0].to_external_ref == "[1]"


# ---------------------------------------------------------------------------
# (a4b) deactivate_edges_by_chunks: to_chunk_id path
# ---------------------------------------------------------------------------

def test_a4b_deactivate_edges_via_to_chunk_id(tmp_path):
    """deactivate_edges_by_chunks deactivates edges matched on to_chunk_id, not only from_chunk_id."""
    db_path = tmp_path / "unit.db"
    conn = get_db(db_path)
    conn.execute("PRAGMA foreign_keys=OFF")   # unit test — skip full FK chain
    create_all_tables(conn)

    conn.execute(
        "INSERT INTO edge (edge_id, ckb_id, from_chunk_id, to_chunk_id, to_external_ref, "
        "edge_type, suggested, active, confidence, provenance, evidence_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("edge_via_to", "ckb1", "unrelated_chunk", "target_chunk",
         None, "adjacent", 0, 1, 0.9, "test", None, "2026-01-01T00:00:00"),
    )
    conn.commit()

    count = deactivate_edges_by_chunks(conn, ["target_chunk"])
    conn.close()

    rows = _db_query(db_path, "SELECT active FROM edge WHERE edge_id='edge_via_to'")
    assert rows[0]["active"] == 0, "Edge matched via to_chunk_id must be deactivated"
    assert count == 1


# ---------------------------------------------------------------------------
# (a4c) handle_reingest: Qdrant delete failure is non-fatal
# ---------------------------------------------------------------------------

def test_a4c_handle_reingest_qdrant_delete_failure_nonfatal(config, tmp_path):
    """If QdrantStore.delete raises during handle_reingest, re-ingest completes normally."""
    db_path = tmp_path / CKB_ID / "data.db"

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")

    fetch_result = _make_fetch_result("<html><body><p>" + "different " * 50 + "</p></body></html>")
    fake_vector = [0.0] * 1024

    with (
        patch("rag.ingest.pipeline.basic_fetch", return_value=fetch_result),
        patch("rag.ingest.pipeline.embed_chunks") as mock_embed,
        patch("rag.index.qdrant_store.QdrantStore.upsert"),
        patch("rag.index.qdrant_store.QdrantStore.delete", side_effect=Exception("Qdrant down")),
        patch("rag.index.qdrant_store.QdrantStore.ensure_collection"),
        patch("rag.index.bm25_store.BM25Store.build"),
        patch("rag.index.bm25_store.BM25Store.persist"),
        patch("rag.ingest.pipeline.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_lexnlp_available", return_value=False),
    ):
        mock_embed.side_effect = lambda chunks, runtime: [(c, fake_vector) for c in chunks]
        result = run_ingest(CKB_ID, [URL_A], config)

    # Qdrant error must not abort the re-ingest — version 2 doc must still be created
    docs = _db_query(db_path, "SELECT * FROM doc ORDER BY version")
    assert len(docs) == 2, "Re-ingest must create doc v2 even when Qdrant.delete fails"
    assert docs[1]["version"] == 2 and docs[1]["active"] == 1
    assert docs[0]["active"] == 0


# ---------------------------------------------------------------------------
# (a4d) QdrantStore.delete called with the exact point IDs of old chunks
# ---------------------------------------------------------------------------

def test_a4d_qdrant_delete_called_with_correct_point_ids(config, tmp_path):
    """QdrantStore.delete receives exactly the uuid5 point IDs for the deactivated chunks."""
    db_path = tmp_path / CKB_ID / "data.db"

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")

    old_chunk_ids = [r["chunk_id"] for r in _db_query(db_path, "SELECT chunk_id FROM chunk WHERE active=1")]
    expected_point_ids = {str(generate_qdrant_point_id(cid)) for cid in old_chunk_ids}

    fetch_result = _make_fetch_result("<html><body><p>" + "different " * 50 + "</p></body></html>")
    fake_vector = [0.0] * 1024

    with (
        patch("rag.ingest.pipeline.basic_fetch", return_value=fetch_result),
        patch("rag.ingest.pipeline.embed_chunks") as mock_embed,
        patch("rag.index.qdrant_store.QdrantStore.upsert"),
        patch("rag.index.qdrant_store.QdrantStore.delete") as mock_delete,
        patch("rag.index.qdrant_store.QdrantStore.ensure_collection"),
        patch("rag.index.bm25_store.BM25Store.build"),
        patch("rag.index.bm25_store.BM25Store.persist"),
        patch("rag.ingest.pipeline.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_playwright_available", return_value=False),
        patch("rag.ingest.orchestrator.check_grobid_available", return_value=False),
        patch("rag.ingest.orchestrator.check_lexnlp_available", return_value=False),
    ):
        mock_embed.side_effect = lambda chunks, runtime: [(c, fake_vector) for c in chunks]
        run_ingest(CKB_ID, [URL_A], config)

    mock_delete.assert_called_once()
    actual_point_ids = set(mock_delete.call_args[0][0])
    assert actual_point_ids == expected_point_ids, (
        f"Wrong point IDs passed to delete.\n"
        f"Expected: {expected_point_ids}\nGot: {actual_point_ids}"
    )


# ---------------------------------------------------------------------------
# (e2) extract_lexnlp_edges: empty chunk list returns []
# ---------------------------------------------------------------------------

def test_e2_lexnlp_extract_empty_chunks_returns_empty(config):
    """extract_lexnlp_edges([]) returns [] immediately without attempting any import."""
    result = extract_lexnlp_edges([], config)
    assert result == []


# ---------------------------------------------------------------------------
# (e3) extract_lexnlp_edges: ImportError inside function returns []
# ---------------------------------------------------------------------------

def test_e3_lexnlp_extract_import_error_returns_empty(config):
    """extract_lexnlp_edges returns [] when lexnlp is absent at call time (runtime import fails)."""
    chunks = [_make_chunk("chk_001", 0, "42 U.S.C. § 1983")]

    with patch.dict("sys.modules", {
        "lexnlp": None,
        "lexnlp.extract": None,
        "lexnlp.extract.en": None,
        "lexnlp.extract.en.citations": None,
    }):
        result = extract_lexnlp_edges(chunks, config)

    assert result == []


# ---------------------------------------------------------------------------
# (e4) extract_lexnlp_edges: per-chunk exception does not abort remaining chunks
# ---------------------------------------------------------------------------

def test_e4_lexnlp_extract_per_chunk_exception_continues(config):
    """A per-chunk exception is caught; extraction continues for subsequent chunks."""
    chunks = [
        _make_chunk("chk_001", 0, "first chunk text"),
        _make_chunk("chk_002", 1, "second chunk text"),
    ]

    call_count = [0]

    def _get_citations_side_effect(text):
        call_count[0] += 1
        if call_count[0] == 1:
            raise RuntimeError("NLP crash on chunk 1")
        return []  # chunk 2 succeeds with no citations

    mock_citations_mod = MagicMock()
    mock_citations_mod.get_citations = _get_citations_side_effect

    with patch.dict("sys.modules", {
        "lexnlp": MagicMock(),
        "lexnlp.extract": MagicMock(),
        "lexnlp.extract.en": MagicMock(),
        "lexnlp.extract.en.citations": mock_citations_mod,
    }):
        result = extract_lexnlp_edges(chunks, config)

    assert isinstance(result, list)
    assert call_count[0] == 2, "Both chunks must be attempted even after first chunk raises"


# ---------------------------------------------------------------------------
# (b3) sources_skipped not counted in sources_ok or sources_degraded
# ---------------------------------------------------------------------------

def test_b3_sources_skipped_not_counted_in_ok_or_degraded(config, tmp_path):
    """A skipped source (quality_tier=None) must not appear in ok or degraded counts."""
    html = "<html><body><p>" + "word " * 50 + "</p></body></html>"

    result1, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, html)
    assert result1.sources_ok + result1.sources_degraded >= 1, "First run must produce at least one ok/degraded source"

    result2, _ = _run_ingest_mocked(CKB_ID, [URL_A], config, html)  # unchanged → skipped

    assert result2.sources_skipped == 1
    assert result2.sources_ok == 0, "Skipped source must not be counted as ok"
    assert result2.sources_degraded == 0, "Skipped source must not be counted as degraded"
    assert result2.sources_failed == 0


# ---------------------------------------------------------------------------
# (b4) multiple unchanged URLs in one run → sources_skipped reflects full count
# ---------------------------------------------------------------------------

def test_b4_multiple_unchanged_urls_skipped_count(config, tmp_path):
    """When both URL_A and URL_B are unchanged on re-run, sources_skipped==2."""
    html_a = "<html><body><p>" + "alpha " * 50 + "</p></body></html>"
    html_b = "<html><body><p>" + "beta " * 50 + "</p></body></html>"

    fetch_a = _make_fetch_result(html_a, URL_A)
    fetch_b = _make_fetch_result(html_b, URL_B)

    def _both_fetch(url, cfg):
        return fetch_b if "other" in url else fetch_a

    shared_patch_specs = [
        ("rag.ingest.pipeline.embed_chunks", dict(side_effect=lambda chunks, rt: [(c, [0.0] * 1024) for c in chunks])),
        ("rag.index.qdrant_store.QdrantStore.upsert", {}),
        ("rag.index.qdrant_store.QdrantStore.delete", {}),
        ("rag.index.qdrant_store.QdrantStore.ensure_collection", {}),
        ("rag.index.bm25_store.BM25Store.build", {}),
        ("rag.index.bm25_store.BM25Store.persist", {}),
        ("rag.ingest.pipeline.check_playwright_available", dict(return_value=False)),
        ("rag.ingest.orchestrator.check_playwright_available", dict(return_value=False)),
        ("rag.ingest.orchestrator.check_grobid_available", dict(return_value=False)),
        ("rag.ingest.orchestrator.check_lexnlp_available", dict(return_value=False)),
    ]

    # First run: ingest both URLs
    with ExitStack() as stack:
        stack.enter_context(patch("rag.ingest.pipeline.basic_fetch", side_effect=_both_fetch))
        for target, kwargs in shared_patch_specs:
            stack.enter_context(patch(target, **kwargs))
        run_ingest(CKB_ID, [URL_A, URL_B], config)

    # Second run: both unchanged
    with ExitStack() as stack:
        stack.enter_context(patch("rag.ingest.pipeline.basic_fetch", side_effect=_both_fetch))
        for target, kwargs in shared_patch_specs:
            stack.enter_context(patch(target, **kwargs))
        result2 = run_ingest(CKB_ID, [URL_A, URL_B], config)

    assert result2.sources_skipped == 2
    assert result2.sources_ok + result2.sources_degraded == 0


# ---------------------------------------------------------------------------
# (d2f) GROBID: valid XML with no bibr refs returns []
# ---------------------------------------------------------------------------

def test_d2f_grobid_no_bibr_refs_returns_empty(config):
    """TEI XML with no <ref type='bibr'> elements at all returns []."""
    chunks = [_make_chunk("chk_001", 0, "plain text with no citations")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>plain text with no citations</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert edges == []


# ---------------------------------------------------------------------------
# (d2g) GROBID: non-bibr ref types (figure, table) are ignored
# ---------------------------------------------------------------------------

def test_d2g_grobid_non_bibr_ref_types_ignored(config):
    """<ref type='figure'> and <ref type='table'> are ignored; only type='bibr' extracted."""
    chunks = [_make_chunk("chk_001", 0, "see Figure 1 and Table 2 and [1]")]

    tei_xml = (
        '<?xml version="1.0"?>'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<text><body><p>see "
        '<ref type="figure">Figure 1</ref>'
        " and "
        '<ref type="table">Table 2</ref>'
        " and "
        '<ref type="bibr">[1]</ref>'
        "</p></body></text></TEI>"
    )
    mock_response = MagicMock()
    mock_response.raise_for_status.return_value = None
    mock_response.text = tei_xml

    with patch("rag.ingest.edge_extractors.grobid_extractor.httpx.post", return_value=mock_response):
        edges = extract_grobid_edges(chunks, config)

    assert len(edges) == 1, f"Only the bibr ref should be extracted, got {len(edges)}"
    assert edges[0].to_external_ref == "[1]"


# ---------------------------------------------------------------------------
# (db1) deactivate_chunks_by_doc: returns correct chunk_ids, doc with no chunks returns []
# ---------------------------------------------------------------------------

def test_db1_deactivate_chunks_by_doc_returns_ids(config, tmp_path):
    """deactivate_chunks_by_doc returns the exact set of chunk_ids it deactivated."""
    db_path = tmp_path / CKB_ID / "data.db"

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")

    doc = _db_query(db_path, "SELECT doc_id FROM doc WHERE active=1")[0]
    expected_ids = {r["chunk_id"] for r in _db_query(db_path, "SELECT chunk_id FROM chunk WHERE active=1")}

    conn = get_db(db_path)
    returned_ids = deactivate_chunks_by_doc(conn, doc["doc_id"])
    conn.close()

    assert set(returned_ids) == expected_ids, "Return value must be the exact deactivated chunk_ids"
    deactivated = _db_query(db_path, "SELECT active FROM chunk WHERE doc_id=?", (doc["doc_id"],))
    assert all(c["active"] == 0 for c in deactivated)


def test_db2_deactivate_chunks_by_doc_no_chunks_returns_empty(config, tmp_path):
    """deactivate_chunks_by_doc on a doc_id with no chunk rows returns [] without error."""
    db_path = tmp_path / CKB_ID / "data.db"

    _run_ingest_mocked(CKB_ID, [URL_A], config, "<html><body><p>" + "word " * 50 + "</p></body></html>")
    doc = _db_query(db_path, "SELECT doc_id FROM doc WHERE active=1")[0]

    # Delete all chunks to simulate an empty-chunk doc (OCR non-viable state)
    conn_setup = sqlite3.connect(str(db_path))
    conn_setup.execute("DELETE FROM chunk WHERE doc_id=?", (doc["doc_id"],))
    conn_setup.commit()
    conn_setup.close()

    conn = get_db(db_path)
    returned_ids = deactivate_chunks_by_doc(conn, doc["doc_id"])
    conn.close()

    assert returned_ids == [], "No chunks → must return empty list without raising"


# ---------------------------------------------------------------------------
# (e5) extract_lexnlp_edges: happy path with mocked library
# ---------------------------------------------------------------------------

def test_e5_lexnlp_extract_happy_path(config):
    """extract_lexnlp_edges returns correct EdgeRecords when lexnlp finds citations."""
    chunks = [_make_chunk("chk_001", 0, "the statute 42 U.S.C. § 1983 applies", ckb_id="ckb_lex_test")]

    mock_citations_mod = MagicMock()
    mock_citations_mod.get_citations.return_value = [{"reporter": "U.S.C.", "section": "1983"}]

    with patch.dict("sys.modules", {
        "lexnlp": MagicMock(),
        "lexnlp.extract": MagicMock(),
        "lexnlp.extract.en": MagicMock(),
        "lexnlp.extract.en.citations": mock_citations_mod,
    }):
        result = extract_lexnlp_edges(chunks, config)

    assert len(result) >= 1
    edge = result[0]
    assert edge.edge_type == "references"
    assert edge.provenance == "lexnlp"
    assert edge.confidence == 0.9
    assert edge.from_chunk_id == "chk_001"
    assert edge.to_chunk_id is None
    assert edge.active is True
    assert edge.suggested is False
    assert edge.ckb_id == "ckb_lex_test"
    assert edge.to_external_ref, "to_external_ref must be a non-empty string"
    assert edge.edge_id.startswith("edge_")
