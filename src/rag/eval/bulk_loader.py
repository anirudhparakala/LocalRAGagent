"""Bulk-text loader for benchmark documents.

Ingests pre-cleaned text documents into a benchmark CKB without the URL fetcher.
Replicates the full production ingest pipeline:
  chunk → validate → dedup → graph edges → embed → Qdrant → BM25

Per BENCHMARK_SPEC.md CP-B02 (amended to include graph building so benchmark
numbers reflect actual production system quality).
"""

import json as _json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from ..config import CKBConfig
from ..db.ops_chunk import bulk_insert_chunks
from ..db.ops_edge import bulk_insert_edges
from ..index.bm25_store import BM25Store
from ..index.embedder import embed_chunks
from ..index.metadata_denorm import denormalize_metadata
from ..index.qdrant_store import QdrantStore
from ..ingest.chunk_validator import validate_chunks
from ..ingest.chunker import chunk_document
from ..ingest.dedup import deduplicate_chunks
from ..ingest.graph_builder import build_graph
from ..models.edge import EdgeRecord
from ..models.elements import DocumentElement
from ..models.ids import generate_doc_id, generate_source_id

log = logging.getLogger(__name__)


def bulk_load_documents(
    documents: List[Dict[str, str]],   # [{"doc_id": str, "title": str, "text": str, "canonical_url": str}]
    ckb_id: str,
    dataset_name: str,
    ckb_config: CKBConfig,
    conn: sqlite3.Connection,
    bm25_store: BM25Store,
    qdrant_store: QdrantStore,
    ingest_run_id: str,
) -> Dict[str, str]:
    """Ingest documents into benchmark CKB. Returns doc_id → canonical_url mapping.

    Replicates the full production pipeline per document:
      chunk → validate → dedup → graph_builder → embed → Qdrant upsert
    Then builds BM25 once after all documents are committed to SQLite.
    """
    doc_ingest_batch = 200
    ckb_base = ckb_config.ckb_base_dir

    doc_id_map: Dict[str, str] = {}
    accumulated_chunks: List = []
    accumulated_edges: List[EdgeRecord] = []
    failed_docs: List[str] = []
    total_docs = len(documents)

    for doc_idx, doc in enumerate(documents):
        canonical_url = doc["canonical_url"]
        dataset_doc_id = doc["doc_id"]

        try:
            source_id = generate_source_id(canonical_url)

            # Insert source row directly (ops_source.insert_source calls commit — skip it)
            conn.execute(
                """
                INSERT OR IGNORE INTO source
                    (source_id, ckb_id, ingest_run_id, url_original,
                     canonical_url, url_final, domain, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id, ckb_id, ingest_run_id, canonical_url,
                    canonical_url, canonical_url, dataset_name, "completed",
                ),
            )

            doc_id = generate_doc_id(source_id, version=1)

            # Insert doc row directly (ops_doc.insert_doc calls commit — skip it)
            conn.execute(
                """
                INSERT OR IGNORE INTO doc
                    (doc_id, source_id, ckb_id, version, active, title,
                     language, doc_type, parser_used, ocr_used,
                     quality_tier, quality_score, quality_signals_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id, source_id, ckb_id, 1, True,
                    doc.get("title") or "",
                    "en", "article", "bulk_loader", False,
                    "OK", 1.0, _json.dumps({}),
                ),
            )

            # Construct DocumentElements — benchmark text is pre-cleaned, skip normalize_text
            elements = [
                DocumentElement(
                    element_id=0,
                    element_type="Title",
                    text=doc.get("title") or "",
                    metadata={},
                ),
                DocumentElement(
                    element_id=1,
                    element_type="NarrativeText",
                    text=doc.get("text") or "",
                    metadata={},
                ),
            ]

            # ── Production pipeline replicated exactly ──────────────────────
            # 1. Chunk
            chunks = chunk_document(
                elements,
                doc_id=doc_id,
                ckb_id=ckb_id,
                config=ckb_config,
                url_final=canonical_url,
            )

            # 2. Validate + repair
            chunks, _report = validate_chunks(chunks, ckb_config)

            # 3. Dedup (mutates chunk.duplicate_of_chunk_id in-place)
            deduplicate_chunks(chunks, ckb_config.runtime)

            # 4. Graph edges (adjacency + parent) — mirrors pipeline.py:581-587
            try:
                doc_edges = build_graph(
                    chunks,
                    ckb_config,
                    grobid_available=False,   # not available in bulk loader
                    lexnlp_available=False,   # not available in bulk loader
                )
                accumulated_edges.extend(doc_edges)
            except Exception as e:
                log.warning("Graph build failed for doc %s: %s", doc_id, e)
            # ────────────────────────────────────────────────────────────────

            doc_id_map[dataset_doc_id] = canonical_url
            accumulated_chunks.extend(chunks)

        except Exception as e:
            log.warning("Failed to process doc %s (%s): %s", dataset_doc_id, canonical_url, e)
            failed_docs.append(dataset_doc_id)

        # Flush batch
        should_flush = (
            len(accumulated_chunks) > 0
            and (
                (doc_idx + 1) % doc_ingest_batch == 0
                or doc_idx == total_docs - 1
            )
        )

        if should_flush:
            _flush_batch(
                conn, accumulated_chunks, accumulated_edges,
                ckb_base, ckb_id, qdrant_store, ckb_config,
            )
            accumulated_chunks.clear()
            accumulated_edges.clear()

            # Check failure rate
            processed = doc_idx + 1
            fail_rate = len(failed_docs) / max(1, processed)
            if fail_rate > 0.10:
                raise RuntimeError(
                    f"Bulk loader failure rate {fail_rate:.1%} exceeds 10% "
                    f"threshold after {processed} docs ({len(failed_docs)} failed)"
                )

    # Final flush
    if accumulated_chunks:
        _flush_batch(
            conn, accumulated_chunks, accumulated_edges,
            ckb_base, ckb_id, qdrant_store, ckb_config,
        )
        accumulated_chunks.clear()
        accumulated_edges.clear()

    # BM25 — one full rebuild after all docs are in SQLite
    log.info("Building BM25 index for %s ...", ckb_id)
    bm25_store.build(conn)
    bm25_store.persist()
    log.info("BM25 index persisted to %s", bm25_store.index_dir)

    log.info(
        "bulk_load_documents complete: %d docs, %d failed, doc_id_map size=%d",
        total_docs, len(failed_docs), len(doc_id_map),
    )
    return doc_id_map


def _flush_batch(
    conn: sqlite3.Connection,
    chunks: List,
    edges: List[EdgeRecord],
    ckb_base: Path,
    ckb_id: str,
    qdrant_store: QdrantStore,
    ckb_config: CKBConfig,
) -> None:
    """Insert chunks + edges to SQLite, denormalize metadata, embed, upsert to Qdrant."""
    storage_base = ckb_base / ckb_id / "chunks"
    storage_base.mkdir(parents=True, exist_ok=True)

    # Chunks first (edges FK → chunks)
    bulk_insert_chunks(conn, chunks, storage_base=storage_base)

    # Edges (adjacency + parent; inserted after chunks so FKs resolve)
    if edges:
        edge_count = bulk_insert_edges(conn, edges)
        log.debug("Inserted %d edges for batch of %d chunks", edge_count, len(chunks))

    # Denormalize doc-level fields into chunk.metadata_json for Qdrant payload
    denormalize_metadata(conn, chunks)

    # Embed (skips dup/boilerplate-flagged chunks internally)
    chunks_with_vectors = embed_chunks(chunks, ckb_config.runtime)
    if chunks_with_vectors:
        qdrant_store.upsert(chunks_with_vectors)
