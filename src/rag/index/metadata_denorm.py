"""Metadata denormalization for indexing.

Copies 10 fields from doc/source tables into chunk.metadata_json before embedding.
Per ADR-0004 D1.
"""

import logging
import sqlite3
import json
from typing import List

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)


def denormalize_metadata(
    conn: sqlite3.Connection,
    chunks: List[ChunkRecord],
) -> List[ChunkRecord]:
    """Denormalize metadata from doc/source tables into chunk.metadata_json.

    Runs BEFORE embedding. Queries doc + source tables once per unique doc_id.
    Copies 10 fields into metadata_json and persists to SQLite.

    Fields copied (per ADR-0004 D1):
    - source_id (from source table via doc.source_id join)
    - doc_quality_score (from doc.quality_score)
    - doc_quality_tier (from doc.quality_tier)
    - token_estimate (from ChunkRecord.token_estimate, copied for consistency)
    - doc_version (from doc.version)
    - url_final (from source table via doc.source_id join)
    - title (from doc.title)
    - doc_type (from doc.doc_type)
    - language (from doc.language)
    - published_at (from doc.published_at)

    Args:
        conn: SQLite connection
        chunks: List of ChunkRecord objects

    Returns:
        Updated list of ChunkRecord objects with metadata_json populated
    """
    if not chunks:
        return chunks

    cursor = conn.cursor()

    # Group chunks by doc_id to query once per doc
    chunks_by_doc = {}
    for chunk in chunks:
        if chunk.doc_id not in chunks_by_doc:
            chunks_by_doc[chunk.doc_id] = []
        chunks_by_doc[chunk.doc_id].append(chunk)

    updated_count = 0
    skipped_count = 0

    # Query doc + source data for each unique doc_id
    for doc_id, doc_chunks in chunks_by_doc.items():
        # Join doc with source to get both doc and source fields
        cursor.execute("""
            SELECT
                doc.quality_score,
                doc.quality_tier,
                doc.version,
                doc.title,
                doc.doc_type,
                doc.language,
                doc.published_at,
                source.source_id,
                source.url_final
            FROM doc
            JOIN source ON doc.source_id = source.source_id
            WHERE doc.doc_id = ?
        """, (doc_id,))

        row = cursor.fetchone()
        if row is None:
            affected = [c.chunk_id for c in doc_chunks]
            logger.warning(
                "denormalize_metadata: doc_id %s not found in doc/source join; "
                "%d chunk(s) will have partial metadata: %s",
                doc_id, len(affected), affected[:5],
            )
            skipped_count += len(affected)
            continue

        (quality_score, quality_tier, version, title, doc_type,
         language, published_at, source_id, url_final) = row

        # Update metadata_json for all chunks from this doc
        for chunk in doc_chunks:
            # Start with existing metadata_json or empty dict
            if chunk.metadata_json is None:
                chunk.metadata_json = {}

            # Copy 10 fields into metadata_json
            chunk.metadata_json["source_id"] = source_id
            chunk.metadata_json["doc_quality_score"] = quality_score
            chunk.metadata_json["doc_quality_tier"] = quality_tier
            chunk.metadata_json["token_estimate"] = chunk.token_estimate
            chunk.metadata_json["doc_version"] = version
            chunk.metadata_json["url_final"] = url_final
            chunk.metadata_json["title"] = title
            chunk.metadata_json["doc_type"] = doc_type
            chunk.metadata_json["language"] = language
            chunk.metadata_json["published_at"] = published_at

            # Persist updated metadata_json to SQLite
            metadata_json_str = json.dumps(chunk.metadata_json, ensure_ascii=False)
            cursor.execute("""
                UPDATE chunk
                SET metadata_json = ?
                WHERE chunk_id = ?
            """, (metadata_json_str, chunk.chunk_id))
            updated_count += 1

    conn.commit()
    return chunks
