"""Document table operations.

CRUD operations for the doc table per PHASE1_CKB_BUILD_SPEC.md §3.2.
"""

import sqlite3
from datetime import datetime
from typing import Optional, Dict, Any
import json


def insert_doc(
    conn: sqlite3.Connection,
    doc_id: str,
    source_id: str,
    ckb_id: str,
    version: int,
    active: bool,
    title: Optional[str],
    author: Optional[str],
    published_at: Optional[str],
    date_confidence: Optional[str],
    language: Optional[str],
    doc_type: str,
    parser_used: str,
    ocr_used: bool,
    quality_tier: str,
    quality_score: float,
    quality_signals: Dict[str, Any],
    outline_json: Optional[str] = None,
    ocr_engine: Optional[str] = None,
    ocr_pages_processed: Optional[int] = None
) -> None:
    """Insert a new document record.

    Args:
        conn: SQLite connection
        doc_id: Document ID
        source_id: Source ID (foreign key)
        ckb_id: CKB ID (foreign key)
        version: Document version number (1-indexed)
        active: Whether this version is active
        title: Document title (extracted or None)
        author: Document author (extracted or None)
        published_at: Publication date ISO string (extracted or None)
        date_confidence: Confidence in date (high/medium/low/none)
        language: Language code (e.g., 'en')
        doc_type: Document type (paper, article, documentation, legal, other)
        parser_used: Parser name (unstructured, trafilatura, etc.)
        ocr_used: Whether OCR was used
        quality_tier: Quality tier (OK, DEGRADED, FAILED)
        quality_score: Quality score [0, 1]
        quality_signals: Dict of quality signals
        outline_json: Optional outline structure as JSON string
        ocr_engine: OCR engine name if used
        ocr_pages_processed: Number of pages OCRed if applicable
    """
    cursor = conn.cursor()

    # Serialize quality signals to JSON
    quality_signals_json = json.dumps(quality_signals)

    cursor.execute("""
        INSERT INTO doc (
            doc_id, source_id, ckb_id, version, active,
            title, author, published_at, date_confidence, language,
            doc_type, parser_used, ocr_used, ocr_engine, ocr_pages_processed,
            quality_tier, quality_score, quality_signals_json, outline_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_id, source_id, ckb_id, version, active,
        title, author, published_at, date_confidence, language,
        doc_type, parser_used, ocr_used, ocr_engine, ocr_pages_processed,
        quality_tier, quality_score, quality_signals_json, outline_json
    ))

    conn.commit()


def get_doc(conn: sqlite3.Connection, doc_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve a document by ID.

    Args:
        conn: SQLite connection
        doc_id: Document ID

    Returns:
        Dict of doc fields or None if not found
    """
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM doc WHERE doc_id = ?", (doc_id,))
    row = cursor.fetchone()

    if row is None:
        return None

    # Convert row to dict
    columns = [desc[0] for desc in cursor.description]
    doc = dict(zip(columns, row))

    # Deserialize JSON fields
    if doc.get("quality_signals_json"):
        doc["quality_signals"] = json.loads(doc["quality_signals_json"])

    if doc.get("outline_json"):
        doc["outline"] = json.loads(doc["outline_json"])

    return doc


def update_doc_status(
    conn: sqlite3.Connection,
    doc_id: str,
    active: bool
) -> None:
    """Update document active status.

    Used for versioning when a new version supersedes an old one.

    Args:
        conn: SQLite connection
        doc_id: Document ID
        active: New active status
    """
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE doc SET active = ? WHERE doc_id = ?",
        (active, doc_id)
    )
    conn.commit()
