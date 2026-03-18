"""Table handling with dual representation (JSON + row chunks).

Per PHASE1_CKB_BUILD_SPEC.md §15.
"""

import json
import logging
import re
from pathlib import Path
from typing import List, Optional, Dict, Any

from ..models.chunk import ChunkRecord
from ..models.ids import generate_chunk_id
from ..config import CKBConfig
from .token_estimate import estimate_tokens

logger = logging.getLogger(__name__)

# Pattern for table number extraction
_TABLE_NUMBER_RE = re.compile(r'^(Table)\s+([A-Z]?\d+[\.\d]*)', re.IGNORECASE)


def extract_and_chunk_tables(
    table_structures: list,  # List[TableStructure] from parse_pdf.py
    doc_id: str,
    ckb_id: str,
    heading_path: List[str],
    url_final: str,
    title: Optional[str],
    config: CKBConfig,
    chunk_index_start: int = 0,
) -> List[ChunkRecord]:
    """Convert TableStructure list into table_caption + table_row chunks.

    For each TableStructure:
    1. Emit table_caption chunk (if caption exists)
    2. Emit table_row chunks (one per data row)

    Args:
        table_structures: List of TableStructure from pdfplumber
        doc_id: Document ID
        ckb_id: CKB ID
        heading_path: Current heading context
        url_final: Final URL for citation anchors
        title: Document title for citation anchors
        config: CKB configuration
        chunk_index_start: Starting chunk index (for sequential numbering)

    Returns:
        List of ChunkRecord (table_caption + table_row chunks)
    """
    chunks = []
    chunk_index = chunk_index_start

    # Get config values
    chunking = config.runtime.get("chunking", {})
    max_tokens = chunking.get("max_tokens", 800)
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
    max_chars = max_tokens * chars_per_token

    for table_struct in table_structures:
        # Emit table_caption chunk if caption exists
        if table_struct.caption:
            caption_text = table_struct.caption.strip()

            # Extract table_number from caption
            table_number = None
            m = _TABLE_NUMBER_RE.match(caption_text)
            if m:
                table_number = f"Table {m.group(2)}"

            # Generate chunk ID
            chunk_id = generate_chunk_id(doc_id, chunk_index)

            # Build metadata
            metadata_json: Dict[str, Any] = {
                "citation_anchors": {
                    "url": url_final,
                    "title": title,
                    "heading_path": heading_path,
                },
                "table_id": table_struct.table_id,
            }

            if table_number:
                metadata_json["citation_anchors"]["table_number"] = table_number

            if table_struct.page:
                metadata_json["citation_anchors"]["page"] = table_struct.page

            # Create chunk
            chunk = ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                ckb_id=ckb_id,
                chunk_index=chunk_index,
                active=True,
                heading_path=heading_path,
                chunk_type="table_caption",
                page=table_struct.page,
                element_index_start=0,  # Not tied to specific element
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw=caption_text,
                text_norm=caption_text,
                token_estimate=estimate_tokens(caption_text, config),
                metadata_json=metadata_json,
            )

            chunks.append(chunk)
            chunk_index += 1

        # Emit table_row chunks
        for row_idx, row_data in enumerate(table_struct.rows):
            # Build key-value format: "Header1: val1 | Header2: val2 | ..."
            if len(row_data) != len(table_struct.headers):
                # Mismatched row/header length, pad or truncate
                row_data = row_data + [""] * (len(table_struct.headers) - len(row_data))
                row_data = row_data[:len(table_struct.headers)]

            row_text_parts = []
            for header, value in zip(table_struct.headers, row_data):
                row_text_parts.append(f"{header}: {value}")

            row_text = " | ".join(row_text_parts)

            # Truncate if exceeds max_chars
            truncated = False
            if len(row_text) > max_chars:
                row_text = row_text[:max_chars - 3] + "..."
                truncated = True

            # Determine row_key (first column value if it looks like a key)
            row_key = None
            if row_data and _is_row_key(row_data[0]):
                row_key = row_data[0]

            # Generate chunk ID
            chunk_id = generate_chunk_id(doc_id, chunk_index)

            # Build metadata
            metadata_json: Dict[str, Any] = {
                "citation_anchors": {
                    "url": url_final,
                    "title": title,
                    "heading_path": heading_path,
                },
                "table_id": table_struct.table_id,
                "row_id": row_idx,
                "header_mapping_confidence": table_struct.header_mapping_confidence,
            }

            if row_key:
                metadata_json["row_key"] = row_key

            if truncated:
                metadata_json["truncated"] = True

            if table_struct.page:
                metadata_json["citation_anchors"]["page"] = table_struct.page

            # Create chunk
            chunk = ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                ckb_id=ckb_id,
                chunk_index=chunk_index,
                active=True,
                heading_path=heading_path,
                chunk_type="table_row",
                page=table_struct.page,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw=row_text,
                text_norm=row_text,
                token_estimate=estimate_tokens(row_text, config),
                metadata_json=metadata_json,
            )

            chunks.append(chunk)
            chunk_index += 1

    logger.debug("Extracted %d table chunks from %d tables", len(chunks), len(table_structures))
    return chunks


def persist_tables_json(
    tables: list,  # List[TableStructure]
    doc_id: str,
    ckb_id: str,
    base_dir: Path,
) -> None:
    """Persist structured table data as JSON.

    Writes to {base_dir}/{ckb_id}/parsed/{doc_id}/tables.json.

    Args:
        tables: List of TableStructure objects
        doc_id: Document ID
        ckb_id: CKB ID
        base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)
    """
    if not tables:
        return

    # Build path
    tables_dir = base_dir / ckb_id / "parsed" / doc_id
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables_path = tables_dir / "tables.json"

    # Convert TableStructure to dict
    tables_data = []
    for t in tables:
        tables_data.append({
            "table_id": t.table_id,
            "page": t.page,
            "caption": t.caption,
            "headers": t.headers,
            "rows": t.rows,
            "header_mapping_confidence": t.header_mapping_confidence,
        })

    # Write JSON
    with open(tables_path, "w", encoding="utf-8") as f:
        json.dump(tables_data, f, indent=2, ensure_ascii=False)

    logger.debug("Persisted %d tables to %s", len(tables), tables_path)


def _is_row_key(value: str) -> bool:
    """Check if a value looks like a row key.

    Row key heuristics:
    - Non-numeric (or mostly non-numeric)
    - Reasonably unique across rows (caller should check)

    Args:
        value: Cell value

    Returns:
        True if value looks like a key
    """
    if not value or not value.strip():
        return False

    # If mostly numeric, not a key
    digits = sum(1 for c in value if c.isdigit())
    if len(value) > 0 and digits / len(value) > 0.7:
        return False

    return True
