"""Table handling with token-budget-aware serialization.

Per PHASE1_CKB_BUILD_SPEC.md §15 + spec_patch_correctness_issues.md Fix 2.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any

from ..models.chunk import ChunkRecord
from ..models.ids import generate_chunk_id
from ..config import CKBConfig
from .token_estimate import estimate_tokens

logger = logging.getLogger(__name__)


def _serialize_table_markdown(table_struct) -> str:
    """Serialize a complete TableStructure to a markdown table string.

    Format:
        [Table N — caption]     <- only if caption is not None
        | col1 | col2 | col3 |
        |------|------|------|
        | val  | val  | val  |
        ...

    Used for the whole-table branch only. Row-split chunks build their own
    per-row text inline.

    Args:
        table_struct: TableStructure instance

    Returns:
        Full markdown string for the table
    """
    lines = []

    if table_struct.caption is not None:
        lines.append(f"[Table {table_struct.table_index + 1} — {table_struct.caption}]")

    headers = [h if h else f"Col_{i}" for i, h in enumerate(table_struct.headers)]
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join("---" for _ in headers) + " |"

    lines.append(header_row)
    lines.append(separator_row)

    for row_data in table_struct.rows:
        if len(row_data) != len(headers):
            row_data = row_data + [""] * (len(headers) - len(row_data))
            row_data = row_data[:len(headers)]
        cells = [str(v).replace("\n", " ").strip() for v in row_data]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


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
    """Convert TableStructure list into table chunks with token-budget branching.

    For each TableStructure:
    - If full markdown fits within max_tokens: emit one chunk_type="table" chunk
    - Otherwise: emit chunk_type="table_header" + chunk_type="table_row" per row

    table_caption chunks are no longer emitted (caption embedded in table chunk text).

    Args:
        table_structures: List of TableStructure from parse_pdf.py
        doc_id: Document ID
        ckb_id: CKB ID
        heading_path: Current heading context
        url_final: Final URL for citation anchors
        title: Document title for citation anchors
        config: CKB configuration
        chunk_index_start: Starting chunk index (for sequential numbering)

    Returns:
        List of ChunkRecord (table or table_header + table_row chunks)
    """
    chunks = []
    chunk_index = chunk_index_start

    chunking = config.runtime.get("chunking", {})
    max_tokens = chunking.get("max_tokens", 800)
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
    max_chars = max_tokens * chars_per_token

    for table_struct in table_structures:
        full_md = _serialize_table_markdown(table_struct)
        full_tokens = len(full_md) // chars_per_token

        if full_tokens <= max_tokens:
            # ---- Whole-table branch ----
            chunk_id = generate_chunk_id(doc_id, chunk_index)
            text = full_md

            metadata_json: Dict[str, Any] = {
                "citation_anchors": {
                    "url": url_final,
                    "title": title,
                    "heading_path": heading_path,
                },
                "table_id": table_struct.table_id,
                "table_index": table_struct.table_index,
                "row_count": len(table_struct.rows),
                "col_count": len(table_struct.headers),
            }
            if table_struct.caption is not None:
                metadata_json["caption"] = table_struct.caption
            if table_struct.page is not None:
                metadata_json["page"] = table_struct.page

            chunks.append(ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                ckb_id=ckb_id,
                chunk_index=chunk_index,
                active=True,
                heading_path=heading_path,
                chunk_type="table",
                page=table_struct.page,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw=text,
                text_norm=text,
                token_estimate=estimate_tokens(text, config),
                metadata_json=metadata_json,
            ))
            chunk_index += 1

        else:
            # ---- Row-split branch ----
            headers = [h if h else f"Col_{i}" for i, h in enumerate(table_struct.headers)]

            # Build header chunk text: continuation header + header row + separator (no data rows)
            if table_struct.caption is not None:
                hdr_caption_line = f"[Table {table_struct.table_index + 1} — {table_struct.caption}]"
            else:
                hdr_caption_line = None

            header_md_row = "| " + " | ".join(headers) + " |"
            separator_md_row = "| " + " | ".join("---" for _ in headers) + " |"

            if hdr_caption_line:
                header_chunk_text = "\n".join([hdr_caption_line, header_md_row, separator_md_row])
            else:
                header_chunk_text = "\n".join([header_md_row, separator_md_row])

            # Emit table_header chunk
            hdr_chunk_id = generate_chunk_id(doc_id, chunk_index)
            hdr_metadata: Dict[str, Any] = {
                "citation_anchors": {
                    "url": url_final,
                    "title": title,
                    "heading_path": heading_path,
                },
                "table_id": table_struct.table_id,
                "table_index": table_struct.table_index,
                "col_count": len(table_struct.headers),
            }
            if table_struct.caption is not None:
                hdr_metadata["caption"] = table_struct.caption
            if table_struct.page is not None:
                hdr_metadata["page"] = table_struct.page

            chunks.append(ChunkRecord(
                chunk_id=hdr_chunk_id,
                doc_id=doc_id,
                ckb_id=ckb_id,
                chunk_index=chunk_index,
                active=True,
                heading_path=heading_path,
                chunk_type="table_header",
                page=table_struct.page,
                element_index_start=0,
                element_index_end=0,
                start_offset=None,
                end_offset=None,
                text_raw=header_chunk_text,
                text_norm=header_chunk_text,
                token_estimate=estimate_tokens(header_chunk_text, config),
                metadata_json=hdr_metadata,
            ))
            chunk_index += 1

            # Build continuation prefix for row chunks
            if table_struct.caption is not None:
                cont_line = f"[Table {table_struct.table_index + 1} — {table_struct.caption}, continued]"
            else:
                cont_line = f"[Table {table_struct.table_index + 1}, continued]"

            # Parts 1-3 are always present in every row chunk
            prefix_parts = "\n".join([cont_line, header_md_row, separator_md_row])
            overhead_chars = len(prefix_parts) + 1  # +1 for the newline before the data row
            data_budget_chars = max_chars - overhead_chars

            for row_idx, row_data in enumerate(table_struct.rows):
                if len(row_data) != len(headers):
                    row_data = row_data + [""] * (len(headers) - len(row_data))
                    row_data = row_data[:len(headers)]

                cells = [str(v).replace("\n", " ").strip() for v in row_data]
                data_row_md = "| " + " | ".join(cells) + " |"

                truncated = False
                if data_budget_chars <= 0:
                    data_row_md = "|  |"
                    truncated = True
                elif len(data_row_md) > data_budget_chars:
                    # Truncate rightmost non-empty cell
                    for ci in range(len(cells) - 1, -1, -1):
                        if cells[ci]:
                            rebuilt = "| " + " | ".join(cells) + " |"
                            target_chars = data_budget_chars - (len(rebuilt) - len(cells[ci]))
                            if target_chars >= 3:
                                cells[ci] = cells[ci][:target_chars - 3] + "..."
                            else:
                                cells[ci] = ""
                            data_row_md = "| " + " | ".join(cells) + " |"
                            if len(data_row_md) <= data_budget_chars:
                                break
                    truncated = True

                row_text = "\n".join([cont_line, header_md_row, separator_md_row, data_row_md])

                row_key = None
                if row_data and _is_row_key(row_data[0]):
                    row_key = row_data[0]

                row_chunk_id = generate_chunk_id(doc_id, chunk_index)
                row_metadata: Dict[str, Any] = {
                    "citation_anchors": {
                        "url": url_final,
                        "title": title,
                        "heading_path": heading_path,
                    },
                    "table_id": table_struct.table_id,
                    "table_index": table_struct.table_index,
                    "row_id": row_idx,
                    "header_mapping_confidence": table_struct.header_mapping_confidence,
                }
                if row_key:
                    row_metadata["row_key"] = row_key
                if truncated:
                    row_metadata["truncated"] = True
                if table_struct.page is not None:
                    row_metadata["page"] = table_struct.page

                chunks.append(ChunkRecord(
                    chunk_id=row_chunk_id,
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
                    metadata_json=row_metadata,
                ))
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

    tables_dir = base_dir / ckb_id / "parsed" / doc_id
    tables_dir.mkdir(parents=True, exist_ok=True)
    tables_path = tables_dir / "tables.json"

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

    with open(tables_path, "w", encoding="utf-8") as f:
        json.dump(tables_data, f, indent=2, ensure_ascii=False)

    logger.debug("Persisted %d tables to %s", len(tables), tables_path)


def _is_row_key(value: str) -> bool:
    """Check if a value looks like a row key (non-numeric, non-empty)."""
    if not value or not value.strip():
        return False
    digits = sum(1 for c in value if c.isdigit())
    if len(value) > 0 and digits / len(value) > 0.7:
        return False
    return True
