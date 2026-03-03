"""Structure-aware chunking per PHASE1_CKB_BUILD_SPEC.md §11.

Element-type → chunk-type mapping (§11.0), heading path tracking (§11.0.1),
sentence splitting for oversized paragraphs/blockquotes, pattern detection
for definition/clause chunk types, atomic handling for figure_caption/
image_caption/footnote/equation.
"""

import re
import unicodedata                     # moved from _normalize_chunk_text
import logging
from typing import List, Dict, Any, Optional, Tuple

from ..models.elements import DocumentElement
from ..models.chunk import ChunkRecord, ATOMIC_CHUNK_TYPES, VALID_CHUNK_TYPES
from ..models.ids import generate_chunk_id
from ..config import CKBConfig
from .token_estimate import estimate_tokens

logger = logging.getLogger(__name__)

# --- Element-type mapping (§8.1.1 / §11.0) ---

# Unstructured raw type → spec element_type
_ELEMENT_TYPE_MAP: Dict[str, str] = {
    "Title": "title",
    "Header": "heading",
    "NarrativeText": "paragraph",
    "ListItem": "list_item",
    "Table": "table",
    "TableChunk": "table_row",
    "CodeSnippet": "code",
    "FigureCaption": "figure_caption",
    "Image": "image_caption",
    "Formula": "equation",
    # Unmapped types (including Footer) fall back to paragraph
}

# --- Pattern regexes for definition / clause detection ---

_DEFINITION_PATTERNS = [
    re.compile(r'^\s*"([^"]+)"\s+(means|shall mean|is defined as|refers to)\b', re.IGNORECASE),
    re.compile(r'^\s*([A-Z][A-Za-z\s]+)\s+(means|shall mean|is defined as|refers to)\b'),
    re.compile(r'^\s*\(([a-z])\)\s+"([^"]+)"'),
]

_CLAUSE_PATTERNS = [
    re.compile(r'^\s*\(\d+\)'),
    re.compile(r'^\s*\([a-z]\)'),
    re.compile(r'^\s*\([ivxlc]+\)', re.IGNORECASE),
    re.compile(r'^\s*\([A-Z]\)'),
    re.compile(r'^\s*\d+\.\d+(\.\d+)*\s'),
    re.compile(r'^\s*(Section|Article|Clause)\s+\d+', re.IGNORECASE),
]

# Blockquote detection heuristics (§8.1.1)
_BLOCKQUOTE_ATTRIBUTION = re.compile(r'(?:^|\n)\s*[—–-]\s*.{2,60}$')
_BLOCKQUOTE_QUOTE_MARK = re.compile(r'^[\u201c\u201d\u2018\u2019"\'"]')

# Footnote markers (§8.1.1)
_FOOTNOTE_MARKER = re.compile(r'^\s*\[?\d+\]?[\.\):]?\s')

# Figure number extraction
_FIGURE_NUMBER_RE = re.compile(r'^(Figure|Fig\.?|Diagram|Chart)\s+(\d+[\.\d]*)', re.IGNORECASE)
_TABLE_NUMBER_RE = re.compile(r'^(Table)\s+([A-Z]?\d+[\.\d]*)', re.IGNORECASE)
_FOOTNOTE_NUMBER_RE = re.compile(r'^\s*\[?(\d+)\]?[\.\):]?\s')
_EQUATION_NUMBER_RE = re.compile(r'\((\d+[\.\d]*)\)\s*$|^(Equation|Eq\.?)\s+(\d+[\.\d]*)', re.IGNORECASE)

# Sentence boundary for splitting oversized chunks
_SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-Z\d"\u201c([])')

# Abbreviation stems — words followed by "." that do NOT end a sentence
_ABBREV_SET: frozenset = frozenset({
    "dr", "mr", "mrs", "ms", "prof", "rev", "gen", "col", "sgt",
    "ave", "blvd", "st", "vs", "etc", "cf",
    "fig", "figs", "eq", "eqs", "no", "vol", "ch", "pp", "para",
    "ed", "eds", "trans", "approx", "dept",
    "gov", "sen", "rep", "corp", "ltd", "inc", "co",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
})

# Matches abbreviations with internal dots: e.g., i.e., n.b., u.s., a.k.a.
_MID_ABBREV_RE: re.Pattern = re.compile(r'^[a-z](\.[a-z])+\.?$')


def chunk_document(
    elements: List[DocumentElement],
    doc_id: str,
    ckb_id: str,
    config: CKBConfig,
    doc_type: str = "other",
    url_final: str = "",
    title: Optional[str] = None,
    table_structures: Optional[List] = None,
    heading_path: Optional[List[str]] = None,
) -> List[ChunkRecord]:
    """Chunk a parsed document into retrieval units.

    Steps:
    1. Normalize element types (§8.1.1 mapping)
    2. Detect blockquote/footnote overrides
    3. Track heading path (§11.0.1)
    4. Map elements to chunks with type-specific rules
    5. Detect definition/clause patterns
    6. Enforce size limits with sentence splitting
    7. Assign IDs and citation anchors
    8. (PDF only) Append structured table chunks from pdfplumber

    Args:
        elements: Parsed DocumentElement list from CP-03
        doc_id: Document ID
        ckb_id: CKB ID
        config: CKB configuration
        doc_type: Document type from doc_type.py
        url_final: Final URL for citation anchors
        title: Document title for citation anchors
        table_structures: Optional list of TableStructure from pdfplumber (PDF path only)
        heading_path: Optional heading path to use for table chunks (if not provided, uses [])

    Returns:
        List of ChunkRecord objects, 0-indexed contiguous
    """
    chunking_cfg = config.runtime.get("chunking", {})
    target_tokens = chunking_cfg.get("target_tokens", 512)
    max_tokens = chunking_cfg.get("max_tokens", 800)
    min_tokens = chunking_cfg.get("min_tokens", 120)
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)

    # Approximate char limits from token limits
    target_chars = target_tokens * chars_per_token
    max_chars = max_tokens * chars_per_token
    min_chars = min_tokens * chars_per_token

    # Step 1+2: Normalize element types and detect overrides
    normalized = _normalize_element_types(elements)

    # Step 3+4: Build raw chunks with heading tracking
    raw_chunks = _build_raw_chunks(
        normalized, doc_id, ckb_id, config, doc_type,
        url_final, title, target_chars, max_chars, min_chars
    )

    # Step 5 (PDF only): Append structured table chunks from pdfplumber
    if table_structures:
        from .table_handler import extract_and_chunk_tables
        table_heading = heading_path if heading_path is not None else []
        table_chunks = extract_and_chunk_tables(
            table_structures=table_structures,
            doc_id=doc_id,
            ckb_id=ckb_id,
            heading_path=table_heading,
            url_final=url_final,
            title=title,
            config=config,
            chunk_index_start=len(raw_chunks),
        )
        raw_chunks.extend(table_chunks)

    # NEW: merge undersized list_item and table_row chunks
    raw_chunks = _merge_small_chunks(raw_chunks, min_chars, max_chars)

    # Step 6: Assign contiguous 0-based indices and IDs
    final_chunks = []
    for idx, chunk in enumerate(raw_chunks):
        chunk.chunk_index = idx
        chunk.chunk_id = generate_chunk_id(doc_id, idx)
        chunk.token_estimate = estimate_tokens(chunk.text_norm, config)
        final_chunks.append(chunk)

    logger.info(
        "Chunked doc %s: %d chunks from %d elements",
        doc_id, len(final_chunks), len(elements)
    )
    return final_chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalize_element_types(
    elements: List[DocumentElement],
) -> List[Tuple[DocumentElement, str]]:
    """Map raw parser types to spec element_types and apply overrides.

    Returns list of (element, spec_element_type) tuples.
    """
    result: List[Tuple[DocumentElement, str]] = []
    in_footnote_section = False

    for elem in elements:
        raw_type = elem.element_type
        spec_type = _ELEMENT_TYPE_MAP.get(raw_type, "paragraph")

        # Blockquote override (§8.1.1)
        tag = elem.metadata.get("tag", "") or ""
        if spec_type == "paragraph" and _is_blockquote(elem, tag):
            spec_type = "blockquote"

        # Footnote section detection (§8.1.1)
        if raw_type == "Title" and _is_footnote_section_header(elem.text):
            in_footnote_section = True

        if in_footnote_section and spec_type == "paragraph":
            if _FOOTNOTE_MARKER.match(elem.text):
                spec_type = "footnote"

        # Image with no meaningful text → skip
        if spec_type == "image_caption" and len((elem.text or "").strip()) < 10:
            continue

        # Reset footnote section on next major heading
        if raw_type == "Title" and not _is_footnote_section_header(elem.text):
            in_footnote_section = False

        result.append((elem, spec_type))

    return result


def _is_blockquote(elem: DocumentElement, tag: str) -> bool:
    """Detect blockquote from HTML tag or heuristic patterns."""
    tag_lower = tag.lower() if tag else ""
    if tag_lower in ("blockquote", "q"):
        return True
    # Class-based detection
    class_val = elem.metadata.get("class", "") or ""
    if "quote" in class_val.lower() or "pullquote" in class_val.lower():
        return True
    # Heuristic: starts with quotation mark + has attribution
    text = elem.text or ""
    if _BLOCKQUOTE_QUOTE_MARK.match(text) and _BLOCKQUOTE_ATTRIBUTION.search(text):
        return True
    return False


def _is_footnote_section_header(text: str) -> bool:
    """Check if a heading signals a footnote section."""
    t = text.strip().lower()
    return t in ("footnotes", "notes", "endnotes", "foot-notes")


def _build_raw_chunks(
    normalized: List[Tuple[DocumentElement, str]],
    doc_id: str,
    ckb_id: str,
    config: CKBConfig,
    doc_type: str,
    url_final: str,
    title: Optional[str],
    target_chars: int,
    max_chars: int,
    min_chars: int,
) -> List[ChunkRecord]:
    """Build chunk records from normalized elements with heading tracking."""

    heading_path: List[str] = []
    heading_levels: List[int] = []  # parallel stack of levels
    raw_chunks: List[ChunkRecord] = []

    # Accumulator for merging small consecutive paragraphs
    para_accum: Optional[_ParaAccumulator] = None

    # Track consecutive clause matches for non-legal docs
    clause_streak = 0

    for elem, spec_type in normalized:
        # --- Heading path tracking (§11.0.1) ---
        if spec_type == "title":
            if para_accum is not None:
                raw_chunks.extend(para_accum.flush(config))
                para_accum = None
            heading_path = [elem.text.strip()]
            heading_levels = [0]
            continue

        if spec_type == "heading":
            if para_accum is not None:
                raw_chunks.extend(para_accum.flush(config))
                para_accum = None
            level = _infer_heading_level(elem)
            # Pop stack until we can place this heading
            while heading_levels and heading_levels[-1] >= level:
                heading_path.pop()
                heading_levels.pop()
            heading_path.append(elem.text.strip())
            heading_levels.append(level)
            continue

        # Flush paragraph accumulator if switching type
        if para_accum and spec_type != "paragraph":
            raw_chunks.extend(para_accum.flush(config))
            para_accum = None

        current_heading = list(heading_path)  # snapshot

        # --- Pattern-based reclassification ---
        text_norm = _normalize_chunk_text(elem.text)
        text_raw = elem.text

        # Definition detection (§11.0 — all doc_types)
        if spec_type == "paragraph" and _is_definition(text_norm):
            spec_type = "definition"

        # Clause detection (§11.0 — legal only, or 3+ streak in other)
        if spec_type == "paragraph" and _is_clause_pattern(text_norm):
            if doc_type == "legal":
                spec_type = "clause"
            else:
                clause_streak += 1
                if clause_streak >= 3:
                    spec_type = "clause"
        else:
            clause_streak = 0

        # --- Table handling ---
        if spec_type == "table":
            # Check if structured TableStructure data is available (PDF path)
            if elem.metadata and "table_structures" in elem.metadata:
                # Import table_handler here to avoid circular import
                from .table_handler import extract_and_chunk_tables

                table_structures = elem.metadata["table_structures"]
                if table_structures:
                    # Delegate to table_handler for structured table chunking
                    table_chunks = extract_and_chunk_tables(
                        table_structures=table_structures,
                        doc_id=doc_id,
                        ckb_id=ckb_id,
                        heading_path=current_heading,
                        url_final=url_final,
                        title=title,
                        config=config,
                        chunk_index_start=len(raw_chunks),
                    )
                    raw_chunks.extend(table_chunks)
                    # Clear table_structures to avoid processing again
                    elem.metadata["table_structures"] = []
                    continue

            # Fall back to text-based table handling (HTML tables or PDF without pdfplumber)
            table_chunks = _handle_table(
                elem, current_heading, doc_id, ckb_id, url_final, title,
                max_chars, config
            )
            raw_chunks.extend(table_chunks)
            continue

        # --- Atomic types (never split) ---
        if spec_type in ATOMIC_CHUNK_TYPES:
            chunk = _make_chunk(
                text_raw, text_norm, spec_type, current_heading,
                elem, doc_id, ckb_id, url_final, title, config
            )
            # Flag oversized atomic chunks
            if len(text_norm) > max_chars:
                chunk.metadata_json["oversized"] = True
            # Extract special anchors
            _attach_special_anchors(chunk, spec_type, text_norm)
            raw_chunks.append(chunk)
            continue

        # --- Paragraph accumulation (merge small paras) ---
        if spec_type == "paragraph":
            if para_accum is None:
                para_accum = _ParaAccumulator(
                    current_heading, doc_id, ckb_id, url_final, title,
                    target_chars, max_chars, min_chars
                )
            elif (para_accum.char_count >= min_chars
                  and para_accum.char_count + len(text_norm) > target_chars):
                raw_chunks.extend(para_accum.flush(config))
                para_accum = _ParaAccumulator(
                    current_heading, doc_id, ckb_id, url_final, title,
                    target_chars, max_chars, min_chars
                )
            para_accum.add(elem, text_raw, text_norm)
            continue

        # --- All other types: list_item, code, definition, clause, blockquote, table_row ---
        if spec_type in ("code",) and len(text_norm) > max_chars:
            # Code: split at function/class boundaries or fall back to line splits
            sub_chunks = _split_code(
                text_raw, text_norm, current_heading, elem,
                doc_id, ckb_id, url_final, title, config, max_chars
            )
            raw_chunks.extend(sub_chunks)
        elif spec_type == "blockquote" and len(text_norm) > max_chars:
            # Blockquote: split at sentence boundaries
            sub_chunks = _split_at_sentences(
                text_raw, text_norm, spec_type, current_heading, elem,
                doc_id, ckb_id, url_final, title, config, max_chars
            )
            raw_chunks.extend(sub_chunks)
        elif spec_type == "clause" and len(text_norm) > max_chars:
            # Clause: keep whole up to max_tokens (legal integrity)
            chunk = _make_chunk(
                text_raw, text_norm, spec_type, current_heading,
                elem, doc_id, ckb_id, url_final, title, config
            )
            raw_chunks.append(chunk)
        elif spec_type == "table_row" and len(text_norm) > max_chars:
            # Table row: truncate with ellipsis
            truncated_norm = text_norm[:max_chars - 3] + "..."
            truncated_raw = text_raw[:max_chars - 3] + "..."
            chunk = _make_chunk(
                truncated_raw, truncated_norm, spec_type, current_heading,
                elem, doc_id, ckb_id, url_final, title, config
            )
            chunk.metadata_json["truncated"] = True
            raw_chunks.append(chunk)
        else:
            chunk = _make_chunk(
                text_raw, text_norm, spec_type, current_heading,
                elem, doc_id, ckb_id, url_final, title, config
            )
            raw_chunks.append(chunk)

    # Flush remaining paragraphs
    if para_accum:
        raw_chunks.extend(para_accum.flush(config))

    return raw_chunks


def _infer_heading_level(elem: DocumentElement) -> int:
    """Infer heading level from metadata or heuristic."""
    # Check for explicit heading_level in metadata
    level = elem.metadata.get("heading_level")
    if level is not None:
        try:
            return int(level)
        except (ValueError, TypeError):
            pass
    # Check HTML tag (h1-h6)
    tag = elem.metadata.get("tag", "") or ""
    tag_lower = tag.lower()
    if tag_lower and tag_lower[0] == "h" and len(tag_lower) == 2:
        try:
            return int(tag_lower[1])
        except ValueError:
            pass
    # Default: treat as level 1
    return 1


def _normalize_chunk_text(text: str) -> str:
    """Apply NFKC and whitespace normalization to chunk text."""
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r" +", " ", t)
    lines = [line.strip() for line in t.split("\n")]
    t = "\n".join(lines)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _is_definition(text_norm: str) -> bool:
    """Check if text matches a definition pattern."""
    for pat in _DEFINITION_PATTERNS:
        if pat.match(text_norm):
            return True
    return False


def _is_clause_pattern(text_norm: str) -> bool:
    """Check if text matches a clause numbering pattern."""
    for pat in _CLAUSE_PATTERNS:
        if pat.match(text_norm):
            return True
    return False


def _make_chunk(
    text_raw: str,
    text_norm: str,
    chunk_type: str,
    heading_path: List[str],
    elem: DocumentElement,
    doc_id: str,
    ckb_id: str,
    url_final: str,
    title: Optional[str],
    config: CKBConfig,
) -> ChunkRecord:
    """Create a ChunkRecord with standard citation anchors."""
    citation_anchors: Dict[str, Any] = {
        "url_final": url_final,
        "title": title,
        "heading_path": heading_path,
        "page": elem.page_number,
        "element_index": elem.element_id,
        "snippet": text_raw[:200] if text_raw else "",
    }

    return ChunkRecord(
        chunk_id="",  # assigned later
        doc_id=doc_id,
        ckb_id=ckb_id,
        chunk_index=-1,  # assigned later
        active=True,
        heading_path=heading_path,
        chunk_type=chunk_type,
        page=elem.page_number,
        element_index_start=elem.element_id,
        element_index_end=elem.element_id,
        start_offset=None,
        end_offset=None,
        text_raw=text_raw,
        text_norm=text_norm,
        token_estimate=0,  # assigned later
        metadata_json={"citation_anchors": citation_anchors},
    )


def _attach_special_anchors(chunk: ChunkRecord, spec_type: str, text_norm: str) -> None:
    """Attach figure_number, footnote_number, equation_number to citation_anchors."""
    anchors = chunk.metadata_json.get("citation_anchors", {})

    if spec_type == "figure_caption":
        m = _FIGURE_NUMBER_RE.match(text_norm)
        if m:
            anchors["figure_number"] = f"{m.group(1)} {m.group(2)}"
        else:
            anchors["figure_number"] = None

    elif spec_type == "footnote":
        m = _FOOTNOTE_NUMBER_RE.match(text_norm)
        if m:
            anchors["footnote_number"] = m.group(1)
        else:
            anchors["footnote_number"] = None

    elif spec_type == "equation":
        m = _EQUATION_NUMBER_RE.search(text_norm)
        if m:
            num = m.group(1) or m.group(3)
            anchors["equation_number"] = num
        else:
            anchors["equation_number"] = None

    chunk.metadata_json["citation_anchors"] = anchors


def _handle_table(
    elem: DocumentElement,
    heading_path: List[str],
    doc_id: str,
    ckb_id: str,
    url_final: str,
    title: Optional[str],
    max_chars: int,
    config: CKBConfig,
) -> List[ChunkRecord]:
    """Split a table element into table_caption + table_row chunks.

    Basic handling: caption is first line (if it looks like a caption),
    remaining content split by rows.
    """
    text = elem.text or ""
    text_norm = _normalize_chunk_text(text)
    lines = [l for l in text_norm.split("\n") if l.strip()]

    if not lines:
        return []

    chunks: List[ChunkRecord] = []

    # Check if first line is a table caption
    caption_text = ""
    data_lines = lines
    m = _TABLE_NUMBER_RE.match(lines[0])
    if m or lines[0].lower().startswith("table"):
        caption_text = lines[0]
        data_lines = lines[1:]

    # Emit table_caption chunk
    if caption_text:
        cap_chunk = _make_chunk(
            caption_text, caption_text, "table_caption", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        # Attach table_number anchor
        if m:
            cap_chunk.metadata_json["citation_anchors"]["table_number"] = f"Table {m.group(2)}"
        chunks.append(cap_chunk)

    # NEW (CQ-03): HTML-structured extraction via text_as_html
    text_as_html = (elem.metadata or {}).get("text_as_html") or ""
    if text_as_html:
        html_rows = _extract_html_table_rows(
            text_as_html, elem, heading_path,
            doc_id, ckb_id, url_final, title, max_chars, config
        )
        if html_rows:
            chunks.extend(html_rows)
            return chunks

    # Existing line-split fallback (unchanged)
    for line in data_lines:
        line_norm = line.strip()
        if not line_norm:
            continue
        row_raw = line_norm
        row_norm = line_norm
        if len(row_norm) > max_chars:
            row_norm = row_norm[:max_chars - 3] + "..."
            row_raw = row_raw[:max_chars - 3] + "..."
            flag_trunc = True
        else:
            flag_trunc = False

        row_chunk = _make_chunk(
            row_raw, row_norm, "table_row", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        if flag_trunc:
            row_chunk.metadata_json["truncated"] = True
        chunks.append(row_chunk)

    # If no caption was found but there are rows, return rows
    # If no rows either, make single table chunk as paragraph fallback
    if not chunks:
        fallback = _make_chunk(
            text, text_norm, "paragraph", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        chunks.append(fallback)

    return chunks


def _extract_html_table_rows(
    text_as_html: str,
    elem: DocumentElement,
    heading_path: List[str],
    doc_id: str,
    ckb_id: str,
    url_final: str,
    title: Optional[str],
    max_chars: int,
    config: CKBConfig,
) -> List[ChunkRecord]:
    """Extract table rows from HTML using BeautifulSoup, formatted as key-value pairs.

    Returns list of table_row chunks, or [] to signal fallback to line-split.
    """
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        logger.warning("beautifulsoup4 not available; falling back to line-split for table")
        return []

    soup = BeautifulSoup(text_as_html, "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return []

    rows = tbl.find_all("tr")
    if len(rows) == 0:
        return []

    # Detect headers
    if rows[0].find("th") is not None:
        headers = [th.get_text(separator=" ", strip=True) for th in rows[0].find_all("th")]
        data_rows = rows[1:]
    else:
        headers = []
        data_rows = rows

    logger.debug(
        "table kv_extraction: %d headers, %d data_rows for elem %s",
        len(headers), len(data_rows), elem.element_id
    )

    result: List[ChunkRecord] = []
    for r in data_rows:
        cells = [cell.get_text(separator=" ", strip=True) for cell in r.find_all(["td", "th"])]
        if not cells:
            continue

        if headers:
            # Pad or truncate cells to match header count
            while len(cells) < len(headers):
                cells.append("")
            cells = cells[:len(headers)]
            row_text = " | ".join(f"{h}: {v}" for h, v in zip(headers, cells))
        else:
            row_text = " | ".join(c for c in cells if c)

        row_text = row_text.strip()
        if not row_text:
            continue

        truncated = False
        if len(row_text) > max_chars:
            row_text = row_text[:max_chars - 3] + "..."
            truncated = True

        row_chunk = _make_chunk(
            row_text, row_text, "table_row", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        if truncated:
            row_chunk.metadata_json["truncated"] = True
        result.append(row_chunk)

    return result


def _split_sentences_safe(text: str) -> List[str]:
    """Split text at sentence boundaries, filtering abbreviation false-splits.

    Known limitation: a sentence ending with a single uppercase letter (rare)
    will not be split due to the single-letter initial filter.
    """
    if not text:
        return [""]
    matches = list(_SENTENCE_END.finditer(text))
    if not matches:
        return [text]

    valid_splits = []
    for m in matches:
        prev_tokens = text[:m.start()].split()
        preceding_word = prev_tokens[-1] if prev_tokens else ""
        stem = preceding_word.rstrip(".!?,;:'\"")
        # Classify as false-split if any condition holds
        if (stem.lower() in _ABBREV_SET
                or len(stem) == 1
                or _MID_ABBREV_RE.match(preceding_word.lower()) is not None):
            continue
        valid_splits.append(m)

    if not valid_splits:
        return [text]

    fragments: List[str] = []
    prev_end = 0
    for m in valid_splits:
        fragment = text[prev_end:m.start()].strip()
        if fragment:
            fragments.append(fragment)
        prev_end = m.end()
    last = text[prev_end:].strip()
    if last:
        fragments.append(last)

    return fragments if fragments else [text]


def _split_at_sentences(
    text_raw: str,
    text_norm: str,
    chunk_type: str,
    heading_path: List[str],
    elem: DocumentElement,
    doc_id: str,
    ckb_id: str,
    url_final: str,
    title: Optional[str],
    config: CKBConfig,
    max_chars: int,
) -> List[ChunkRecord]:
    """Split oversized text at sentence boundaries."""
    sentences_norm = _split_sentences_safe(text_norm)
    if len(sentences_norm) <= 1:
        # Can't split further — keep as single chunk
        chunk = _make_chunk(
            text_raw, text_norm, chunk_type, heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        if len(text_norm) > max_chars:
            chunk.metadata_json["oversized"] = True
        return [chunk]

    # Split raw in parallel so text_raw is preserved per sub-chunk
    sentences_raw = _split_sentences_safe(text_raw)
    use_parallel = len(sentences_raw) == len(sentences_norm)

    chunks: List[ChunkRecord] = []
    current_norm = ""
    current_raw = ""

    for i, sent_norm in enumerate(sentences_norm):
        sent_raw = sentences_raw[i] if use_parallel else sent_norm
        candidate_norm = (current_norm + " " + sent_norm).strip() if current_norm else sent_norm
        candidate_raw = (current_raw + " " + sent_raw).strip() if current_raw else sent_raw
        if len(candidate_norm) > max_chars and current_norm:
            # Emit current accumulated text
            c = _make_chunk(
                current_raw, current_norm, chunk_type, heading_path,
                elem, doc_id, ckb_id, url_final, title, config
            )
            chunks.append(c)
            current_norm = sent_norm
            current_raw = sent_raw
        else:
            current_norm = candidate_norm
            current_raw = candidate_raw

    # Flush remainder
    if current_norm.strip():
        c = _make_chunk(
            current_raw, current_norm, chunk_type, heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        chunks.append(c)

    return chunks


def _split_code(
    text_raw: str,
    text_norm: str,
    heading_path: List[str],
    elem: DocumentElement,
    doc_id: str,
    ckb_id: str,
    url_final: str,
    title: Optional[str],
    config: CKBConfig,
    max_chars: int,
) -> List[ChunkRecord]:
    """Split oversized code at function/class boundaries or blank lines."""
    # Try splitting at function/class boundaries
    boundary_re = re.compile(r'\n(?=(?:def |class |function |public |private |}\n))', re.MULTILINE)
    parts = boundary_re.split(text_norm)

    if len(parts) <= 1:
        # Fallback: split at double newlines
        parts = text_norm.split("\n\n")

    if len(parts) <= 1:
        # Last resort: single chunk, flag oversized
        chunk = _make_chunk(
            text_raw, text_norm, "code", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        chunk.metadata_json["oversized"] = True
        return [chunk]

    chunks: List[ChunkRecord] = []
    # Split raw at same boundaries to preserve text_raw per sub-chunk
    parts_raw = boundary_re.split(text_raw)
    if len(parts_raw) != len(parts):
        parts_raw = text_raw.split("\n\n") if len(parts) > 1 else [text_raw]
    use_parallel = len(parts_raw) == len(parts)

    current_norm = ""
    current_raw = ""

    for i, part in enumerate(parts):
        part_raw = parts_raw[i] if use_parallel else part
        candidate_norm = (current_norm + "\n\n" + part).strip() if current_norm else part
        candidate_raw = (current_raw + "\n\n" + part_raw).strip() if current_raw else part_raw
        if len(candidate_norm) > max_chars and current_norm:
            c = _make_chunk(
                current_raw, current_norm, "code", heading_path,
                elem, doc_id, ckb_id, url_final, title, config
            )
            c.metadata_json["code_split"] = True
            chunks.append(c)
            current_norm = part
            current_raw = part_raw
        else:
            current_norm = candidate_norm
            current_raw = candidate_raw

    if current_norm.strip():
        c = _make_chunk(
            current_raw, current_norm, "code", heading_path,
            elem, doc_id, ckb_id, url_final, title, config
        )
        if len(chunks) > 0:
            c.metadata_json["code_split"] = True
        chunks.append(c)

    return chunks


def _table_group_key(chunk: ChunkRecord) -> Any:
    """Return the group key used to prevent cross-table merges.

    Prefers ``table_id`` from metadata_json; falls back to element_index_start.
    """
    tid = chunk.metadata_json.get("table_id")
    if tid is not None:
        return tid
    return chunk.element_index_start


def _merge_eligible(
    chunk: ChunkRecord,
    nxt: ChunkRecord,
    min_chars: int,
    max_chars: int,
) -> bool:
    """Return True if nxt can be merged into chunk."""
    if chunk.chunk_type != nxt.chunk_type:
        return False
    if chunk.chunk_type not in ("list_item", "table_row"):
        return False
    if chunk.heading_path != nxt.heading_path:
        return False
    if chunk.chunk_type == "table_row":
        if _table_group_key(chunk) != _table_group_key(nxt):
            return False
    if len(chunk.text_norm) >= min_chars:
        return False
    if len(chunk.text_norm) + 1 + len(nxt.text_norm) > max_chars:
        return False
    return True


def _do_merge(chunk: ChunkRecord, nxt: ChunkRecord) -> ChunkRecord:
    """Merge nxt into chunk, returning the combined ChunkRecord."""
    import copy
    new_meta = copy.deepcopy(chunk.metadata_json)
    merged_count = new_meta.get("merged_count", 1) + 1
    new_meta["merged_count"] = merged_count

    return ChunkRecord(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        ckb_id=chunk.ckb_id,
        chunk_index=chunk.chunk_index,
        active=chunk.active,
        heading_path=chunk.heading_path,
        chunk_type=chunk.chunk_type,
        page=chunk.page,
        element_index_start=chunk.element_index_start,
        element_index_end=nxt.element_index_end,
        start_offset=chunk.start_offset,
        end_offset=nxt.end_offset,
        text_raw=chunk.text_raw + "\n" + nxt.text_raw,
        text_norm=chunk.text_norm + "\n" + nxt.text_norm,
        token_estimate=chunk.token_estimate,
        metadata_json=new_meta,
        duplicate_of_chunk_id=chunk.duplicate_of_chunk_id,
        boilerplate_flag=chunk.boilerplate_flag,
    )


def _merge_small_chunks(
    chunks: List[ChunkRecord],
    min_chars: int,
    max_chars: int,
) -> List[ChunkRecord]:
    """Merge adjacent undersized list_item and table_row chunks.

    Only merges chunks of the same type within the same heading section and
    the same table group. Non-eligible types pass through unchanged and act
    as natural merge-group terminators.
    """
    result: List[ChunkRecord] = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.chunk_type not in ("list_item", "table_row"):
            result.append(chunk)
            i += 1
            continue
        # Greedy merge loop
        while i + 1 < len(chunks):
            nxt = chunks[i + 1]
            if not _merge_eligible(chunk, nxt, min_chars, max_chars):
                break
            chunk = _do_merge(chunk, nxt)
            i += 1
        result.append(chunk)
        i += 1
    return result


class _ParaAccumulator:
    """Accumulates small paragraph elements and flushes when target is reached."""

    def __init__(
        self,
        heading_path: List[str],
        doc_id: str,
        ckb_id: str,
        url_final: str,
        title: Optional[str],
        target_chars: int,
        max_chars: int,
        min_chars: int,
    ):
        self.heading_path = heading_path
        self.doc_id = doc_id
        self.ckb_id = ckb_id
        self.url_final = url_final
        self.title = title
        self.target_chars = target_chars
        self.max_chars = max_chars
        self.min_chars = min_chars
        self._elems: List[DocumentElement] = []
        self._raw_parts: List[str] = []
        self._norm_parts: List[str] = []
        self._char_count = 0

    @property
    def char_count(self) -> int:
        return self._char_count

    def add(self, elem: DocumentElement, text_raw: str, text_norm: str) -> None:
        self._elems.append(elem)
        self._raw_parts.append(text_raw)
        self._norm_parts.append(text_norm)
        self._char_count += len(text_norm)

    def flush(self, config: CKBConfig) -> List[ChunkRecord]:
        """Flush accumulated paragraphs into chunk(s)."""
        if not self._norm_parts:
            return []

        merged_norm = "\n\n".join(self._norm_parts)
        merged_raw = "\n\n".join(self._raw_parts)

        if len(merged_norm) <= self.max_chars:
            chunk = _make_chunk(
                merged_raw, merged_norm, "paragraph", self.heading_path,
                self._elems[0], self.doc_id, self.ckb_id,
                self.url_final, self.title, config
            )
            if len(self._elems) > 1:
                chunk.element_index_end = self._elems[-1].element_id
            return [chunk]

        # Split at sentence boundaries
        return _split_at_sentences(
            merged_raw, merged_norm, "paragraph", self.heading_path,
            self._elems[0], self.doc_id, self.ckb_id,
            self.url_final, self.title, config, self.max_chars
        )
