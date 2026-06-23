"""PDF parsing with multi-parser rescue ladder.

Per PHASE1_CKB_BUILD_SPEC.md §7.2.
"""

import logging
import re
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from io import BytesIO

import fitz  # PyMuPDF
import pdfplumber

from ..models.elements import DocumentElement
from ..config import CKBConfig

logger = logging.getLogger(__name__)


class GrobidError(Exception):
    """GROBID parsing failed."""
    pass


class PdfParseError(Exception):
    """All PDF parsers failed."""
    pass


@dataclass
class TableStructure:
    """Structured table data extracted from PDF.

    Attributes:
        table_index: 0-based index within the document
        table_id: "tbl_{doc_id_suffix}_{table_index:04d}"
        page: PDF page number (1-based) or None
        caption: Extracted caption text or None
        headers: Canonical header list after normalization
        rows: Each row is a list of cell values (strings)
        header_mapping_confidence: 0.0–1.0; how reliable the header extraction is
        raw_html: Original table HTML if available (pdfplumber/Unstructured)
    """
    table_index: int
    table_id: str
    page: Optional[int]
    caption: Optional[str]
    headers: List[str]
    rows: List[List[str]]
    header_mapping_confidence: float
    raw_html: Optional[str]


def parse_pdf_unstructured(raw_bytes: bytes, config: CKBConfig) -> List[DocumentElement]:
    """Parse PDF using Unstructured.

    Uses partition_pdf() with strategy="auto".

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration

    Returns:
        List of DocumentElement objects

    Raises:
        Exception if parsing fails
    """
    logger.debug("Parsing PDF with Unstructured")

    # Lazy import — unstructured has heavy optional dependencies
    from unstructured.partition.pdf import partition_pdf  # noqa: PLC0415

    # Save to temporary BytesIO for Unstructured
    pdf_file = BytesIO(raw_bytes)

    # Parse with Unstructured (using "fast" strategy to avoid inference dependencies)
    # "fast" uses pdfminer.six for text extraction without ML models
    elements_raw = partition_pdf(file=pdf_file, strategy="fast")

    # Convert to DocumentElement
    elements = []
    for idx, elem in enumerate(elements_raw):
        # Get element type
        element_type = type(elem).__name__

        # Extract text
        text = str(elem).strip()
        if not text:
            continue

        # Extract metadata
        metadata: Dict[str, Any] = {}

        # Extract page number from Unstructured metadata
        page_number = None
        if hasattr(elem, 'metadata') and hasattr(elem.metadata, 'page_number'):
            page_number = elem.metadata.page_number

        # Extract bounding box if available
        if (hasattr(elem, 'metadata')
                and hasattr(elem.metadata, 'coordinates')
                and elem.metadata.coordinates is not None):
            metadata['bbox'] = {
                'x1': elem.metadata.coordinates.points[0][0],
                'y1': elem.metadata.coordinates.points[0][1],
                'x2': elem.metadata.coordinates.points[2][0],
                'y2': elem.metadata.coordinates.points[2][1],
            }

        elements.append(DocumentElement(
            element_id=idx,
            element_type=element_type,
            text=text,
            metadata=metadata,
            page_number=page_number,
            parent_id=None
        ))

    logger.debug("Unstructured parsed %d elements", len(elements))
    return elements


def parse_pdf_pymupdf(raw_bytes: bytes, config: CKBConfig) -> List[DocumentElement]:
    """Parse PDF using PyMuPDF (fitz).

    Uses page.get_text("dict") for block-level structure.
    Heading detection heuristic: blocks with large font size or bold flags.

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration

    Returns:
        List of DocumentElement objects

    Raises:
        Exception if parsing fails
    """
    logger.debug("Parsing PDF with PyMuPDF")

    doc = fitz.open(stream=raw_bytes, filetype="pdf")
    elements = []
    elem_id = 0

    # Calculate median font size for heading detection
    all_font_sizes = []
    for page in doc:
        blocks = page.get_text("dict")["blocks"]
        for block in blocks:
            if "lines" in block:
                for line in block["lines"]:
                    for span in line["spans"]:
                        all_font_sizes.append(span["size"])

    median_font_size = sorted(all_font_sizes)[len(all_font_sizes) // 2] if all_font_sizes else 12.0
    heading_threshold = median_font_size * 1.3

    # Extract text blocks with column-aware ordering (PQ-01-B)
    for page_num, page in enumerate(doc, start=1):
        blocks = page.get_text("dict")["blocks"]
        page_width = page.rect.width

        # Multi-column detection: check for significant left/right column separation
        text_blocks = [b for b in blocks if "lines" in b]
        if text_blocks and page_width > 0:
            left_blocks = [b for b in text_blocks if b["bbox"][2] < page_width * 0.60]
            right_blocks = [b for b in text_blocks if b["bbox"][0] > page_width * 0.40]
            is_multi_column = len(left_blocks) >= 3 and len(right_blocks) >= 3

            if is_multi_column:
                # Split by x-centroid relative to page midpoint, sort each column by y0
                mid = page_width / 2
                left_col = sorted(
                    [b for b in text_blocks if (b["bbox"][0] + b["bbox"][2]) / 2 <= mid],
                    key=lambda b: b["bbox"][1]
                )
                right_col = sorted(
                    [b for b in text_blocks if (b["bbox"][0] + b["bbox"][2]) / 2 > mid],
                    key=lambda b: b["bbox"][1]
                )
                ordered_blocks = left_col + right_col
                logger.debug(
                    "PDF page %d: multi_column=True, %d left blocks, %d right blocks",
                    page_num, len(left_col), len(right_col)
                )
            else:
                ordered_blocks = sorted(text_blocks, key=lambda b: b["bbox"][1])
        else:
            ordered_blocks = [b for b in blocks if "lines" in b]

        for block in ordered_blocks:
            # Extract text from block
            block_text = ""
            is_bold = False
            font_size = 0.0
            bbox = block.get("bbox", (0, 0, 0, 0))

            for line in block["lines"]:
                for span in line["spans"]:
                    block_text += span["text"]
                    font_size = max(font_size, span["size"])
                    if "bold" in span.get("font", "").lower():
                        is_bold = True
                block_text += " "

            block_text = block_text.strip()
            if not block_text:
                continue

            # Determine element type (heading vs paragraph)
            if font_size > heading_threshold or is_bold:
                element_type = "Header"
            else:
                element_type = "NarrativeText"

            metadata = {
                "bbox": {
                    "x1": bbox[0],
                    "y1": bbox[1],
                    "x2": bbox[2],
                    "y2": bbox[3],
                }
            }

            elements.append(DocumentElement(
                element_id=elem_id,
                element_type=element_type,
                text=block_text,
                metadata=metadata,
                page_number=page_num,
                parent_id=None
            ))
            elem_id += 1

    doc.close()
    logger.debug("PyMuPDF parsed %d elements", len(elements))
    return elements


def extract_tables_pdfplumber(raw_bytes: bytes, config: CKBConfig, doc_id_suffix: str) -> List[TableStructure]:
    """Extract tables from PDF using pdfplumber with coordinate-based detection.

    Uses page.find_tables() for bbox access (caption detection) instead of
    page.extract_tables(). This is table extraction only, not full document parsing.

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration
        doc_id_suffix: Last 6 chars of doc_id for table_id generation

    Returns:
        List of TableStructure objects

    Raises:
        Exception if extraction fails (non-fatal, caller should log warning)
    """
    logger.debug("Extracting tables with pdfplumber")

    _CAPTION_RE = re.compile(r'(?i)(table|figure|exhibit)\s*[\d\.]+[^.]*')

    pdf_file = BytesIO(raw_bytes)
    tables: List[TableStructure] = []
    table_index = 0

    with pdfplumber.open(pdf_file) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            found_tables = page.find_tables()

            for tbl in found_tables:
                table_data = tbl.extract()
                if not table_data or len(table_data) < 2:
                    # Need at least header + 1 data row
                    continue

                # Caption detection: crop region above table
                caption = None
                try:
                    x0, top, x1, bottom = tbl.bbox
                    caption_region = (x0, max(0, top - 60), x1, top)
                    text_above = page.crop(caption_region).extract_text() or ""
                    m = _CAPTION_RE.search(text_above)
                    if m:
                        caption = m.group(0).strip()
                except Exception:
                    caption = None

                # Generate table_id
                table_id = f"tbl_{doc_id_suffix}_{table_index:04d}"

                # Determine headers and data rows
                headers, data_rows, confidence = _extract_table_headers(table_data)
                if len(headers) < 2:
                    continue

                tables.append(TableStructure(
                    table_index=table_index,
                    table_id=table_id,
                    page=page_num,
                    caption=caption,
                    headers=headers,
                    rows=data_rows,
                    header_mapping_confidence=confidence,
                    raw_html=None,
                ))
                table_index += 1

    logger.debug("Extracted %d tables from PDF", len(tables))
    return tables


_MD_CLEAN = re.compile(r'<br\s*/?>', re.IGNORECASE)
_MD_STRIKE = re.compile(r'~~(.+?)~~')
_MD_BOLD = re.compile(r'\*\*(.+?)\*\*')


def _md_clean_cell(text: str) -> str:
    """Strip pymupdf4llm rendering artifacts from a table cell value."""
    text = _MD_CLEAN.sub(' ', text)       # <br> → space
    text = _MD_STRIKE.sub(r'\1', text)    # ~~x~~ → x
    text = _MD_BOLD.sub(r'\1', text)      # **x** → x
    return ' '.join(text.split())         # collapse whitespace


def _md_parse_row(line: str) -> List[str]:
    """Split a markdown table row on | and strip boundary empty tokens."""
    parts = [_md_clean_cell(p) for p in line.split("|")]
    while parts and parts[0] == "":
        parts.pop(0)
    while parts and parts[-1] == "":
        parts.pop()
    return parts


def _md_is_separator(cells: List[str]) -> bool:
    """Return True if all cells match the markdown table separator pattern (---|---)."""
    return bool(cells) and all(re.match(r'^[-: ]+$', c) for c in cells)


def extract_tables_pymupdf4llm(
    raw_bytes: bytes,
    config: CKBConfig,
    doc_id_suffix: str,
) -> List[TableStructure]:
    """Extract tables from PDF using pymupdf4llm markdown output.

    Captures text-flow tables including borderless columns (e.g. method-name
    columns in academic comparison tables) that pdfplumber misses due to
    coordinate-only cell detection. Used alongside pdfplumber in the merge
    dispatcher; results are deduplicated by numeric cell fingerprint.

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration (accepted for interface parity, not read)
        doc_id_suffix: Last 6 chars of doc_id for table_id generation

    Returns:
        List of TableStructure objects

    Raises:
        Exception if extraction fails (non-fatal; caller logs warning and uses [])
    """
    import pymupdf4llm  # lazy import — surfaces ImportError to caller naturally

    doc = fitz.open(stream=raw_bytes, filetype="pdf")
    page_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
    doc.close()

    tables: List[TableStructure] = []
    table_index = 0

    def _flush(page: int, hdrs: List[str], rows: List[List[str]]) -> None:
        nonlocal table_index
        if not rows:
            return
        if len(rows) < 2:
            return
        if all(all(c == "" for c in row) for row in rows):
            return
        if len(hdrs) < 2:
            return
        if any('.....' in h for h in hdrs):
            return
        if hdrs and len(hdrs[0].split()) >= 5:
            return
        if all(h == "" for h in hdrs):
            col_count = len(rows[0]) if rows else len(hdrs)
            final_headers = [f"Col_{i}" for i in range(col_count)]
            confidence = 0.4
        else:
            final_headers = [h if h else f"Col_{i}" for i, h in enumerate(hdrs)]
            confidence = 1.0 if any(h != "" for h in hdrs) else 0.4
        tables.append(TableStructure(
            table_index=table_index,
            table_id=f"tbl_{doc_id_suffix}_{table_index:04d}",
            page=page,
            caption=None,
            headers=final_headers,
            rows=rows,
            header_mapping_confidence=confidence,
            raw_html=None,
        ))
        table_index += 1

    for chunk in page_chunks:
        page_md: str = chunk.get("text", "")
        page_num: int = chunk["metadata"]["page_number"]  # 1-indexed

        lines = page_md.splitlines()
        in_table = False
        headers: List[str] = []
        data_rows: List[List[str]] = []

        for line in lines:
            if "|" in line:
                row_cells = _md_parse_row(line)
                if not in_table:
                    if not _md_is_separator(row_cells):
                        in_table = True
                        headers = row_cells
                        data_rows = []
                    # separator before header: unusual edge case, skip line
                else:
                    if not _md_is_separator(row_cells):
                        data_rows.append(row_cells)
            else:
                if in_table:
                    _flush(page_num, headers, data_rows)
                    in_table = False
                    headers = []
                    data_rows = []

        if in_table:
            _flush(page_num, headers, data_rows)

    logger.debug("pymupdf4llm extracted %d tables from PDF", len(tables))
    return tables


_NUMERIC_CELL = re.compile(r'^\d[\d.,]+$')


def _numeric_cells(table: TableStructure) -> set:
    """Extract numeric cell values of 3+ chars as a deduplication fingerprint."""
    result = set()
    for row in table.rows:
        for cell in row:
            cell = cell.strip() if cell else ""
            if len(cell) >= 3 and _NUMERIC_CELL.match(cell):
                result.add(cell)
    return result


def _find_duplicate(
    candidate: TableStructure,
    pool: List[TableStructure],
    used: set,
) -> Optional[TableStructure]:
    """Return the first table in pool that is likely the same table as candidate.

    Duplicate criterion: same page AND >50% overlap in numeric cell fingerprints.
    Numeric values are objective (come from the PDF itself) and do not depend on
    how each extractor labels columns. Column names differ between extractors and
    are unreliable for matching.
    """
    cand_nums = _numeric_cells(candidate)
    if not cand_nums:
        return None
    for t in pool:
        if id(t) in used or t.page != candidate.page:
            continue
        t_nums = _numeric_cells(t)
        if not t_nums:
            continue
        overlap = len(cand_nums & t_nums) / min(len(cand_nums), len(t_nums))
        if overlap > 0.5:
            return t
    return None


def _merge_extractor_tables(
    pp: List[TableStructure],
    mu: List[TableStructure],
    doc_id_suffix: str,
) -> List[TableStructure]:
    """Merge pdfplumber and pymupdf4llm tables, deduplicating by content overlap.

    For duplicate tables (same page, >50% numeric cell overlap):
      - Keep the version with more columns (more complete representation).
    For unique tables (found by only one extractor):
      - Keep all of them.
    Renumbers table_index and table_id sequentially after merge.
    """
    merged = []
    used_mu_ids: set = set()

    for pt in pp:
        match = _find_duplicate(pt, mu, used_mu_ids)
        if match:
            used_mu_ids.add(id(match))
            merged.append(pt if len(pt.headers) >= len(match.headers) else match)
        else:
            merged.append(pt)

    for mt in mu:
        if id(mt) not in used_mu_ids:
            merged.append(mt)

    for i, t in enumerate(merged):
        t.table_index = i
        t.table_id = f"tbl_{doc_id_suffix}_{i:04d}"

    return merged


def extract_tables_from_pdf(raw_bytes: bytes, config: CKBConfig, doc_id_suffix: str) -> List[TableStructure]:
    """Dispatcher: always run both extractors and merge results.

    Both extractors run on every PDF. Tables found by both are deduplicated by
    numeric cell overlap — the version with more columns wins. Tables found by
    only one extractor are kept as-is.

    This ensures pdfplumber's coordinate-accurate GAME score tables and
    pymupdf4llm's text-flow Method columns are both captured for academic PDFs,
    while avoiding duplicate chunks for the same underlying table.

    Exceptions from extract_tables_pdfplumber propagate to the caller; all four
    call sites in rescue_pdf.py wrap in try/except and set table_structures=[].

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration
        doc_id_suffix: Last 6 chars of doc_id for table_id generation

    Returns:
        List of TableStructure objects (may be empty)
    """
    pp_tables = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
    mu_tables = extract_tables_pymupdf4llm(raw_bytes, config, doc_id_suffix)

    if not pp_tables and not mu_tables:
        return []
    if not pp_tables:
        return mu_tables
    if not mu_tables:
        return pp_tables
    return _merge_extractor_tables(pp_tables, mu_tables, doc_id_suffix)


def parse_pdf_grobid(raw_bytes: bytes, config: CKBConfig) -> List[DocumentElement]:
    """Parse PDF using GROBID.

    Sends PDF to GROBID API, parses TEI XML response.

    Args:
        raw_bytes: Raw PDF bytes
        config: CKB configuration

    Returns:
        List of DocumentElement objects

    Raises:
        GrobidError if GROBID parsing fails
    """
    import httpx
    from xml.etree import ElementTree as ET

    logger.debug("Parsing PDF with GROBID")

    # Get GROBID config
    grobid_cfg = config.runtime.get("optional_services", {}).get("grobid", {})
    endpoint = grobid_cfg.get("endpoint", "http://localhost:8070")
    timeout = grobid_cfg.get("timeout_s", 30)

    # Send to GROBID
    url = f"{endpoint}/api/processFulltextDocument"
    files = {"input": ("document.pdf", raw_bytes, "application/pdf")}

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(url, files=files)
            response.raise_for_status()
    except Exception as e:
        raise GrobidError(f"GROBID API request failed: {e}")

    # Parse TEI XML
    try:
        root = ET.fromstring(response.content)
    except Exception as e:
        raise GrobidError(f"GROBID TEI XML parsing failed: {e}")

    # Define TEI namespace
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}

    elements = []
    elem_id = 0

    # Extract text elements from TEI
    # Find all <div> sections in body
    body = root.find(".//tei:text/tei:body", ns)
    if body is None:
        raise GrobidError("No <body> found in GROBID TEI")

    for div in body.findall(".//tei:div", ns):
        # Extract section heading
        head = div.find("tei:head", ns)
        if head is not None and head.text:
            elements.append(DocumentElement(
                element_id=elem_id,
                element_type="Title",
                text=head.text.strip(),
                metadata={"grobid_section": div.get("type", "body")},
                page_number=None,
                parent_id=None
            ))
            elem_id += 1

        # Extract paragraphs
        for p in div.findall("tei:p", ns):
            text = "".join(p.itertext()).strip()
            if text:
                elements.append(DocumentElement(
                    element_id=elem_id,
                    element_type="NarrativeText",
                    text=text,
                    metadata={"grobid_section": div.get("type", "body")},
                    page_number=None,
                    parent_id=None
                ))
                elem_id += 1

    # Extract figures
    for figure in root.findall(".//tei:figure", ns):
        fig_desc = figure.find("tei:figDesc", ns)
        if fig_desc is not None and fig_desc.text:
            elements.append(DocumentElement(
                element_id=elem_id,
                element_type="FigureCaption",
                text=fig_desc.text.strip(),
                metadata={"grobid_element": "figure"},
                page_number=None,
                parent_id=None
            ))
            elem_id += 1

    # Extract formulas
    for formula in root.findall(".//tei:formula", ns):
        text = "".join(formula.itertext()).strip()
        if text:
            elements.append(DocumentElement(
                element_id=elem_id,
                element_type="Formula",
                text=text,
                metadata={"grobid_element": "formula"},
                page_number=None,
                parent_id=None
            ))
            elem_id += 1

    # Extract footnotes
    for note in root.findall(".//tei:note[@type='foot']", ns):
        text = "".join(note.itertext()).strip()
        if text:
            elements.append(DocumentElement(
                element_id=elem_id,
                element_type="Footer",  # Mapped to "footnote" by chunker _ELEMENT_TYPE_MAP
                text=text,
                metadata={"grobid_element": "footnote"},
                page_number=None,
                parent_id=None
            ))
            elem_id += 1

    logger.debug("GROBID parsed %d elements", len(elements))
    return elements


def _extract_table_headers(table_data: List[List[str]]) -> tuple[List[str], List[List[str]], float]:
    """Extract headers from table data with confidence scoring.

    Args:
        table_data: Raw table as list of rows (each row is list of cells)

    Returns:
        Tuple of (headers, data_rows, confidence)
        - confidence: 1.0 = perfect header row, 0.2 = fallback to column indices
    """
    if not table_data or len(table_data) < 1:
        return [], [], 0.0

    # Try first row as headers
    first_row = table_data[0]

    # Clean cells
    cleaned_first = [str(cell).strip() if cell else "" for cell in first_row]

    # Check if first row looks like headers
    non_empty = [h for h in cleaned_first if h]
    has_empty = len(non_empty) < len(cleaned_first)

    # If all non-empty and no merged cells, confidence 1.0
    if not has_empty and len(non_empty) > 0:
        confidence = 1.0
        headers = cleaned_first
        data_rows = [[str(cell).strip() if cell else "" for cell in row] for row in table_data[1:]]

    # If some empty cells but mostly filled (>50%), confidence 0.8
    elif len(non_empty) >= len(cleaned_first) * 0.6:
        confidence = 0.8
        # Fill empty headers with column indices
        headers = [h if h else f"Col_{i}" for i, h in enumerate(cleaned_first)]
        data_rows = [[str(cell).strip() if cell else "" for cell in row] for row in table_data[1:]]

    # Otherwise, guess headers from first data row (confidence 0.4)
    else:
        confidence = 0.4
        headers = [f"Col_{i}" for i in range(len(first_row))]
        data_rows = [[str(cell).strip() if cell else "" for cell in row] for row in table_data]

    return headers, data_rows, confidence



def check_grobid_available(config: CKBConfig) -> bool:
    """Check if GROBID service is available.

    Args:
        config: CKB configuration

    Returns:
        True if GROBID is enabled and reachable
    """
    import httpx

    grobid_cfg = config.runtime.get("optional_services", {}).get("grobid", {})

    if not grobid_cfg.get("enabled", True):
        return False

    endpoint = grobid_cfg.get("endpoint", "http://localhost:8070")

    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(f"{endpoint}/api/isalive")
            return response.status_code == 200
    except Exception as e:
        logger.debug("GROBID availability check failed: %s", e)
        return False
