"""HTML parsing using Unstructured and trafilatura.

Per PHASE1_CKB_BUILD_SPEC.md §8.1.
"""

from typing import List
from unstructured.partition.html import partition_html
import io
import trafilatura
from xml.etree import ElementTree as ET

from ..models.elements import DocumentElement
from ..config import CKBConfig


def parse_html(raw_bytes: bytes, config: CKBConfig) -> List[DocumentElement]:
    """Parse HTML bytes into DocumentElement list using Unstructured.

    Args:
        raw_bytes: Raw HTML content bytes
        config: CKB configuration object

    Returns:
        List of DocumentElement objects

    Raises:
        Exception: If parsing fails completely
    """
    # Convert bytes to file-like object for Unstructured
    file_obj = io.BytesIO(raw_bytes)

    try:
        # Partition HTML using Unstructured
        elements = partition_html(file=file_obj)

        # Map Unstructured elements to DocumentElement schema
        doc_elements = []
        for idx, elem in enumerate(elements):
            # Extract metadata
            metadata = elem.metadata.to_dict() if hasattr(elem.metadata, 'to_dict') else {}

            # Get element type
            element_type = elem.category if hasattr(elem, 'category') else 'Unknown'

            # For Table elements: robustly extract text_as_html for CQ-03 key-value formatting.
            # to_dict() may omit it or return None; try the attribute directly as well.
            # Normalize empty/whitespace-only strings to None so chunker fallback triggers.
            if element_type == 'Table':
                html_val = metadata.get('text_as_html') or getattr(elem.metadata, 'text_as_html', None)
                if isinstance(html_val, str):
                    html_val = html_val.strip() or None
                metadata['text_as_html'] = html_val

            # Get text content
            text = str(elem) if hasattr(elem, '__str__') else ''

            # Create DocumentElement
            doc_elem = DocumentElement(
                element_id=idx,
                element_type=element_type,
                text=text,
                metadata=metadata,
                page_number=None,  # HTML has no pages
                parent_id=None  # Flatten for now
            )
            doc_elements.append(doc_elem)

        return doc_elements

    except Exception as e:
        # Re-raise with context
        raise Exception(f"HTML parsing failed: {e}") from e


def parse_html_trafilatura(raw_bytes: bytes, config: CKBConfig) -> List[DocumentElement]:
    """Parse HTML using trafilatura as fallback parser.

    Primary: Extracts with output_format="xml" for structural tags.
    Fallback: Extracts plain text and splits by paragraph breaks.

    Args:
        raw_bytes: Raw HTML content bytes
        config: CKB configuration object

    Returns:
        List of DocumentElement objects

    Raises:
        Exception: If parsing fails completely
    """
    try:
        # Try XML output first for structure
        xml_output = trafilatura.extract(
            raw_bytes,
            output_format='xml',
            include_comments=False,
            include_tables=True
        )

        if xml_output:
            # Parse XML to DocumentElements
            doc_elements = _parse_trafilatura_xml(xml_output)
            if doc_elements:
                return doc_elements

        # Fallback: Plain text extraction
        plain_text = trafilatura.extract(
            raw_bytes,
            output_format='txt',
            include_comments=False,
            include_tables=True
        )

        if not plain_text:
            raise Exception("trafilatura extracted no content")

        # Split by paragraph breaks
        paragraphs = [p.strip() for p in plain_text.split('\n\n') if p.strip()]

        doc_elements = []
        for idx, para in enumerate(paragraphs):
            doc_elem = DocumentElement(
                element_id=idx,
                element_type='paragraph',
                text=para,
                metadata={},
                page_number=None,
                parent_id=None
            )
            doc_elements.append(doc_elem)

        return doc_elements

    except Exception as e:
        raise Exception(f"trafilatura parsing failed: {e}") from e


def _parse_trafilatura_xml(xml_string: str) -> List[DocumentElement]:
    """Parse trafilatura XML output to DocumentElements.

    Maps XML tags to element types:
    - <head> → heading
    - <p> → paragraph
    - <list> items → list_item
    - <code> → code
    - <quote> → blockquote
    - Others → paragraph

    Args:
        xml_string: XML output from trafilatura

    Returns:
        List of DocumentElement objects, or empty list if parsing fails
    """
    try:
        root = ET.fromstring(xml_string)
        doc_elements = []
        element_id = 0

        # Traverse XML tree
        for elem in root.iter():
            text_content = (elem.text or '').strip()
            if not text_content:
                continue

            # Map tag to element_type
            tag = elem.tag.lower()
            if tag == 'head':
                element_type = 'heading'
            elif tag == 'p':
                element_type = 'paragraph'
            elif tag == 'item':  # trafilatura uses 'item' for list items
                element_type = 'list_item'
            elif tag == 'code':
                element_type = 'code'
            elif tag == 'quote':
                element_type = 'blockquote'
            else:
                element_type = 'paragraph'

            doc_elem = DocumentElement(
                element_id=element_id,
                element_type=element_type,
                text=text_content,
                metadata={'xml_tag': tag},
                page_number=None,
                parent_id=None
            )
            doc_elements.append(doc_elem)
            element_id += 1

        return doc_elements

    except Exception:
        # XML parsing failed, return empty list to trigger plain text fallback
        return []
