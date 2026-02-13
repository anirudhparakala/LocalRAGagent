"""HTML parsing using Unstructured.

Per PHASE1_CKB_BUILD_SPEC.md §8.1.
"""

from typing import List
from unstructured.partition.html import partition_html
import io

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
