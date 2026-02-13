"""DocumentElement data model.

Matches PHASE1_CKB_BUILD_SPEC.md §8.1 JSON schema.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class DocumentElement:
    """Parsed document element from Unstructured or other parsers.

    Attributes:
        element_id: Unique ID within document (0-indexed)
        element_type: Type of element (Title, NarrativeText, ListItem, Table, etc.)
        text: Extracted text content
        metadata: Additional metadata (page, coordinates, etc.)
        page_number: Page number if applicable (PDF)
        parent_id: ID of parent container element if hierarchical
    """
    element_id: int
    element_type: str
    text: str
    metadata: Dict[str, Any]
    page_number: Optional[int] = None
    parent_id: Optional[int] = None
