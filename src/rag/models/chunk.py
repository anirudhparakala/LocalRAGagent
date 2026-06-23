"""ChunkRecord data model.

Per PHASE1_CKB_BUILD_SPEC.md §11, §11.3, §12.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any


@dataclass
class ChunkRecord:
    """A single chunk produced by structure-aware chunking.

    Attributes:
        chunk_id: Deterministic ID (chk_{suffix}_{index:04d})
        doc_id: Parent document ID
        ckb_id: Parent CKB ID
        chunk_index: 0-based contiguous index within document
        active: Whether chunk is active (True by default)
        heading_path: Hierarchical heading context
        chunk_type: One of 12 types per ADR-0003
        page: Page number (PDF) or None (HTML)
        element_index_start: First element index included
        element_index_end: Last element index included
        start_offset: Character offset in text_norm (optional)
        end_offset: Character offset in text_norm (optional)
        text_raw: Original text preserving formatting
        text_norm: Normalized text for retrieval
        token_estimate: Estimated token count
        metadata_json: Dict with citation_anchors and flags
    """

    chunk_id: str
    doc_id: str
    ckb_id: str
    chunk_index: int
    active: bool
    heading_path: List[str]
    chunk_type: str
    page: Optional[int]
    element_index_start: int
    element_index_end: int
    start_offset: Optional[int]
    end_offset: Optional[int]
    text_raw: str
    text_norm: str
    token_estimate: int
    metadata_json: Dict[str, Any] = field(default_factory=dict)

    # Dedup/boilerplate fields (set later in pipeline)
    duplicate_of_chunk_id: Optional[str] = None
    boilerplate_flag: bool = False

    # Ephemeral embed field (P1Q-02) — set by inject_context_prefixes, never written to SQLite
    embed_text: Optional[str] = None


# Valid chunk types per ADR-0003
VALID_CHUNK_TYPES = frozenset({
    "paragraph",
    "list_item",
    "table",
    "table_header",
    "table_caption",
    "table_row",
    "code",
    "definition",
    "clause",
    "figure_caption",
    "image_caption",
    "blockquote",
    "footnote",
    "equation",
})

# Atomic chunk types that must never be split
ATOMIC_CHUNK_TYPES = frozenset({
    "figure_caption",
    "image_caption",
    "footnote",
    "equation",
})
