"""EdgeRecord data model.

Per PHASE1_CKB_BUILD_SPEC.md §17 and architecture §4.1.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class EdgeRecord:
    """A graph edge between two chunks or to an external reference.

    Attributes:
        edge_id: Deterministic edge ID (edge_{uuid5.hex})
        ckb_id: Parent CKB ID
        from_chunk_id: Source chunk ID
        to_chunk_id: Target chunk ID (None for external-reference edges)
        to_external_ref: External reference string (None for intra-doc edges)
        edge_type: One of: adjacent, parent, references, defines, suggested
        suggested: Whether edge is AI-suggested (False for all CP-12 edges)
        active: Whether edge is active (True for all CP-12 edges)
        confidence: Confidence score [0.0, 1.0]
        provenance: Source of extraction (structure, spacy_matcher, pattern_matcher, …)
        evidence_json: Supporting evidence text (None for all CP-12 edges)
        created_at: ISO datetime string at construction time
    """

    edge_id: str
    ckb_id: str
    from_chunk_id: str
    to_chunk_id: Optional[str]
    to_external_ref: Optional[str]
    edge_type: str
    suggested: bool
    active: bool
    confidence: float
    provenance: str
    evidence_json: Optional[str]
    created_at: str
