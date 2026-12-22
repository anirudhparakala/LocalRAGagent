"""ID generation functions for RAG system.

All IDs follow deterministic generation schemes per PHASE1_CKB_BUILD_SPEC.md §3.3.
"""

import hashlib
import uuid
from typing import Optional

# Fixed namespace UUID for deterministic Qdrant point IDs
NAMESPACE_CKB = uuid.UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")


def generate_ckb_id(name: str) -> str:
    """Generate deterministic CKB ID from name.

    Args:
        name: Human-readable CKB name

    Returns:
        ckb_id in format: ckb_{hash[:12]}
    """
    name_hash = hashlib.sha256(name.encode("utf-8")).hexdigest()[:12]
    return f"ckb_{name_hash}"


def generate_source_id(canonical_url: str) -> str:
    """Generate deterministic source ID from canonical URL.

    Args:
        canonical_url: Canonicalized URL (normalized, tracking params stripped)

    Returns:
        source_id in format: src_{hash[:12]}
    """
    url_hash = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:12]
    return f"src_{url_hash}"


def generate_doc_id(source_id: str, version: int) -> str:
    """Generate deterministic doc ID from source + version.

    Args:
        source_id: Source ID (e.g., src_abc123def456)
        version: Document version number (1-indexed)

    Returns:
        doc_id in format: doc_{source_id_suffix}_{version:03d}
    """
    source_suffix = source_id.replace("src_", "")
    return f"doc_{source_suffix}_{version:03d}"


def generate_chunk_id(doc_id: str, chunk_index: int) -> str:
    """Generate deterministic chunk ID from doc + index.

    Args:
        doc_id: Document ID (e.g., doc_abc123def456_001)
        chunk_index: 0-based chunk index within document

    Returns:
        chunk_id in format: chk_{doc_id_suffix}_{chunk_index:04d}
    """
    doc_suffix = doc_id.replace("doc_", "")
    return f"chk_{doc_suffix}_{chunk_index:04d}"


def generate_edge_id(
    from_chunk_id: str,
    to_ref: Optional[str],
    edge_type: str,
    provenance: str,
) -> str:
    """Generate deterministic edge ID.

    Args:
        from_chunk_id: Source chunk ID
        to_ref: to_chunk_id if the target chunk is known, else to_external_ref.
                Pass None for external refs without a known target (treated as "").
        edge_type: Edge type (adjacent, parent, references, defines, …)
        provenance: Extraction provenance (structure, spacy_matcher, pattern_matcher, …)

    Returns:
        edge_id in format: edge_{uuid5(NAMESPACE_CKB, key).hex}  (32 hex chars)
    """
    _key = f"{from_chunk_id}:{to_ref or ''}:{edge_type}:{provenance}"
    return f"edge_{uuid.uuid5(NAMESPACE_CKB, _key).hex}"


def generate_entity_id(ckb_id: str, norm: str, label: str) -> str:
    """Generate deterministic entity ID.

    Args:
        ckb_id: CKB the entity belongs to
        norm: Normalized entity text (see entity_extractor.normalize_entity)
        label: spaCy NER label (PERSON, ORG, GPE, ...)

    Returns:
        entity_id in format: ent_{uuid5(NAMESPACE_CKB, key).hex}  (32 hex chars)
    """
    _key = f"entity|{ckb_id}|{norm}|{label}"
    return f"ent_{uuid.uuid5(NAMESPACE_CKB, _key).hex}"


def generate_qdrant_point_id(chunk_id: str) -> uuid.UUID:
    """Generate deterministic Qdrant point UUID from chunk ID.

    Uses uuid5 with a fixed namespace for reproducibility.

    Args:
        chunk_id: Chunk ID (e.g., chk_abc123def456_001_0042)

    Returns:
        UUID (uuid5) for Qdrant point
    """
    return uuid.uuid5(NAMESPACE_CKB, chunk_id)


def generate_ingest_run_id() -> str:
    """Generate non-deterministic ingest run ID.

    Non-deterministic because each run is a unique event.
    Uses uuid4 for randomness.

    Returns:
        ingest_run_id in format: run_{uuid4_hex[:12]}
    """
    run_uuid = uuid.uuid4().hex[:12]
    return f"run_{run_uuid}"
