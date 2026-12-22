"""Graph builder: adjacency, parent, and structure-level reference edges.

Entry point: build_graph(doc_chunks, config) -> list[EdgeRecord]

Adjacency edges (§17.1):
  chunk_i → chunk_i+1 only when heading_path is identical (unidirectional).

Parent edges (§17.1):
  Two-pass anchor-map algorithm; immediate parent scope only.

Structure-level reference edges (§17.1):
  DOI and arXiv refs extracted from text_norm with provenance="structure",
  confidence=1.0.  Uses the same regexes and normalize_doi_arxiv() from
  pattern_matcher.py — no inline normalization logic.

Explicit edge extractors (§17.2):
  Calls extract_spacy_edges() and extract_pattern_edges() from the
  edge_extractors sub-package.  These are always called regardless of the
  suggested_edges_enabled config flag (they are explicit, not suggested).
  Only add_adjacency_edges and add_parent_edges flags gate their edge types.

In-memory dedup by edge_id before returning; provenance-based collapsing is
the responsibility of bulk_insert_edges().
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from rag.ingest.edge_extractors.pattern_matcher import (
    _ARXIV_RE,
    _DOI_RE,
    normalize_doi_arxiv,
)
from rag.ingest.edge_extractors.pattern_matcher import extract_pattern_edges
from rag.ingest.edge_extractors.spacy_matcher import extract_spacy_edges
from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import generate_edge_id

logger = logging.getLogger(__name__)


def build_graph(
    doc_chunks: List[ChunkRecord],
    config,
    grobid_available: bool = False,
    lexnlp_available: bool = False,
    conn=None,
) -> List[EdgeRecord]:
    """Build the full graph for a single document's chunks.

    Args:
        doc_chunks: All ChunkRecord objects from one document, in any order.
                    Must all share the same ckb_id.  Returns [] immediately
                    if the list is empty.
        config: CKBConfig instance.  Reads config.runtime["graph"] flags:
                  add_adjacency_edges (bool)
                  add_parent_edges   (bool)
        conn: Optional SQLite connection to the CKB database.  When given and
              graph_expansion.entity.enabled, entities of doc_chunks are
              extracted and stored (CP-S02).  Failures are logged and never
              raised.  Entities are not edges: the returned list is unchanged.

    Returns:
        Deduplicated list of EdgeRecord (in-memory dedup by edge_id only;
        provenance-based collapsing is handled by bulk_insert_edges).
    """
    if not doc_chunks:
        return []

    ckb_id: str = doc_chunks[0].ckb_id
    graph_cfg: Dict = config.runtime.get("graph", {})
    add_adjacency: bool = graph_cfg.get("add_adjacency_edges", True)
    add_parent: bool = graph_cfg.get("add_parent_edges", True)

    # Sort once by chunk_index — used by both adjacency and parent passes.
    chunks_sorted: List[ChunkRecord] = sorted(doc_chunks, key=lambda c: c.chunk_index)

    all_edges: List[EdgeRecord] = []

    if add_adjacency:
        all_edges.extend(_build_adjacency_edges(chunks_sorted, ckb_id))

    if add_parent:
        all_edges.extend(_build_parent_edges(chunks_sorted, ckb_id))

    # Structure-level DOI/arXiv reference edges
    all_edges.extend(_build_structure_ref_edges(chunks_sorted, ckb_id))

    # Explicit extractors — always run (not gated by suggested_edges_enabled)
    all_edges.extend(extract_spacy_edges(doc_chunks, config))
    all_edges.extend(extract_pattern_edges(doc_chunks, config))

    # Optional extractors — lazy imports to avoid hard dependency errors
    if grobid_available:
        from rag.ingest.edge_extractors.grobid_extractor import extract_grobid_edges
        all_edges.extend(extract_grobid_edges(doc_chunks, config))

    if lexnlp_available:
        from rag.ingest.edge_extractors.lexnlp_extractor import extract_lexnlp_edges
        all_edges.extend(extract_lexnlp_edges(doc_chunks, config))

    # In-memory dedup by edge_id (removes exact duplicates only)
    seen: Dict[str, EdgeRecord] = {}
    for edge in all_edges:
        if edge.edge_id not in seen:
            seen[edge.edge_id] = edge

    # Entity extraction hook (CP-S02): non-fatal by contract.
    if conn is not None:
        try:
            from rag.ingest.edge_extractors.entity_extractor import (
                extract_and_store_entities,
            )

            extract_and_store_entities(conn, doc_chunks)
        except Exception as exc:
            logger.warning("Entity extraction failed (non-fatal): %s", exc)

    return list(seen.values())


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_adjacency_edges(
    chunks: List[ChunkRecord], ckb_id: str
) -> List[EdgeRecord]:
    """Emit chunk_i → chunk_i+1 edges where heading_path is identical."""
    edges: List[EdgeRecord] = []
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    for i in range(len(chunks) - 1):
        c_i = chunks[i]
        c_next = chunks[i + 1]
        # Section boundary check: exact list equality on heading_path
        if c_i.heading_path != c_next.heading_path:
            continue
        edge_id = generate_edge_id(
            c_i.chunk_id, c_next.chunk_id, "adjacent", "structure"
        )
        edges.append(EdgeRecord(
            edge_id=edge_id,
            ckb_id=ckb_id,
            from_chunk_id=c_i.chunk_id,
            to_chunk_id=c_next.chunk_id,
            to_external_ref=None,
            edge_type="adjacent",
            suggested=False,
            active=True,
            confidence=1.0,
            provenance="structure",
            evidence_json=None,
            created_at=now,
        ))

    return edges


def _build_parent_edges(
    chunks: List[ChunkRecord], ckb_id: str
) -> List[EdgeRecord]:
    """Two-pass anchor-map algorithm for immediate parent scope edges."""
    edges: List[EdgeRecord] = []
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    # Pass 1 — build anchor map: first chunk seen at each heading_path.
    anchor: Dict[Tuple, ChunkRecord] = {}
    for chunk in chunks:
        key = tuple(chunk.heading_path)
        if key not in anchor:
            anchor[key] = chunk

    # Pass 2 — emit parent edges.
    for chunk in chunks:
        hp = chunk.heading_path
        if not hp:
            # Root-level chunk — no parent scope.
            continue
        parent_key = tuple(hp[:-1])  # one level up in the heading hierarchy
        parent_chunk = anchor.get(parent_key)
        if parent_chunk is None:
            continue
        if parent_chunk.chunk_id == chunk.chunk_id:
            # Self-loop guard (chunk IS the anchor for its own level).
            continue
        edge_id = generate_edge_id(
            parent_chunk.chunk_id, chunk.chunk_id, "parent", "structure"
        )
        edges.append(EdgeRecord(
            edge_id=edge_id,
            ckb_id=ckb_id,
            from_chunk_id=parent_chunk.chunk_id,
            to_chunk_id=chunk.chunk_id,
            to_external_ref=None,
            edge_type="parent",
            suggested=False,
            active=True,
            confidence=1.0,
            provenance="structure",
            evidence_json=None,
            created_at=now,
        ))

    return edges


def _build_structure_ref_edges(
    chunks: List[ChunkRecord], ckb_id: str
) -> List[EdgeRecord]:
    """Extract DOI/arXiv reference edges from text_norm with provenance='structure'."""
    edges: List[EdgeRecord] = []
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    for chunk in chunks:
        text = chunk.text_norm or ""

        # DOI references
        for match in _DOI_RE.finditer(text):
            normalized = normalize_doi_arxiv(match.group(0))
            if not normalized:
                continue
            edge_id = generate_edge_id(
                chunk.chunk_id, normalized, "references", "structure"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=normalized,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=1.0,
                provenance="structure",
                evidence_json=None,
                created_at=now,
            ))

        # arXiv references
        for match in _ARXIV_RE.finditer(text):
            normalized = normalize_doi_arxiv(match.group(0))
            if not normalized:
                continue
            edge_id = generate_edge_id(
                chunk.chunk_id, normalized, "references", "structure"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=normalized,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=1.0,
                provenance="structure",
                evidence_json=None,
                created_at=now,
            ))

    return edges
