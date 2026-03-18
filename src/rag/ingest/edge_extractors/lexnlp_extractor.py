"""LexNLP legal citation edge extractor.

Per CP-20 specification §17.2.
"""

import logging
from datetime import datetime, timezone
from typing import List

from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import generate_edge_id

logger = logging.getLogger(__name__)


def check_lexnlp_available() -> bool:
    """Try importing lexnlp. Return True if available, False otherwise.

    Logs a warning on ImportError. Called once per ingest run by the orchestrator.
    """
    try:
        import lexnlp  # noqa: F401
        return True
    except ImportError:
        logger.warning("lexnlp_available: false — LexNLP not installed, skipping legal citation edges")
        return False


def extract_lexnlp_edges(
    doc_chunks: List[ChunkRecord],
    config,
) -> List[EdgeRecord]:
    """Extract legal citation edges using LexNLP.

    For each chunk, calls lexnlp.extract.en.citations.get_citations(chunk.text_norm).
    Each returned citation becomes an EdgeRecord with edge_type="references",
    provenance="lexnlp", to_chunk_id=None.

    Returns [] on ImportError or any exception; does not raise.
    Returns [] immediately if doc_chunks is empty.

    Args:
        doc_chunks: All chunks of one document.
        config: CKBConfig instance (not used currently but kept for interface consistency).
    """
    if not doc_chunks:
        return []

    try:
        from lexnlp.extract.en.citations import get_citations  # type: ignore
    except ImportError:
        logger.warning("LexNLP import failed in extract_lexnlp_edges — returning empty")
        return []

    ckb_id = doc_chunks[0].ckb_id
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    edges: List[EdgeRecord] = []

    for chunk in doc_chunks:
        text = chunk.text_norm or ""
        if not text:
            continue
        try:
            citations = list(get_citations(text))
        except Exception as e:
            logger.warning("LexNLP citation extraction failed for chunk %s: %s", chunk.chunk_id, e)
            continue

        for citation in citations:
            # LexNLP citations are typically dicts or strings; normalize to string
            if isinstance(citation, dict):
                citation_text = " ".join(str(v) for v in citation.values() if v).strip()
            else:
                citation_text = str(citation).strip()
            if not citation_text:
                continue

            edge_id = generate_edge_id(chunk.chunk_id, citation_text, "references", "lexnlp")
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=citation_text,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=0.9,
                provenance="lexnlp",
                evidence_json=None,
                created_at=now,
            ))

    logger.debug("LexNLP extractor: %d legal citation edges extracted", len(edges))
    return edges
