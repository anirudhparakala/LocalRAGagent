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
    """Try importing the actual citation extractor. Return True if available, False otherwise.

    Tests the full import path used at runtime (not just the top-level package) so
    that missing transitive dependencies (e.g. reporters-db) are caught here rather
    than silently failing inside extract_lexnlp_edges on every source.
    """
    try:
        from lexnlp.extract.en.citations import get_citations  # noqa: F401
        return True
    except ImportError as e:
        logger.warning("lexnlp_available: false — %s (run: pip install reporters-db==3.2.32)", e)
        return False


def extract_lexnlp_edges(
    doc_chunks: List[ChunkRecord],
    config,
) -> List[EdgeRecord]:
    """Extract legal citation edges using LexNLP.

    Runs three extractors per chunk:
      - get_regulations: U.S.C., C.F.R., Public Law references (e.g. "5 U.S.C. § 552")
      - get_acts: named acts (e.g. "Sunshine Act", "Freedom of Information Act")
      - get_citations: reporter case citations (e.g. "347 U.S. 483 (1954)")

    Each match becomes an EdgeRecord with edge_type="references", provenance="lexnlp",
    to_chunk_id=None (no intra-CKB resolution — external legal reference only).

    Returns [] on ImportError or any exception; does not raise.
    Returns [] immediately if doc_chunks is empty.

    Args:
        doc_chunks: All chunks of one document.
        config: CKBConfig instance (not used currently but kept for interface consistency).
    """
    if not doc_chunks:
        return []

    try:
        from lexnlp.extract.en.regulations import get_regulations  # type: ignore
        from lexnlp.extract.en.acts import get_acts                # type: ignore
        from lexnlp.extract.en.citations import get_citations      # type: ignore
    except ImportError as e:
        logger.warning("LexNLP import failed in extract_lexnlp_edges — returning empty: %s", e)
        return []

    ckb_id = doc_chunks[0].ckb_id
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    edges: List[EdgeRecord] = []

    for chunk in doc_chunks:
        text = chunk.text_norm or ""
        if not text:
            continue

        refs: List[str] = []

        # 1. Statute / regulation references (U.S.C., C.F.R., Public Law, etc.)
        try:
            for reg in get_regulations(text):
                # Returns (regulation_type, regulation_text) tuples
                reg_text = reg[1].strip() if isinstance(reg, tuple) and len(reg) >= 2 else str(reg).strip()
                if reg_text:
                    refs.append(reg_text)
        except Exception as e:
            logger.warning("LexNLP get_regulations failed for chunk %s: %s", chunk.chunk_id, e)

        # 2. Named acts (Sunshine Act, FOIA, etc.)
        try:
            for act in get_acts(text):
                act_text = act.get("act_name", "") if isinstance(act, dict) else str(act)
                act_text = act_text.strip()
                if act_text:
                    refs.append(act_text)
        except Exception as e:
            logger.warning("LexNLP get_acts failed for chunk %s: %s", chunk.chunk_id, e)

        # 3. Reporter case citations (347 U.S. 483 format)
        try:
            for citation in get_citations(text):
                if isinstance(citation, dict):
                    citation_text = " ".join(str(v) for v in citation.values() if v).strip()
                else:
                    citation_text = str(citation).strip()
                if citation_text:
                    refs.append(citation_text)
        except Exception as e:
            logger.warning("LexNLP get_citations failed for chunk %s: %s", chunk.chunk_id, e)

        for ref_text in refs:
            edge_id = generate_edge_id(chunk.chunk_id, ref_text, "references", "lexnlp")
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=ref_text,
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
