"""GROBID citation edge extractor.

Submits assembled document text to the GROBID processFulltextDocument endpoint
and parses TEI XML response to extract citation edges.

Per CP-20 specification §17.2.
"""

import logging
from datetime import datetime, timezone
from typing import List
from xml.etree import ElementTree

import httpx

from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import generate_edge_id

logger = logging.getLogger(__name__)

_TEI_NS = "http://www.tei-c.org/ns/1.0"


def extract_grobid_edges(
    doc_chunks: List[ChunkRecord],
    config,
) -> List[EdgeRecord]:
    """Extract citation edges by submitting assembled chunk text to GROBID.

    Assembles all chunk text_norm values (joined with '\\n\\n') and submits as
    plain text to GROBID processFulltextDocument endpoint.

    For each <ref type="bibr"> element in TEI XML response:
      - Determines from_chunk_id by tracking cumulative character offsets in
        the assembled text. Falls back to doc_chunks[0].chunk_id if offset
        is unresolvable (which is the common case for processFulltextDocument).
      - Emits EdgeRecord with edge_type="cites", provenance="grobid",
        to_chunk_id=None, to_external_ref=normalized ref text.

    Returns [] on any exception (network, parse, timeout). Logs warning, does not raise.

    Args:
        doc_chunks: All chunks of one document. Caller guarantees non-empty.
        config: CKBConfig instance. Reads:
            config.runtime["optional_services"]["grobid"]["endpoint"]
            config.runtime["optional_services"]["grobid"]["timeout_s"]
    """
    if not doc_chunks:
        return []

    grobid_cfg = config.runtime.get("optional_services", {}).get("grobid", {})
    endpoint = grobid_cfg.get("endpoint", "http://localhost:8070")
    timeout_s = grobid_cfg.get("timeout_s", 30)
    ckb_id = doc_chunks[0].ckb_id
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    # Sort by chunk_index for deterministic offset calculation
    chunks_sorted = sorted(doc_chunks, key=lambda c: c.chunk_index)

    # Assemble text and build cumulative offset map
    parts = []
    cumulative_offsets: List[int] = []  # start offset for each chunk in assembled text
    cursor = 0
    for chunk in chunks_sorted:
        text = chunk.text_norm or ""
        cumulative_offsets.append(cursor)
        parts.append(text)
        cursor += len(text) + 2  # +2 for '\n\n' separator

    assembled_text = "\n\n".join(parts)
    total_len = len(assembled_text)

    try:
        response = httpx.post(
            url=endpoint + "/api/processFulltextDocument",
            files={"input": ("doc.txt", assembled_text.encode("utf-8"), "text/plain")},
            timeout=timeout_s,
        )
        response.raise_for_status()
        tei_xml = response.text
    except Exception as e:
        logger.warning("GROBID request failed (non-fatal): %s", e)
        return []

    try:
        root = ElementTree.fromstring(tei_xml)
    except ElementTree.ParseError as e:
        logger.warning("GROBID TEI XML parse error (non-fatal): %s", e)
        return []

    edges: List[EdgeRecord] = []
    fallback_chunk_id = chunks_sorted[0].chunk_id

    for ref in root.iter(f"{{{_TEI_NS}}}ref"):
        if ref.get("type") != "bibr":
            continue

        ref_text = (ref.text or "").strip()
        if not ref_text:
            continue

        # Try to resolve character offset → from_chunk_id
        # Standard processFulltextDocument output rarely includes char-level offsets;
        # default to fallback_chunk_id in the common case.
        from_chunk_id = fallback_chunk_id
        start_attr = ref.get("start")
        if start_attr is not None:
            try:
                offset = int(start_attr)
                if 0 <= offset < total_len:
                    # Find the chunk whose span contains this offset
                    for i, chunk in enumerate(chunks_sorted):
                        chunk_start = cumulative_offsets[i]
                        chunk_end = chunk_start + len(chunk.text_norm or "")
                        if chunk_start <= offset < chunk_end:
                            from_chunk_id = chunk.chunk_id
                            break
            except (ValueError, TypeError):
                pass

        edge_id = generate_edge_id(from_chunk_id, ref_text, "cites", "grobid")
        edges.append(EdgeRecord(
            edge_id=edge_id,
            ckb_id=ckb_id,
            from_chunk_id=from_chunk_id,
            to_chunk_id=None,
            to_external_ref=ref_text,
            edge_type="cites",
            suggested=False,
            active=True,
            confidence=0.9,
            provenance="grobid",
            evidence_json=None,
            created_at=now,
        ))

    logger.debug("GROBID extractor: %d citation edges extracted", len(edges))
    return edges
