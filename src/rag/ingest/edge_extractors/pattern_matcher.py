"""Pattern-based edge extraction: definition patterns + DOI/arXiv references.

Extracts:
  - Definition edges ("X means Y", "X shall mean Y") → edge_type="defines"
  - DOI/arXiv reference edges → edge_type="references"

This module is the single source of truth for DOI/arXiv normalization.
graph_builder.py imports normalize_doi_arxiv (and the detection regexes) from here.
"""

import logging
import re
from datetime import datetime, timezone
from typing import List

from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import generate_edge_id

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Detection regexes (module-level constants — imported by graph_builder.py)
# ---------------------------------------------------------------------------

# DOI: https://doi.org/10.NNNN/..., doi:10.NNNN/..., or bare 10.NNNN/...
# Captures the full matched string (including prefix); normalize_doi_arxiv strips it.
_DOI_RE = re.compile(
    r"(?:https?://doi\.org/|doi:)10\.\d{4,9}/[^\s,\"'<>)\]]+"
    r"|"
    r"(?<!\w)10\.\d{4,9}/[^\s,\"'<>)\]]+",
    re.IGNORECASE,
)

# arXiv: arXiv:XXXX.XXXXX with optional version suffix (vN)
_ARXIV_RE = re.compile(
    r"(?i:arxiv):\d{4}\.\d{4,5}(?:v\d+)?",
)

# Definition patterns:
#   "Term" means ...  /  "Term" shall mean ...
#   «Term» means ...  (curly/angle quote variants)
# Group 1: quoted term  |  Group 2: unquoted capitalized term
_DEFINES_RE = re.compile(
    # quoted form: "Term" / \u201cTerm\u201d / \u2018Term\u2019
    r'["\u201c\u2018]([^"\u201c\u201d\u2018\u2019\n]{1,120})["\u201d\u2019]\s+(?:shall\s+)?means?\b'
    r"|"
    # unquoted capitalized form: ForceM ajeure means ...
    r"\b([A-Z][a-zA-Z\s\-]{2,80}?)\s+(?:shall\s+)?means?\b",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Public API: normalize_doi_arxiv — single source of truth
# ---------------------------------------------------------------------------

def normalize_doi_arxiv(raw: str) -> str:
    """Normalize a DOI or arXiv reference to canonical bare form.

    DOI normalization:
      - Strip 'https://doi.org/' or 'doi:' prefix.
      - Return bare DOI string (e.g. '10.1234/example').
      - Strip trailing punctuation (period, comma, semicolon, colon, parenthesis).

    arXiv normalization:
      - Canonical form: 'arXiv:XXXX.XXXXX' (capital A, lowercase rxiv).
      - Strip any trailing version suffix (v1, v2, …).

    Args:
        raw: Raw DOI or arXiv string (may include URL prefix or version suffix).

    Returns:
        Normalized string. Returns raw unchanged if pattern not recognised.
    """
    raw = raw.strip()

    # arXiv: any case variant
    m = re.match(r"(?i:arxiv):(\d{4}\.\d{4,5})(?:v\d+)?$", raw)
    if m:
        return f"arXiv:{m.group(1)}"

    # DOI URL form: https://doi.org/10....
    m = re.match(r"https?://doi\.org/(10\..+)", raw, re.IGNORECASE)
    if m:
        return m.group(1).split("?")[0].split("#")[0].rstrip(".,;:()")

    # DOI with explicit prefix: doi:10....
    m = re.match(r"doi:(10\..+)", raw, re.IGNORECASE)
    if m:
        return m.group(1).split("?")[0].split("#")[0].rstrip(".,;:()")

    # Bare DOI: starts with 10.NNNN/
    if re.match(r"^10\.\d{4,9}/", raw):
        return raw.split("?")[0].split("#")[0].rstrip(".,;:()")

    return raw


# ---------------------------------------------------------------------------
# Public API: extract_pattern_edges
# ---------------------------------------------------------------------------

def extract_pattern_edges(chunks: List[ChunkRecord], config) -> List[EdgeRecord]:
    """Extract definition and DOI/arXiv reference edges from chunk text.

    Definition patterns ("X means", "X shall mean"):
      → edge_type="defines", confidence=0.95, to_external_ref=defined term

    DOI/arXiv references:
      → edge_type="references", confidence=0.95, to_external_ref=normalized ref

    All edges: provenance="pattern_matcher", to_chunk_id=None.
    Chunk resolution is deferred to CP-20.

    Args:
        chunks: List of ChunkRecord to scan.
        config: CKBConfig (accepted for future extensibility; no fields read in CP-12).

    Returns:
        List of EdgeRecord (may contain duplicates across chunks; dedup is in ops_edge).
    """
    edges: List[EdgeRecord] = []
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    for chunk in chunks:
        text = chunk.text_norm or ""

        # --- Definition edges ---
        for match in _DEFINES_RE.finditer(text):
            # Group 1 = quoted term, Group 2 = unquoted term
            term = (match.group(1) or match.group(2) or "").strip()
            # Strip any surrounding quote chars left by regex edge cases
            term = term.strip('"\u201c\u201d\u2018\u2019')
            if not term:
                continue
            edge_id = generate_edge_id(
                chunk.chunk_id, term, "defines", "pattern_matcher"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=chunk.ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=term,
                edge_type="defines",
                suggested=False,
                active=True,
                confidence=0.95,
                provenance="pattern_matcher",
                evidence_json=None,
                created_at=now,
            ))

        # --- DOI reference edges ---
        for match in _DOI_RE.finditer(text):
            normalized = normalize_doi_arxiv(match.group(0))
            if not normalized:
                continue
            edge_id = generate_edge_id(
                chunk.chunk_id, normalized, "references", "pattern_matcher"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=chunk.ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=normalized,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=0.95,
                provenance="pattern_matcher",
                evidence_json=None,
                created_at=now,
            ))

        # --- arXiv reference edges ---
        for match in _ARXIV_RE.finditer(text):
            normalized = normalize_doi_arxiv(match.group(0))
            if not normalized:
                continue
            edge_id = generate_edge_id(
                chunk.chunk_id, normalized, "references", "pattern_matcher"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=chunk.ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=normalized,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=0.95,
                provenance="pattern_matcher",
                evidence_json=None,
                created_at=now,
            ))

    return edges
