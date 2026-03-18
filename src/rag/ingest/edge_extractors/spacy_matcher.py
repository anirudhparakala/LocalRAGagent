"""spaCy Matcher-based edge extraction for structural document references.

Extracts cross-references like "Section 3.2", "Appendix A", "Figure 4",
"Chapter IV" from chunk text using spaCy token patterns.

edge_type="references", provenance="spacy_matcher", confidence=0.9
to_chunk_id=None always — chunk resolution is deferred to CP-20.
to_external_ref is always set to the matched reference string.

Graceful degradation: if spaCy or en_core_web_sm is unavailable, logs a
warning and returns [] without raising.
"""

import logging
from datetime import datetime, timezone
from typing import List

from rag.models.chunk import ChunkRecord
from rag.models.edge import EdgeRecord
from rag.models.ids import generate_edge_id

logger = logging.getLogger(__name__)

# Attempt to load spaCy once at module level so the import cost is paid once.
# If unavailable the module still loads; extract_spacy_edges() degrades.
try:
    import spacy
    from spacy.matcher import Matcher as SpacyMatcher

    _nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    _SPACY_AVAILABLE = True
except Exception as _spacy_exc:  # ImportError or OSError for missing model
    logger.warning(
        "spaCy / en_core_web_sm unavailable — spaCy edge extraction disabled: %s",
        _spacy_exc,
    )
    _nlp = None
    SpacyMatcher = None  # type: ignore[misc,assignment]
    _SPACY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Token patterns for structural references
# ---------------------------------------------------------------------------
# Each entry: (pattern_name, list_of_token_dicts)
# The matched span text becomes to_external_ref (e.g. "Section 3.2").

_PATTERNS = [
    # Section 3, Section 3.2, Sec. 1.1
    ("SECTION_REF", [
        {"LOWER": {"IN": ["section", "sec", "sec."]}},
        {"LIKE_NUM": True},
    ]),
    # Appendix A, Appendix B2
    ("APPENDIX_REF", [
        {"LOWER": "appendix"},
        {"IS_ASCII": True, "IS_ALPHA": True, "LENGTH": {"<=": 4}},
    ]),
    ("APPENDIX_REF_NUM", [
        {"LOWER": "appendix"},
        {"LIKE_NUM": True},
    ]),
    # Figure 4, Fig. 4, Figures 1–3
    ("FIGURE_REF", [
        {"LOWER": {"IN": ["figure", "fig", "fig.", "figures"]}},
        {"LIKE_NUM": True},
    ]),
    # Chapter 3, Chapter IV, Ch. 2
    ("CHAPTER_REF_NUM", [
        {"LOWER": {"IN": ["chapter", "ch", "ch."]}},
        {"LIKE_NUM": True},
    ]),
    ("CHAPTER_REF_ALPHA", [
        {"LOWER": {"IN": ["chapter", "ch", "ch."]}},
        {"IS_ALPHA": True, "LENGTH": {"<=": 6}},
    ]),
    # Table 1, Table A.2
    ("TABLE_REF", [
        {"LOWER": {"IN": ["table", "tbl", "tbl."]}},
        {"LIKE_NUM": True},
    ]),
]


def _build_matcher() -> "SpacyMatcher":  # type: ignore[return]
    """Build and return a spaCy Matcher with all structural reference patterns."""
    matcher = SpacyMatcher(_nlp.vocab)
    for name, pattern in _PATTERNS:
        matcher.add(name, [pattern])
    return matcher


# Build matcher eagerly if spaCy is available so repeated calls share the instance.
_matcher = _build_matcher() if _SPACY_AVAILABLE else None


def extract_spacy_edges(chunks: List[ChunkRecord], config) -> List[EdgeRecord]:
    """Extract structural cross-reference edges using spaCy token patterns.

    Patterns matched: Section N, Appendix X, Figure N, Chapter N/X, Table N.
    For every match: edge_type="references", provenance="spacy_matcher",
    confidence=0.9, to_chunk_id=None, to_external_ref=<matched span text>.

    Graceful degradation: returns [] if spaCy or en_core_web_sm unavailable.

    Args:
        chunks: List of ChunkRecord to scan.
        config: CKBConfig (accepted for future extensibility; no fields read in CP-12).

    Returns:
        List of EdgeRecord.
    """
    if not _SPACY_AVAILABLE or _nlp is None or _matcher is None:
        logger.warning(
            "extract_spacy_edges: spaCy unavailable, returning empty edge list."
        )
        return []

    edges: List[EdgeRecord] = []
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

    for chunk in chunks:
        text = chunk.text_norm or ""
        if not text.strip():
            continue

        doc = _nlp(text)
        matches = _matcher(doc)

        for _match_id, start, end in matches:
            span = doc[start:end]
            ref_text = span.text.strip()
            if not ref_text:
                continue

            edge_id = generate_edge_id(
                chunk.chunk_id, ref_text, "references", "spacy_matcher"
            )
            edges.append(EdgeRecord(
                edge_id=edge_id,
                ckb_id=chunk.ckb_id,
                from_chunk_id=chunk.chunk_id,
                to_chunk_id=None,
                to_external_ref=ref_text,
                edge_type="references",
                suggested=False,
                active=True,
                confidence=0.9,
                provenance="spacy_matcher",
                evidence_json=None,
                created_at=now,
            ))

    return edges
