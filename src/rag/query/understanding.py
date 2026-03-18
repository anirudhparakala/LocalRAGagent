"""Query understanding — full implementation (CP-16).

Per CP-16, PHASE2_RAG_BUILD_SPEC.md Step 2.

Implements:
  - Rule-based intent classification (7 intents, priority order)
  - spaCy NER extraction with graceful fallback
  - Heuristic coreference resolution (pronouns + ellipsis phrases)
  - Time hint extraction (regex-based)
  - Term expansion from session entity_registry aliases
  - Prompt-injection detection delegated to injection.detect_injection()
  - boost_doc_ids from session.last_turn_anchors
"""

import logging
import re
from typing import List, Optional

from ..models.schemas import (
    EntityMatch,
    InjectionResult,
    QueryUnderstandingResult,
    SessionState,
    TimeHints,
)
from .injection import detect_injection

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# spaCy lazy-load cache
# ---------------------------------------------------------------------------

_nlp = None
_nlp_available: Optional[bool] = None  # None = not yet checked


def _get_nlp():
    """Return the spaCy nlp object, or None if unavailable."""
    global _nlp, _nlp_available
    if _nlp_available is False:
        return None
    if _nlp is not None:
        return _nlp
    try:
        import spacy  # noqa: PLC0415
        _nlp = spacy.load("en_core_web_sm")
        _nlp_available = True
        return _nlp
    except Exception:
        log.warning("spaCy model en_core_web_sm not available; NER disabled")
        _nlp_available = False
        return None


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

_INTENT_RULES = [
    # (intent, list_of_trigger_strings_or_patterns)
    # Priority order: verification → evidence → comparison → timeline → explanation → lookup → other
    ("verification", [
        "verify that", "is it true", "is it true that", "confirm that",
        "fact check", "check if",
    ]),
    # verification: regex patterns (is .* correct / is .* accurate)
    ("evidence", [
        "find evidence", "evidence that", "evidence for", "support for",
        "prove that", "examples of", "show that",
    ]),
    ("comparison", [
        "compare", "difference between", "versus", " vs ", "vs.",
        "similarities between", "better than", "which is better", "contrast",
    ]),
    ("timeline", [
        "when did", "when was", "when were", "history of", "timeline",
        "order of events", "sequence of", "chronolog",
    ]),
    ("explanation", [
        "explain", "how does", "how do", "how did",
        "why does", "why is", "why was", "why did",
        "describe how", "how works", "how it works",
    ]),
    ("lookup", [
        "what is", "what are", "what was", "who is", "who was",
        "define", "definition of", "meaning of",
    ]),
]

_VERIFICATION_REGEX = re.compile(r"is .+ correct|is .+ accurate")


def _classify_intent(query: str) -> str:
    """Classify intent using rule-based substring matching.

    Priority order (first match wins):
    verification → evidence → comparison → timeline → explanation → lookup → other

    ` vs ` requires surrounding spaces; all other triggers are plain substrings.
    """
    q = query.lower()

    for intent, triggers in _INTENT_RULES:
        for t in triggers:
            if t in q:
                return intent
        # Extra regex check for verification
        if intent == "verification" and _VERIFICATION_REGEX.search(q):
            return "verification"

    # lookup fallback: query ends with "?"
    if q.strip().endswith("?"):
        return "lookup"

    return "other"


# ---------------------------------------------------------------------------
# NER extraction
# ---------------------------------------------------------------------------

def _extract_entities(text: str) -> List[EntityMatch]:
    """Extract named entities using spaCy.  Returns [] on any failure."""
    nlp = _get_nlp()
    if nlp is None:
        return []
    try:
        doc = nlp(text)
        return [
            EntityMatch(
                canonical=ent.text.lower().strip(),
                aliases=[],
                span=ent.text,
                label=ent.label_,
            )
            for ent in doc.ents
        ]
    except Exception:
        log.warning("spaCy NER failed; returning empty entity list")
        return []


# ---------------------------------------------------------------------------
# Coreference / ellipsis detection
# ---------------------------------------------------------------------------

_PRONOUNS = ["it", "they", "this", "that", "he", "she", "them", "these", "those"]
_ELLIPSIS_PHRASES = ["tell me more", "elaborate", "go on"]


def _detect_coref_token(text: str):
    """Return the first pronoun or ellipsis phrase found in text, or None.

    Scan order: pronouns first (word-boundary match, in list order),
    then ellipsis phrases (substring match, in list order).
    Returns (token_str, is_pronoun) or None.
    """
    q_lower = text.lower()
    for pronoun in _PRONOUNS:
        if re.search(r"\b" + re.escape(pronoun) + r"\b", q_lower):
            return pronoun, True
    for phrase in _ELLIPSIS_PHRASES:
        if phrase in q_lower:
            return phrase, False
    return None


def _build_standalone_query(raw_text: str, token: str, is_pronoun: bool, topic_phrase: str) -> str:
    """Substitute the first occurrence of token with topic_phrase."""
    if is_pronoun:
        return re.sub(
            r"\b" + re.escape(token) + r"\b",
            lambda m: topic_phrase,
            raw_text,
            count=1,
            flags=re.IGNORECASE,
        )
    # Ellipsis phrase: find case-insensitive position, replace substring
    idx = raw_text.lower().find(token)
    if idx >= 0:
        return raw_text[:idx] + topic_phrase + raw_text[idx + len(token):]
    return raw_text


# ---------------------------------------------------------------------------
# Time hint extraction
# ---------------------------------------------------------------------------

_ISO_DATE_RE = re.compile(r"\b((?:19|20)\d{2}-\d{2}-\d{2})\b")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_BEFORE_RE = re.compile(r"\bbefore\s+((?:19|20)\d{2}(?:-\d{2}-\d{2})?)\b")
_AFTER_RE = re.compile(r"\bafter\s+((?:19|20)\d{2}(?:-\d{2}-\d{2})?)\b")
_AROUND_RE = re.compile(r"\b(?:around|about)\s+((?:19|20)\d{2}(?:-\d{2}-\d{2})?)\b")


def _extract_time_hints(text: str) -> TimeHints:
    """Extract temporal hints from standalone_query.

    Applied to the original text (digits are unaffected by case).
    """
    before_m = _BEFORE_RE.search(text)
    before = before_m.group(1) if before_m else None

    after_m = _AFTER_RE.search(text)
    after = after_m.group(1) if after_m else None

    around_m = _AROUND_RE.search(text)
    around = around_m.group(1) if around_m else None

    # Collect all ISO date match spans so we can exclude their years
    iso_matches = list(_ISO_DATE_RE.finditer(text))
    iso_spans = [(m.start(), m.end()) for m in iso_matches]
    iso_dates = [m.group(1) for m in iso_matches]

    # Collect standalone years — exclude those that fall inside an ISO date span
    standalone_years = [
        m.group(1)
        for m in _YEAR_RE.finditer(text)
        if not any(iso_s <= m.start() < iso_e for (iso_s, iso_e) in iso_spans)
    ]

    # Build explicit_dates: ISO dates first, then standalone years, deduplicated
    seen = set()
    explicit_dates: List[str] = []
    for d in iso_dates + standalone_years:
        if d not in seen:
            explicit_dates.append(d)
            seen.add(d)

    return TimeHints(before=before, after=after, around=around, explicit_dates=explicit_dates)


# ---------------------------------------------------------------------------
# Term expansion
# ---------------------------------------------------------------------------

def _expand_terms(entities: List[EntityMatch], session: SessionState) -> List[str]:
    """For each EntityMatch, look up aliases in session.entity_registry."""
    expanded: List[str] = []
    for em in entities:
        for entry in session.entity_registry:
            if entry.canonical.lower() == em.canonical.lower():
                expanded.extend(entry.aliases)
    return expanded


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def understand_query(raw_text: str, session: SessionState) -> QueryUnderstandingResult:
    """Understand user query — full CP-16 implementation.

    Steps (all non-LLM, deterministic):
    1. Prompt-injection detection → grounding_mode
    2. Coreference / ellipsis detection → needs_resolution, resolution_method
    3. Standalone query construction (topic substitution when resolvable)
    4. Intent classification
    5. NER extraction (spaCy, graceful fallback)
    6. Time hint extraction
    7. Term expansion from entity_registry aliases
    8. boost_doc_ids from session.last_turn_anchors

    Args:
        raw_text: User's raw query text.
        session: SessionState (topic_stack, entity_registry, last_turn_anchors).

    Returns:
        QueryUnderstandingResult
    """
    # --- Step 1: Injection detection ---
    injection: InjectionResult = detect_injection(raw_text)

    # --- Steps 2a/2/3: "point k" mapping, coreference, standalone query ---
    # Step 2a: "point k" / "item k" mapping via last_outline (CP-19)
    # Run before pronoun/ellipsis check. If resolved, skip coref entirely.
    _outline = session.last_turn_anchors.last_outline  # Optional[Dict[str, Any]]
    _point_match = re.search(r"\b(?:point|item)\s+(\d+)\b", raw_text, re.IGNORECASE)
    _point_k_resolved = False

    if _point_match and _outline is not None:
        _k = int(_point_match.group(1))  # 1-based from user
        _units = _outline.get("units", [])
        if 1 <= _k <= len(_units):
            _snippet = _units[_k - 1].get("text_snippet", "")
            standalone_query = re.sub(
                r"\b(?:point|item)\s+\d+\b",
                _snippet,
                raw_text,
                count=1,
                flags=re.IGNORECASE,
            )
            resolution_method = "probe"
            needs_resolution = True
            _point_k_resolved = True
        # else: k out of range — fall through to coref logic

    if not _point_k_resolved:
        # Step 2: coref / ellipsis detection
        coref = _detect_coref_token(raw_text)
        if coref is not None and session.topic_stack:
            token, is_pronoun = coref
            topic_phrase = session.topic_stack[-1].topic_phrase
            standalone_query = _build_standalone_query(raw_text, token, is_pronoun, topic_phrase)
            resolution_method = "probe"
            needs_resolution = True
        elif coref is not None:
            standalone_query = raw_text
            resolution_method = "clarify"
            needs_resolution = True
        else:
            standalone_query = raw_text
            resolution_method = "direct"
            needs_resolution = False

    # --- Step 4: Intent classification ---
    intent_label = _classify_intent(standalone_query)

    # --- Step 5: NER extraction ---
    entities = _extract_entities(standalone_query)

    # --- Step 6: Time hints ---
    time_hints = _extract_time_hints(standalone_query)

    # --- Step 7: Term expansion ---
    expanded_terms = _expand_terms(entities, session)

    # --- Step 8: boost_doc_ids from last turn ---
    boost_doc_ids = list(session.last_turn_anchors.last_cited_doc_ids)

    return QueryUnderstandingResult(
        standalone_query=standalone_query,
        intent_label=intent_label,
        entities=entities,
        time_hints=time_hints,
        grounding_mode=injection.grounding_mode,
        resolution_method=resolution_method,
        needs_resolution=needs_resolution,
        needs_decomposition=False,
        subquestion_estimate=0,
        expanded_terms=expanded_terms,
        boost_doc_ids=boost_doc_ids,
        ambiguity_candidates=None,
    )
