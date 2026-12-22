"""spaCy NER entity extraction for the entity graph (CP-S02).

Entities are not edges: they are stored in the entity / chunk_entity tables
(see db/ops_entity.py) and used at query time by graph_expander to link chunks
that mention the same entity.

Public API:
  load_entity_config(rag_config=None) -> dict
  normalize_entity(text, stoplist=()) -> str   ("" means: drop this entity)
  extract_entities(texts, batch_size, n_process, max_chars, ...) -> list[list[(norm, label, count)]]
  extract_and_store_entities(conn, chunks, entity_cfg=None) -> int   (ingest hook helper)
"""

import logging
import re
import unicodedata
from collections import Counter
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# Defaults mirror config/rag_config.yaml retrieval_profiles_v1.graph_expansion.entity
_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "model": "en_core_web_sm",
    "labels": ["PERSON", "ORG", "GPE", "LAW", "NORP", "PRODUCT", "EVENT"],
    "stoplist": [],
    "batch_size": 256,
    "n_process": 1,
    "max_chars": 4000,
}

_DISABLE = ["tagger", "parser", "lemmatizer", "attribute_ruler"]

_MIN_LEN = 3
_WS_RE = re.compile(r"\s+")
_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")

# Lazy singleton: model name -> loaded spaCy pipeline
_NLP_CACHE: Dict[str, Any] = {}


def load_entity_config(rag_config=None) -> Dict[str, Any]:
    """Return graph_expansion.entity config merged over defaults.

    Args:
        rag_config: RAGConfig instance; None loads config/rag_config.yaml.
    """
    if rag_config is None:
        from rag.config import load_rag_config

        rag_config = load_rag_config()
    cfg = dict(_DEFAULTS)
    cfg.update(rag_config.graph_expansion.get("entity", {}) or {})
    return cfg


def _get_nlp(model_name: str):
    """Lazily load and cache the spaCy pipeline (NER only). Raises on failure."""
    nlp = _NLP_CACHE.get(model_name)
    if nlp is None:
        import spacy

        nlp = spacy.load(model_name, disable=_DISABLE)
        _NLP_CACHE[model_name] = nlp
    return nlp


def normalize_entity(text: str, stoplist: Collection[str] = ()) -> str:
    """Normalize an entity surface form.

    Steps: NFKC, casefold, collapse whitespace, strip leading/trailing
    whitespace and punctuation, strip a leading "the ".

    Returns "" (meaning: drop the entity) if the result is shorter than 3
    characters, contains no letter (purely digits/punctuation), or is in
    `stoplist` (compared lowercase).
    """
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = _WS_RE.sub(" ", s).strip()
    s = _EDGE_PUNCT_RE.sub("", s)
    if s.startswith("the "):
        s = _EDGE_PUNCT_RE.sub("", s[4:])
    if len(s) < _MIN_LEN:
        return ""
    if not any(ch.isalpha() for ch in s):
        return ""
    if stoplist and s in {w.lower() for w in stoplist}:
        return ""
    return s


def extract_entities(
    texts: Sequence[str],
    batch_size: int = 256,
    n_process: int = 1,
    max_chars: int = 4000,
    labels: Optional[Collection[str]] = None,
    stoplist: Optional[Collection[str]] = None,
    model_name: Optional[str] = None,
) -> List[List[Tuple[str, str, int]]]:
    """Extract NER entities from each text.

    Args:
        texts: Input texts. Each is truncated to `max_chars`.
        batch_size: spaCy pipe batch size.
        n_process: spaCy worker processes. If >1 fails to start, falls back to 1.
        max_chars: Max characters per text passed to spaCy.
        labels: Allowed NER labels; None = config entity.labels.
        stoplist: Normalized strings to drop; None = config entity.stoplist.
        model_name: spaCy model; None = config entity.model.

    Returns:
        One list per input text (same order): sorted by (label, norm) of
        (norm, label, mention_count). Mentions of different surface forms that
        normalize identically are merged.
    """
    if labels is None or stoplist is None or model_name is None:
        cfg = load_entity_config()
        labels = cfg["labels"] if labels is None else labels
        stoplist = cfg["stoplist"] if stoplist is None else stoplist
        model_name = cfg["model"] if model_name is None else model_name
    if not texts:
        return []

    label_set = set(labels)
    stop = {w.lower() for w in stoplist}
    nlp = _get_nlp(model_name)
    truncated = [(t or "")[:max_chars] for t in texts]

    # Spawning workers costs a model load each; not worth it for tiny inputs.
    procs = n_process if (n_process > 1 and len(truncated) >= 2 * batch_size) else 1
    if procs > 1:
        try:
            docs = list(nlp.pipe(truncated, batch_size=batch_size, n_process=procs))
        except Exception as exc:
            logger.warning(
                "extract_entities: n_process=%d failed (%s); falling back to n_process=1",
                procs, exc,
            )
            docs = list(nlp.pipe(truncated, batch_size=batch_size, n_process=1))
    else:
        docs = list(nlp.pipe(truncated, batch_size=batch_size, n_process=1))

    results: List[List[Tuple[str, str, int]]] = []
    for doc in docs:
        counts: Counter = Counter()
        for ent in doc.ents:
            if ent.label_ not in label_set:
                continue
            norm = normalize_entity(ent.text, stop)
            if norm:
                counts[(ent.label_, norm)] += 1
        results.append(
            [(norm, label, n) for (label, norm), n in sorted(counts.items())]
        )
    return results


def extract_and_store_entities(conn, chunks, entity_cfg: Optional[Dict[str, Any]] = None) -> int:
    """Extract entities for chunks and store them (ingest hook helper).

    Writes entity / chunk_entity rows and recomputes df for the touched
    entities, committing once. Raises on failure; the caller (graph_builder)
    catches, logs a warning and continues.

    Args:
        conn: SQLite connection to the CKB database.
        chunks: ChunkRecord-like objects (chunk_id, ckb_id, text_norm).
        entity_cfg: graph_expansion.entity dict; None loads from rag_config.yaml.

    Returns:
        Number of chunk_entity rows written (0 if disabled/no chunks).
    """
    from rag.db.ops_entity import insert_chunk_entities, recompute_df
    from rag.db.schema import ensure_entity_tables
    from rag.models.ids import generate_entity_id

    cfg = dict(_DEFAULTS)
    cfg.update(entity_cfg if entity_cfg is not None else load_entity_config())
    if not cfg.get("enabled"):
        return 0
    targets = [c for c in chunks if (c.text_norm or "").strip()]
    if not targets:
        return 0

    per_chunk = extract_entities(
        [c.text_norm for c in targets],
        batch_size=cfg["batch_size"],
        n_process=1,
        max_chars=cfg["max_chars"],
        labels=cfg["labels"],
        stoplist=cfg["stoplist"],
        model_name=cfg["model"],
    )
    ckb_id = targets[0].ckb_id
    pairs = [(c.chunk_id, ents) for c, ents in zip(targets, per_chunk)]

    ensure_entity_tables(conn)
    n_rows = insert_chunk_entities(conn, ckb_id, pairs)
    touched = {generate_entity_id(ckb_id, n, l) for _, ents in pairs for (n, l, _) in ents}
    recompute_df(conn, ckb_id, sorted(touched))
    conn.commit()
    return n_rows
