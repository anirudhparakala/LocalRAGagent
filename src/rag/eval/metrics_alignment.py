"""Answer/evidence alignment metrics (CP-S03).

Pure, deterministic helpers plus a lazily-loaded NLI scorer:

- ``lexical_support``      fraction of an answer's content tokens found in the cited chunk text.
- ``nli_support``          fraction of answer sentences entailed by the chunks they cite (NLI proxy).
- ``key_coverage``         fraction of expected-key statements covered by a text (token recall).
- ``answer_containment``   normalized expected answer contained in normalized answer.
- ``evidence_alignment``   convenience wrapper returning both support scores.

All thresholds are parameters; the harness passes them from ``config/eval_tiers.yaml``.
"""

import logging
import math
import re
import string
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

# Built-in English stoplist for content-token extraction.
STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "him",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "may", "might", "more", "most",
    "must", "my", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our",
    "out", "over", "own", "same", "shall", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "to",
    "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "would", "you", "your",
})

# Citation markers: "[D1.C2]" (pipeline format) and "[3]" (numeric).
CITATION_MARKER_RE = re.compile(r"\[(D\d+\.C\d+|\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ARTICLES = frozenset({"a", "an", "the"})


# ── Tokenization ─────────────────────────────────────────────────────────────

def strip_citation_markers(text: str) -> str:
    """Remove ``[D1.C1]`` / ``[3]`` markers and collapse whitespace."""
    cleaned = re.sub(r"\s+", " ", CITATION_MARKER_RE.sub(" ", text or "")).strip()
    return re.sub(r"\s+([.!?,;:])", r"\1", cleaned)   # no dangling space before punctuation


def content_tokens(text: str, min_token_len: int = 3) -> List[str]:
    """Lowercase alphanumeric tokens, in order, minus stopwords and short tokens.

    Citation markers are removed first. Purely numeric tokens are always kept
    (so "5" or "42" survive ``min_token_len``).
    """
    out: List[str] = []
    for tok in _TOKEN_RE.findall(strip_citation_markers(text).lower()):
        if tok in STOPWORDS:
            continue
        if tok.isdigit() or len(tok) >= min_token_len:
            out.append(tok)
    return out


def _union_token_set(texts: Iterable[str], min_token_len: int) -> set:
    union: set = set()
    for t in texts:
        union.update(content_tokens(t, min_token_len))
    return union


# ── Lexical support / key coverage / containment ─────────────────────────────

def lexical_support(answer: str, cited_texts: Sequence[str], min_token_len: int = 3) -> float:
    """Fraction of the answer's distinct content tokens present in the union of cited chunk tokens.

    Returns 0.0 for an empty answer (no content tokens) or when there are no cited texts.
    """
    answer_tokens = set(content_tokens(answer, min_token_len))
    if not answer_tokens or not [t for t in cited_texts if t]:
        return 0.0
    evidence = _union_token_set(cited_texts, min_token_len)
    return len(answer_tokens & evidence) / len(answer_tokens)


def key_coverage(
    expected_keys: Sequence[str],
    text: str,
    key_cover_threshold: float = 0.6,
    min_token_len: int = 3,
) -> float:
    """Fraction of expected-key statements whose content-token recall in ``text`` >= threshold.

    A key with no content tokens can never be covered (recall 0). Returns 0.0 when
    ``expected_keys`` is empty.
    """
    if not expected_keys:
        return 0.0
    text_tokens = set(content_tokens(text or "", min_token_len))
    covered = 0
    for key in expected_keys:
        key_tokens = set(content_tokens(key, min_token_len))
        if not key_tokens:
            continue
        recall = len(key_tokens & text_tokens) / len(key_tokens)
        if recall >= key_cover_threshold:
            covered += 1
    return covered / len(expected_keys)


def normalize_for_containment(text: str) -> str:
    """Lowercase, strip punctuation, drop articles (a/an/the), collapse whitespace."""
    text = (text or "").lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in text.split() if w not in _ARTICLES)


def answer_containment(answer: str, expected: str) -> float:
    """1.0 if the normalized expected answer is a substring of the normalized answer, else 0.0.

    Empty expected -> 1.0 (vacuous); empty answer with non-empty expected -> 0.0.
    """
    norm_expected = normalize_for_containment(expected)
    if norm_expected == "":
        return 1.0
    norm_answer = normalize_for_containment(answer)
    if norm_answer == "":
        return 0.0
    return 1.0 if norm_expected in norm_answer else 0.0


# ── Sentence splitting ───────────────────────────────────────────────────────

def sentences_with_citations(text: str, min_tokens: int = 4) -> List[Tuple[str, List[str]]]:
    """Split ``text`` into (clean_sentence, [citation_ids]) pairs.

    Split on ``(?<=[.!?])\\s+``. Citation markers are stripped from the sentence and
    returned as ids (``"D1.C1"`` or ``"3"``) in order of appearance. Sentences with
    fewer than ``min_tokens`` whitespace tokens (after stripping markers) are skipped.
    """
    out: List[Tuple[str, List[str]]] = []
    for raw in _SENTENCE_SPLIT_RE.split((text or "").strip()):
        raw = raw.strip()
        if not raw:
            continue
        cids = CITATION_MARKER_RE.findall(raw)
        clean = strip_citation_markers(raw)
        if len(clean.split()) < min_tokens:
            continue
        out.append((clean, cids))
    return out


def split_sentences(text: str, min_tokens: int = 4) -> List[str]:
    """Clean answer sentences (markers stripped, short sentences skipped)."""
    return [s for s, _ in sentences_with_citations(text, min_tokens)]


# ── NLI ──────────────────────────────────────────────────────────────────────

def _softmax(row: Sequence[float]) -> List[float]:
    m = max(row)
    exps = [math.exp(x - m) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def _normalize_rows(rows: Sequence[Sequence[float]]) -> List[List[float]]:
    """Return per-row probabilities; softmax only when rows are not already distributions."""
    out: List[List[float]] = []
    for row in rows:
        row = [float(x) for x in row]
        is_dist = all(0.0 <= x <= 1.0 for x in row) and abs(sum(row) - 1.0) < 1e-3
        out.append(row if is_dist else _softmax(row))
    return out


class NliScorer:
    """Lazily-loaded NLI entailment scorer (sentence-transformers CrossEncoder).

    ``entail_probs`` returns one entailment probability per (premise, hypothesis) pair,
    or ``None`` if the model cannot be loaded or run (a warning is logged once; the
    caller then reports ``nli_support = null``). A custom ``predict_fn`` (pairs ->
    rows of 3 logits/probs in [contradiction, entailment, neutral] order, or already
    entailment probabilities when ``predict_fn_returns_probs`` is set) can be injected
    for tests; it bypasses model loading.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        device: str = "cpu",
        batch_size: int = 16,
        entail_index: Optional[int] = None,
        predict_fn: Optional[Callable[[List[Tuple[str, str]]], Sequence[Sequence[float]]]] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._entail_index = entail_index
        self._predict_fn = predict_fn
        self._model = None
        self.failed = False

    def _load(self) -> bool:
        if self._predict_fn is not None:
            return True
        if self.failed:
            return False
        if self._model is not None:
            return True
        try:
            from sentence_transformers import CrossEncoder  # lazy: heavy import

            self._model = CrossEncoder(self.model_name, device=self.device)
            if self._entail_index is None:
                self._entail_index = self._find_entail_index(self._model)
            return True
        except Exception as exc:  # recovery path defined by spec: nli_support -> null
            self.failed = True
            log.warning("NLI model %s failed to load (%s); nli_support will be null", self.model_name, exc)
            return False

    @staticmethod
    def _find_entail_index(model) -> int:
        try:
            id2label = model.model.config.id2label
            for idx, label in id2label.items():
                if "entail" in str(label).lower():
                    return int(idx)
        except Exception:
            pass
        return 1  # cross-encoder/nli-* label order: contradiction, entailment, neutral

    def entail_probs(self, pairs: List[Tuple[str, str]]) -> Optional[List[float]]:
        """Entailment probability per (premise, hypothesis) pair; None on model failure."""
        if not pairs:
            return []
        if not self._load():
            return None
        idx = 1 if self._entail_index is None else self._entail_index
        try:
            if self._predict_fn is not None:
                raw = self._predict_fn(pairs)
            else:
                raw = self._model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            rows = _normalize_rows([list(r) for r in raw])
            return [r[idx] for r in rows]
        except Exception as exc:
            self.failed = True
            log.warning("NLI scoring failed (%s); nli_support will be null", exc)
            return None


def nli_support(
    answer: str,
    citation_texts: Mapping[str, str],
    scorer: Optional[NliScorer],
    entail_threshold: float = 0.5,
    min_sentence_tokens: int = 4,
    max_premise_chars: int = 4000,
) -> Optional[float]:
    """Fraction of answer sentences entailed by the chunks they cite.

    ``citation_texts`` maps citation id (``"D1.C1"``) -> chunk text. For each sentence the
    premise is the text of the chunks cited in that sentence (only ids known in
    ``citation_texts``); if the sentence cites none, all cited chunks are used.
    Returns 0.0 when the answer has no scorable sentences or no cited texts; returns
    ``None`` when ``scorer`` is None or the NLI model is unavailable.
    """
    cited_all = [t for t in citation_texts.values() if t]
    sentences = sentences_with_citations(answer, min_sentence_tokens)
    if not sentences or not cited_all:
        return 0.0
    if scorer is None:
        return None

    pairs: List[Tuple[str, str]] = []
    for sent, cids in sentences:
        local = [citation_texts[c] for c in cids if citation_texts.get(c)]
        premise = " ".join(local if local else cited_all)[:max_premise_chars]
        pairs.append((premise, sent))

    probs = scorer.entail_probs(pairs)
    if probs is None:
        return None
    entailed = sum(1 for p in probs if p >= entail_threshold)
    return entailed / len(sentences)


def evidence_alignment(
    answer: str,
    citation_texts: Mapping[str, str],
    scorer: Optional[NliScorer] = None,
    min_token_len: int = 3,
    entail_threshold: float = 0.5,
    min_sentence_tokens: int = 4,
    max_premise_chars: int = 4000,
) -> Dict[str, Optional[float]]:
    """Return {"lexical_support": float, "nli_support": float | None}.

    Answers without any cited chunk text score 0.0 on both metrics (even if the NLI
    model is unavailable).
    """
    cited = [t for t in citation_texts.values() if t]
    if not (answer or "").strip() or not cited:
        return {"lexical_support": 0.0, "nli_support": 0.0}
    return {
        "lexical_support": lexical_support(answer, cited, min_token_len),
        "nli_support": nli_support(
            answer, citation_texts, scorer, entail_threshold, min_sentence_tokens, max_premise_chars
        ),
    }
