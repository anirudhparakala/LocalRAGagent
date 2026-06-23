"""BM25 index using rank_bm25.

Per CP-05, ADR-0004 D2, D3.
"""

import sqlite3
import json
import pickle
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi

# P1Q-04: English stopword set (127 tokens, NLTK-derived, hardcoded — no NLTK import)
_STOPWORDS: frozenset = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn",
})


# Suffix-stripping rules for lightweight stemming (no external deps).
# Applied longest-suffix-first; stem must be >= _STEM_MIN chars after stripping.
# Covers the highest-value English morphological variants for technical/academic text.
_STEM_RULES: tuple = (
    ("ation", ""),   # documentation→document, information→inform
    ("ings",  ""),   # embeddings→embed, rankings→rank
    ("ness",  ""),   # robustness→robust, correctness→correct
    ("ing",   ""),   # indexing→index, retrieving→retriev
    ("ers",   ""),   # researchers→research
    ("ed",    ""),   # indexed→index, retrieved→retriev
    ("es",    ""),   # searches→search
    ("s",     ""),   # chunks→chunk, documents→document
)
_STEM_MIN: int = 4  # never reduce a stem below this many characters


def _stem(word: str) -> str:
    """Strip the first matching suffix from word.

    Single-pass, longest-suffix-first. Returns word unchanged if no rule
    fires or if stripping would produce a stem shorter than _STEM_MIN.
    """
    for suffix, replacement in _STEM_RULES:
        if word.endswith(suffix):
            stem = word[: -len(suffix)] + replacement
            if len(stem) >= _STEM_MIN:
                return stem
    return word


class BM25BuildError(Exception):
    """Raised when BM25 build fails."""
    pass


class BM25Store:
    """BM25 index for lexical retrieval.

    Per ADR-0004:
    - D2: Full CKB rebuild per ingest run, all active non-dup non-boilerplate chunks
    - D3: Absolute base_dir parameter (resolved at config load time)
    """

    def __init__(
        self,
        ckb_id: str,
        config: dict,
        base_dir: Path,
    ):
        """Initialize BM25Store.

        Args:
            ckb_id: CKB identifier
            config: CKBConfig.runtime dict
            base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)
        """
        self.ckb_id = ckb_id
        self.config = config
        self.base_dir = base_dir

        # BM25 storage path
        self.index_dir = base_dir / ckb_id / "indexes" / "bm25"
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.index_dir / "bm25_index.bin"
        self.docmap_path = self.index_dir / "bm25_docmap.json"

        # BM25 parameters from config
        self.k1 = config.get("bm25", {}).get("k1", 1.5)
        self.b = config.get("bm25", {}).get("b", 0.75)

        # Runtime state
        self.bm25 = None
        self.docmap = None  # List[str] where index = BM25 corpus index, value = chunk_id

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25.

        Pipeline: lowercase → split → stopword filter → optional stemming.
        Stemming uses a pure-Python suffix-stripping pass (no external deps).
        Both stopword filtering and stemming are config-controlled.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        bm25_cfg = self.config.get("bm25", {})
        tokens = text.lower().split()
        if bm25_cfg.get("stopword_filter", True):
            tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
        if bm25_cfg.get("stemming_enabled", True):
            tokens = [_stem(t) for t in tokens]
        return tokens

    def build(self, conn: sqlite3.Connection) -> None:
        """Build BM25 index over all active non-dup non-boilerplate chunks.

        Full CKB rebuild. Queries SQLite, ordered by chunk_id for determinism.

        Per ADR-0004 D2:
        - Queries ALL active, non-duplicate, non-boilerplate chunks
        - Ordered by chunk_id for deterministic index
        - Tokenizes text_norm (whitespace + lowercase)
        - Creates docmap: JSON list where index = corpus index, value = chunk_id

        Args:
            conn: SQLite connection

        Raises:
            BM25BuildError: On build failure
        """
        try:
            cursor = conn.cursor()

            # Query all active, non-dup, non-boilerplate chunks
            # Ordered by chunk_id for determinism
            cursor.execute("""
                SELECT chunk_id, text_norm, text_norm_path
                FROM chunk
                WHERE active = 1
                  AND (duplicate_of_chunk_id IS NULL OR duplicate_of_chunk_id = '')
                  AND (boilerplate_flag = 0 OR boilerplate_flag IS NULL)
                ORDER BY chunk_id
            """)

            rows = cursor.fetchall()

            if not rows:
                raise BM25BuildError("No chunks to index")

            # Build corpus and docmap
            corpus = []
            docmap = []

            for chunk_id, text_norm, text_norm_path in rows:
                # Handle file-path storage fallback
                if text_norm is None and text_norm_path:
                    text_norm_path_obj = Path(text_norm_path)
                    if text_norm_path_obj.exists():
                        text_norm = text_norm_path_obj.read_text(encoding="utf-8")
                    else:
                        # Skip if file doesn't exist
                        continue

                if not text_norm:
                    # Skip empty text
                    continue

                # Tokenize
                tokens = self._tokenize(text_norm)
                corpus.append(tokens)
                docmap.append(chunk_id)

            if not corpus:
                raise BM25BuildError("No valid chunks after text loading")

            # Build BM25 index
            self.bm25 = BM25Okapi(
                corpus,
                k1=self.k1,
                b=self.b,
            )
            self.docmap = docmap

        except BM25BuildError:
            raise
        except Exception as e:
            raise BM25BuildError(f"BM25 build failed: {e}") from e

    def persist(self) -> None:
        """Persist BM25 index and docmap to filesystem.

        Creates:
        - bm25_index.bin (pickled BM25Okapi object)
        - bm25_docmap.json (JSON list of chunk_ids)

        Raises:
            BM25BuildError: If index not built or persist fails
        """
        if self.bm25 is None or self.docmap is None:
            raise BM25BuildError("BM25 index not built, cannot persist")

        try:
            # Persist BM25 index
            with open(self.index_path, "wb") as f:
                pickle.dump(self.bm25, f)

            # Persist docmap
            with open(self.docmap_path, "w", encoding="utf-8") as f:
                json.dump(self.docmap, f, ensure_ascii=False, indent=2)

        except Exception as e:
            raise BM25BuildError(f"BM25 persist failed: {e}") from e

    def load(self) -> None:
        """Load BM25 index and docmap from filesystem.

        Raises:
            BM25BuildError: If files don't exist or load fails
        """
        if not self.index_path.exists() or not self.docmap_path.exists():
            raise BM25BuildError(
                f"BM25 index files not found at {self.index_dir}"
            )

        try:
            # Load BM25 index
            with open(self.index_path, "rb") as f:
                self.bm25 = pickle.load(f)

            # Load docmap
            with open(self.docmap_path, "r", encoding="utf-8") as f:
                self.docmap = json.load(f)

        except Exception as e:
            raise BM25BuildError(f"BM25 load failed: {e}") from e

    def rebuild_from_chunks(self, conn: sqlite3.Connection) -> int:
        """Rebuild BM25 index over remaining active chunks, persist to disk.

        Returns chunk count used for rebuild. Returns 0 if no chunks remain.
        Handles the empty-corpus case gracefully (writes empty docmap, removes index bin).
        """
        try:
            self.build(conn)
            self.persist()
            return len(self.docmap) if self.docmap else 0
        except BM25BuildError as exc:
            msg = str(exc)
            if msg.startswith("No chunks") or msg.startswith("No valid chunks"):
                # empty corpus — write empty state
                import json as _json
                with open(self.docmap_path, "w") as f:
                    _json.dump([], f)
                if self.index_path.exists():
                    self.index_path.unlink()
                return 0
            raise

    def query(self, text: str, top_k: int = 50) -> List[Tuple[str, float]]:
        """Query BM25 index.

        Per plan.md: returns (chunk_id, score) pairs.

        Args:
            text: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_id, score) tuples, sorted by score descending

        Raises:
            BM25BuildError: If index not loaded
        """
        if self.bm25 is None or self.docmap is None:
            raise BM25BuildError("BM25 index not loaded, call load() first")

        try:
            # Tokenize query
            query_tokens = self._tokenize(text)

            # Guard: all-stopword / empty query → no meaningful BM25 signal
            if not query_tokens:
                return []

            # Get BM25 scores
            scores = self.bm25.get_scores(query_tokens)

            # Create (chunk_id, score) pairs
            results = [
                (self.docmap[i], float(score))
                for i, score in enumerate(scores)
            ]

            # Sort by score descending
            results.sort(key=lambda x: x[1], reverse=True)

            # Return top K
            return results[:top_k]

        except Exception as e:
            raise BM25BuildError(f"BM25 query failed: {e}") from e
