"""BM25 index using rank_bm25.

Per CP-05, ADR-0004 D2, D3.
"""

import sqlite3
import json
import pickle
from pathlib import Path
from typing import List, Tuple

from rank_bm25 import BM25Okapi


class BM25BuildError(Exception):
    """Raised when BM25 build fails."""
    pass


class BM25Store:
    """BM25 index for lexical retrieval.

    Per ADR-0004:
    - D2: Full CKB rebuild per ingest run, all active non-dup non-boilerplate chunks
    - D3: CWD-relative path with cache_root parameter
    """

    def __init__(
        self,
        ckb_id: str,
        config: dict,
        cache_root: str = "ckb",
    ):
        """Initialize BM25Store.

        Args:
            ckb_id: CKB identifier
            config: CKBConfig.runtime dict
            cache_root: Base directory for storage (default: "ckb")
        """
        self.ckb_id = ckb_id
        self.config = config
        self.cache_root = cache_root

        # BM25 storage path
        self.index_dir = Path(cache_root) / ckb_id / "indexes" / "bm25"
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

        Per ADR-0004 D2: whitespace split + lowercase on text_norm.
        No stemming or stopword removal.

        Args:
            text: Input text

        Returns:
            List of tokens
        """
        return text.lower().split()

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
