"""SimHash-based within-document near-duplicate clustering.

Per CP-11 spec §13.
Runs before bulk_insert_chunks (pre-insert, in-memory only).
No SQLite reads or writes — flags are set on ChunkRecord objects
and written to DB by bulk_insert_chunks as part of the INSERT.
"""

import hashlib
import time
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import List

from ..models.chunk import ChunkRecord

logger = logging.getLogger(__name__)


@dataclass
class DedupResult:
    canonical_count: int   # unique canonical chunks (cluster representatives)
    duplicate_count: int   # chunks marked as duplicates
    cluster_count: int     # clusters with ≥2 members
    timing_ms: int         # wall-clock time for dedup stage


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _compute_simhash(text: str, bits: int) -> int:
    """Standard SimHash on whitespace-tokenized, lowercased text.

    Algorithm per spec §13:
    1. Tokenize text_norm by whitespace + lowercase.
    2. For each token, compute h = md5[:8] as a 64-bit int.
    3. Maintain a bit-counter array v[0..bits-1].
    4. For each token hash, increment v[i] if bit i is set, else decrement.
    5. Final hash: bit i = 1 if v[i] > 0, else 0.

    Args:
        text: Input text (text_norm of a chunk).
        bits: Number of bits in the SimHash (from config, default 64).

    Returns:
        SimHash as a Python int.
    """
    tokens = text.lower().split()
    if not tokens:
        return 0

    v = [0] * bits
    for token in tokens:
        h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "big")
        for i in range(bits):
            if h & (1 << i):
                v[i] += 1
            else:
                v[i] -= 1

    result = 0
    for i in range(bits):
        if v[i] > 0:
            result |= (1 << i)
    return result


def _hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two integers."""
    return bin(a ^ b).count("1")


class _UnionFind:
    """Union-Find with union-by-rank and path compression."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            # Path halving
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def deduplicate_chunks(chunks: List[ChunkRecord], config: dict) -> DedupResult:
    """SimHash-based within-document near-duplicate detection.

    Per CP-11 spec §13:
    - Operates only on the current document's chunks (within-doc scope).
    - Runs before bulk_insert_chunks so duplicate_of_chunk_id is written
      directly in the INSERT statement.
    - Uses Union-Find for transitive clustering: if A≈B and B≈C, all three
      merge into one cluster regardless of A↔C distance.
    - Canonical selection tiebreaker (approved deviation from §13.2):
        1. Highest token_estimate (more content preferred).
        2. Lowest chunk_index (earlier chunk in document wins ties).
    - cluster_max_size enforced: evicts lowest-priority members as singletons.

    Args:
        chunks: ChunkRecord objects for a single document (all share same doc_id).
        config: CKBConfig.runtime dict.

    Returns:
        DedupResult with statistics. Mutates chunk.duplicate_of_chunk_id in-place.
    """
    start = time.time()

    if len(chunks) <= 1:
        return DedupResult(
            canonical_count=len(chunks),
            duplicate_count=0,
            cluster_count=0,
            timing_ms=int((time.time() - start) * 1000),
        )

    dedup_cfg = config.get("dedup", {})
    simhash_bits: int = dedup_cfg.get("simhash_bits", 64)
    hamming_threshold: int = dedup_cfg.get("hamming_threshold", 3)
    cluster_max_size: int = dedup_cfg.get("cluster_max_size", 50)

    n = len(chunks)

    # --- Step 1: Compute SimHash for each chunk ---
    hashes = [_compute_simhash(chunk.text_norm, simhash_bits) for chunk in chunks]

    # --- Step 2: O(n²) pairwise comparison to build union-find clusters ---
    uf = _UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            if _hamming_distance(hashes[i], hashes[j]) <= hamming_threshold:
                uf.union(i, j)

    # --- Step 3: Group indices by cluster root ---
    clusters: dict = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    # --- Step 4: Process each cluster ---
    duplicate_count = 0
    cluster_count = 0

    for root, members in clusters.items():
        if len(members) == 1:
            # Singleton — not a dedup cluster
            continue

        cluster_count += 1

        # Enforce cluster_max_size: evict lowest-ranking members as singletons
        if len(members) > cluster_max_size:
            members_sorted = sorted(
                members,
                key=lambda i: (-chunks[i].token_estimate, chunks[i].chunk_index),
            )
            evicted_count = len(members_sorted) - cluster_max_size
            members = members_sorted[:cluster_max_size]
            logger.warning(
                "Dedup cluster capped at %d (original size %d), evicting %d chunks as singletons",
                cluster_max_size,
                len(members) + evicted_count,
                evicted_count,
            )

        # Select canonical: highest token_estimate, then lowest chunk_index
        canonical_idx = min(
            members,
            key=lambda i: (-chunks[i].token_estimate, chunks[i].chunk_index),
        )
        canonical_chunk_id = chunks[canonical_idx].chunk_id

        # Mark all non-canonical members as duplicates (in-memory mutation)
        for idx in members:
            if idx != canonical_idx:
                chunks[idx].duplicate_of_chunk_id = canonical_chunk_id
                duplicate_count += 1

    canonical_count = n - duplicate_count
    timing_ms = int((time.time() - start) * 1000)

    logger.debug(
        "Dedup: %d chunks → %d canonical, %d duplicates, %d clusters in %d ms",
        n, canonical_count, duplicate_count, cluster_count, timing_ms,
    )

    return DedupResult(
        canonical_count=canonical_count,
        duplicate_count=duplicate_count,
        cluster_count=cluster_count,
        timing_ms=timing_ms,
    )
