"""Find adjacent chunk pairs that are good graph expansion test candidates.

For each production CKB, queries the edge table for adjacent edges, fetches
both chunk texts, scores each pair by how much the target adds over the seed,
and writes a markdown report for manual review.

A high-scoring pair = the target has significant new facts not in the seed.
These are candidates for questions that would FAIL without graph expansion
because the answer chunk has no direct retrieval signal.

Usage:
    python scripts/find_graph_expansion_candidates.py
    python scripts/find_graph_expansion_candidates.py --ckbs eval_accounting eval_privacy_law
    python scripts/find_graph_expansion_candidates.py --top-n 15
"""

import argparse
import re
import sqlite3
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CKB_DIR = REPO_ROOT / "ckb"

PRODUCTION_CKBS = [
    "stress_legal",
    "stress_science",
    "eval_privacy_law",
    "eval_accounting",
    "eval_govt_finance",
]

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "and", "or", "but", "not", "this", "that", "it",
    "as", "be", "has", "have", "had", "do", "does", "did", "will", "would", "could",
    "should", "can", "may", "might", "shall", "must", "about", "also", "been", "being",
    "than", "then", "there", "their", "they", "them", "these", "those", "which", "what",
    "when", "where", "who", "how", "all", "each", "every", "some", "any", "no", "if",
    "so", "up", "out", "its", "such", "per", "under", "within", "where", "into",
})


def _tokens(text: str) -> set:
    toks = re.findall(r"\w+", text.lower())
    return {t for t in toks if len(t) > 2 and t not in STOPWORDS}


def _specifics(text: str) -> int:
    """Count numbers, percentages, and EUR/USD amounts as specificity signals."""
    numbers = len(re.findall(r"\b\d[\d,\.]*\b", text))
    percents = len(re.findall(r"\d+\s*%", text))
    money = len(re.findall(r"(?:EUR|USD|GBP|£|\$)\s*[\d,]+", text))
    return numbers + percents * 2 + money * 2


def score_pair(seed_text: str, target_text: str) -> float:
    """
    Score how good a (seed, target) adjacent pair is as a graph expansion test case.

    High score = target has substantial new facts that seed doesn't cover,
    meaning a question about the target would be hard to answer from seed alone.

    Components:
    - specificity_gain: target has more numbers/amounts than seed
    - new_content: target tokens not present in seed (unique coverage)
    - seed_length_penalty: short seeds are headers, target has all substance (good)
    """
    seed_toks = _tokens(seed_text)
    target_toks = _tokens(target_text)

    specificity_gain = _specifics(target_text) - _specifics(seed_text)
    new_tokens_count = len(target_toks - seed_toks)

    # Short seed = likely a heading; all substance is in target → very good candidate
    seed_short_bonus = 10.0 if len(seed_text.strip()) < 120 else 0.0

    # Low token overlap = they cover different content (good: query hits seed, answer in target)
    if target_toks:
        overlap = len(seed_toks & target_toks) / len(target_toks)
    else:
        overlap = 1.0
    low_overlap_bonus = (1.0 - overlap) * 8.0

    return specificity_gain + new_tokens_count * 0.15 + seed_short_bonus + low_overlap_bonus


def analyze_ckb(ckb_id: str, top_n: int) -> dict:
    db_path = CKB_DIR / ckb_id / "data.db"
    if not db_path.exists():
        return {"ckb_id": ckb_id, "error": f"DB not found: {db_path}"}

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    # Edge counts by type — tells us if explicit cross-reference edges exist
    edge_counts = {}
    for row in conn.execute(
        "SELECT edge_type, COUNT(*) as cnt FROM edge GROUP BY edge_type ORDER BY cnt DESC"
    ):
        edge_counts[row["edge_type"]] = row["cnt"]

    # Total chunks and docs for context
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunk WHERE active=1").fetchone()[0]
    doc_count = conn.execute("SELECT COUNT(*) FROM doc").fetchone()[0]

    # Fetch adjacent pairs where both chunks have text
    rows = conn.execute("""
        SELECT
            e.from_chunk_id,
            e.to_chunk_id,
            c1.text_norm  AS seed_text,
            c1.chunk_type AS seed_type,
            c2.text_norm  AS target_text,
            c2.chunk_type AS target_type,
            c1.doc_id
        FROM edge e
        JOIN chunk c1 ON c1.chunk_id = e.from_chunk_id
        JOIN chunk c2 ON c2.chunk_id = e.to_chunk_id
        WHERE e.edge_type = 'adjacent'
          AND c1.active = 1
          AND c2.active = 1
          AND c1.text_norm IS NOT NULL
          AND c2.text_norm IS NOT NULL
          AND length(c1.text_norm) > 30
          AND length(c2.text_norm) > 80
    """).fetchall()

    conn.close()

    # Score and sort
    scored = []
    for row in rows:
        seed = row["seed_text"] or ""
        target = row["target_text"] or ""
        s = score_pair(seed, target)
        scored.append({
            "from_chunk_id": row["from_chunk_id"],
            "to_chunk_id": row["to_chunk_id"],
            "seed_text": seed,
            "target_text": target,
            "seed_type": row["seed_type"] or "unknown",
            "target_type": row["target_type"] or "unknown",
            "doc_id": row["doc_id"],
            "score": round(s, 1),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    return {
        "ckb_id": ckb_id,
        "chunk_count": chunk_count,
        "doc_count": doc_count,
        "edge_counts": edge_counts,
        "total_adjacent_pairs": len(scored),
        "top_candidates": scored[:top_n],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckbs", nargs="*", default=PRODUCTION_CKBS)
    parser.add_argument("--top-n", type=int, default=8,
                        help="Top N pairs to show per CKB")
    parser.add_argument("--out", default="docs/graph_expansion_candidates.md")
    args = parser.parse_args()

    out_path = REPO_ROOT / args.out

    lines = [
        "# Graph Expansion Test Candidates\n\n",
        "Adjacent chunk pairs where the target has significant content not in the seed.\n",
        "**How to read**: If you can write a question whose answer is *only* in the TARGET chunk,\n",
        "that question would fail without graph expansion (retrieval would return the seed chunk\n",
        "but not the target, since the target has no strong query signal of its own).\n\n",
        "**Key signal to look for in edge counts**: `explicit` edges = cross-reference links\n",
        "extracted from document text (e.g. 'see IAS 36 paragraph 10'). If this is 0, the\n",
        "ingest pipeline did not extract cross-doc links — only adjacent/parent edges exist.\n\n",
        "---\n\n",
    ]

    for ckb_id in args.ckbs:
        print(f"Analyzing {ckb_id}...")
        result = analyze_ckb(ckb_id, top_n=args.top_n)

        if "error" in result:
            lines.append(f"## {ckb_id}\n\nERROR: {result['error']}\n\n---\n\n")
            continue

        lines.append(f"## {ckb_id}\n\n")
        lines.append(f"**Chunks:** {result['chunk_count']} active  |  **Docs:** {result['doc_count']}\n\n")
        lines.append("**Edge counts by type:**\n\n")
        if result["edge_counts"]:
            for etype, cnt in result["edge_counts"].items():
                marker = " ← ⚠️ MISSING — cross-doc links not extracted" if etype == "explicit" else ""
                lines.append(f"- `{etype}`: {cnt}{marker}\n")
        else:
            lines.append("- _No edges found — graph expansion has nothing to traverse_\n")
        lines.append(f"\n**Adjacent pairs analyzed:** {result['total_adjacent_pairs']}\n\n")

        if not result["top_candidates"]:
            lines.append("_No scoreable adjacent pairs._\n\n---\n\n")
            continue

        lines.append(
            "**Top candidates** — read each pair and ask: could you write a question whose\n"
            "answer is ONLY in the target? That is a graph expansion test question.\n\n"
        )

        for i, c in enumerate(result["top_candidates"], 1):
            seed_preview = c["seed_text"][:350].replace("\n", " ").strip()
            target_preview = c["target_text"][:500].replace("\n", " ").strip()
            lines.append(f"### {ckb_id} Pair {i} · score={c['score']}\n\n")
            lines.append(f"**SEED** (`{c['seed_type']}` · `...{c['from_chunk_id'][-20:]}`):\n")
            lines.append(f"> {seed_preview}\n\n")
            lines.append(f"**TARGET** (`{c['target_type']}` · `...{c['to_chunk_id'][-20:]}`):\n")
            lines.append(f"> {target_preview}\n\n")
            lines.append("_Candidate question (fill in after reading):_ \\_\\_\\_\\_\\_\n\n")
            lines.append("---\n\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"\nDone. Report written to: {out_path}")


if __name__ == "__main__":
    main()
