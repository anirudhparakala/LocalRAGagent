"""Run the golden QA set against the live RAG backend and save results.

Usage:
    python scripts/run_golden_eval.py [--answer-mode short|long] [--out docs/eval_results]

The backend must be running on http://localhost:8000 before running this.
Each question gets a fresh session so conversation history never bleeds between questions.
Results are saved as both JSON (machine-readable) and Markdown (human-readable).
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

API_BASE = "http://localhost:8000/api"
REPO_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Golden questions — source of truth
# Edit only the golden_qa_set.md; keep this in sync if you add/remove questions.
# ---------------------------------------------------------------------------

QUESTIONS = [
    # ── stress_legal ────────────────────────────────────────────────────────
    {
        "id": "Q1",
        "ckb_ids": ["stress_legal"],
        "question": "How does Florida law define 'public records' under s. 119.011(12), F.S.?",
        "source": "law-enforcement-guide.pdf, Section A.1 (p. 1)",
        "type": "definition",
    },
    {
        "id": "Q2",
        "ckb_ids": ["stress_legal"],
        "question": "Are draft documents exempt from the Florida Public Records Act simply because they have not been finalized?",
        "source": "law-enforcement-guide.pdf, Section A.2 (pp. 1-2)",
        "type": "factual",
    },
    {
        "id": "Q3",
        "ckb_ids": ["stress_legal"],
        "question": "Does the Florida Sunshine Law apply to private phone conversations between board members discussing matters that will foreseeably come before the board?",
        "source": "government-in-the-sunshine-manual.pdf, Section C.16.a (p. 38)",
        "type": "factual",
    },
    {
        "id": "Q4",
        "ckb_ids": ["stress_legal"],
        "question": "Under the Florida Sunshine Law, are members of a public board prohibited from attending the same social event?",
        "source": "government-in-the-sunshine-manual.pdf, Section C.15 (p. 38)",
        "type": "factual",
    },
    {
        "id": "Q5",
        "ckb_ids": ["stress_legal"],
        "question": "Does a board's quasi-judicial role exempt it from the requirements of the Florida Sunshine Law?",
        "source": "government-in-the-sunshine-manual.pdf, Section C.12 (p. 37)",
        "type": "factual",
    },
    {
        "id": "Q6",
        "ckb_ids": ["stress_legal"],
        "question": "Under Florida law, what information from 911 emergency calls is confidential and exempt from public disclosure?",
        "source": "law-enforcement-guide.pdf, Section C.12.a (p. 23)",
        "type": "factual",
    },
    {
        "id": "Q7",
        "ckb_ids": ["stress_legal"],
        "question": "How does Florida law define 'killing of a minor' for purposes of the public records exemption covering photographs and recordings?",
        "source": "law-enforcement-guide.pdf, Section C.9 (pp. 24-25)",
        "type": "definition",
    },
    {
        "id": "Q8",
        "ckb_ids": ["stress_legal"],
        "question": "What is a Florida law enforcement agency required to do when ordered by a court to expunge criminal history records?",
        "source": "law-enforcement-guide.pdf, Section C.10.b (p. 26)",
        "type": "procedural",
    },
    # ── stress_science ───────────────────────────────────────────────────────
    {
        "id": "Q9",
        "ckb_ids": ["stress_science"],
        "question": "How many convolutional layers does the Counting CNN (CCNN) have, and what are the filter sizes and depths of the first two layers?",
        "source": "scientific.pdf, Section 3.2 (pp. 4-5)",
        "type": "definition",
    },
    {
        "id": "Q10",
        "ckb_ids": ["stress_science"],
        "question": "What input patch size does the CCNN use, and what is the size of its output density map relative to the input?",
        "source": "scientific.pdf, Section 3.2 (p. 5)",
        "type": "factual",
    },
    {
        "id": "Q11",
        "ckb_ids": ["stress_science"],
        "question": "In the Hydra CNN, how many neurons do the fully-connected layers Fc6 and Fc7 each contain, and what does the final layer Fc8 output?",
        "source": "scientific.pdf, Section 3.3 (p. 7)",
        "type": "factual",
    },
    {
        "id": "Q12",
        "ckb_ids": ["stress_science"],
        "question": "How many images and total annotated vehicles does the TRANCOS dataset contain, and what evaluation metric does it use?",
        "source": "scientific.pdf, Section 4.1 (p. 8)",
        "type": "factual",
    },
    {
        "id": "Q13",
        "ckb_ids": ["stress_science"],
        "question": "Which model achieved the best GAME(0) score on the TRANCOS vehicle counting dataset, and what was that score?",
        "source": "scientific.pdf, Section 4.1, Table 1 (p. 8)",
        "type": "factual",
    },
    {
        "id": "Q14",
        "ckb_ids": ["stress_science"],
        "question": "Which model achieved the lowest MAE on the UCF CC 50 dense crowd counting dataset?",
        "source": "scientific.pdf, Section 4.3, Table 4 (p. 13)",
        "type": "factual",
    },
    {
        "id": "Q15",
        "ckb_ids": ["stress_science"],
        "question": "What are two key architectural or training differences between CCNN and Zhang et al.'s Crowd CNN, according to the paper?",
        "source": "scientific.pdf, Sections 3.2 and 2 (pp. 5-6)",
        "type": "comparison",
    },
    {
        "id": "Q16",
        "ckb_ids": ["stress_science"],
        "question": "According to the AI Now Report 2018, what is affect recognition and what does the report say about its scientific basis?",
        "source": "Informe-AI-Now.pdf, Recommendation 2 (p. 4)",
        "type": "definition",
    },
    {
        "id": "Q17",
        "ckb_ids": ["stress_science"],
        "question": "According to the AI Now Report 2018, which two U.S. federal agencies are cited as models for the sector-specific approach to AI regulation?",
        "source": "Informe-AI-Now.pdf, Recommendation 1 (p. 4)",
        "type": "factual",
    },
    {
        "id": "Q18",
        "ckb_ids": ["stress_science"],
        "question": "According to the AI Now Report 2018, how many Google workers participated in the November 2018 walkout, and what was it called?",
        "source": "Informe-AI-Now.pdf, Section 3.7 (p. 41)",
        "type": "factual",
    },
    {
        "id": "Q19",
        "ckb_ids": ["stress_science"],
        "question": "According to the AI Now Report 2018, what event prompted Los Angeles County to review its automated decision system used in child welfare?",
        "source": "Informe-AI-Now.pdf, Section 1.2 (p. 20)",
        "type": "factual",
    },
    # ── cross-CKB ────────────────────────────────────────────────────────────
    {
        "id": "Q20",
        "ckb_ids": ["stress_legal", "stress_science"],
        "question": "Both the Florida Government in the Sunshine Manual and the AI Now Report 2018 address accountability of decision-making processes. What does each source say about opaque or black box systems, and what transparency requirements or recommendations does each propose?",
        "source": "Both CKBs — government-in-the-sunshine-manual.pdf (p. 37) + Informe-AI-Now.pdf (pp. 42-43)",
        "type": "cross-doc synthesis",
    },
]


def ask(client: httpx.Client, ckb_ids: list[str], question: str, answer_mode: str) -> dict:
    """Create a fresh session, send one query, delete the session, return result dict."""
    # Create session
    r = client.post(f"{API_BASE}/sessions", json={"ckb_ids": ckb_ids, "answer_mode": answer_mode})
    r.raise_for_status()
    session_id = r.json()["session_id"]

    try:
        # Query (non-streaming for simplicity)
        r = client.post(
            f"{API_BASE}/sessions/{session_id}/query",
            json={"text": question, "stream": False},
            timeout=120.0,
        )
        r.raise_for_status()
        return r.json()
    finally:
        # Always clean up the session
        try:
            client.delete(f"{API_BASE}/sessions/{session_id}")
        except Exception:
            pass


def format_citations(citations: list[dict]) -> str:
    if not citations:
        return "_none_"
    parts = []
    for c in citations:
        cid = c.get("citation_id", "?")       # e.g. "D1.C1"
        doc_id = c.get("doc_id", "unknown")
        chunk_id = c.get("chunk_id", "")
        parts.append(f"[{cid}] doc={doc_id[:16]}… chunk={chunk_id[:12]}…")
    return "  \n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Run golden QA set against RAG backend")
    parser.add_argument("--answer-mode", choices=["short", "long"], default="long")
    parser.add_argument("--out", default="docs/eval_results", help="Output directory")
    parser.add_argument("--questions", nargs="*", help="Run only specific question IDs e.g. Q1 Q3 Q9")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"eval_{timestamp}.json"
    md_path = out_dir / f"eval_{timestamp}.md"

    questions = QUESTIONS
    if args.questions:
        selected = set(args.questions)
        questions = [q for q in QUESTIONS if q["id"] in selected]
        if not questions:
            print(f"No questions matched: {args.questions}", file=sys.stderr)
            sys.exit(1)

    with httpx.Client(timeout=30.0) as client:
        # Health check
        try:
            client.get(f"{API_BASE}/health").raise_for_status()
        except Exception as e:
            print(f"Backend not reachable at {API_BASE}: {e}", file=sys.stderr)
            sys.exit(1)

        results = []
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q['id']} — {q['question'][:70]}...")
            t0 = time.time()
            try:
                resp = ask(client, q["ckb_ids"], q["question"], args.answer_mode)
                elapsed = time.time() - t0
                result = {
                    **q,
                    "answer": resp["answer"],
                    "citations": resp["citations"],
                    "not_found": resp["not_found"],
                    "timings_ms": resp["timings_ms"],
                    "wall_time_s": round(elapsed, 2),
                    "error": None,
                    "score": "",  # fill in manually: correct / partial / wrong
                    "notes": "",
                }
                status = "NOT_FOUND" if resp["not_found"] else "OK"
                print(f"  {status} in {elapsed:.1f}s — {len(resp['answer'])} chars")
            except Exception as e:
                elapsed = time.time() - t0
                result = {
                    **q,
                    "answer": None,
                    "citations": [],
                    "not_found": None,
                    "timings_ms": {},
                    "wall_time_s": round(elapsed, 2),
                    "error": str(e),
                    "score": "error",
                    "notes": "",
                }
                print(f"  ERROR: {e}")

            results.append(result)

    # Save JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"timestamp": timestamp, "answer_mode": args.answer_mode, "results": results}, f, indent=2, ensure_ascii=False)

    # Save Markdown report
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Golden QA Eval — {timestamp}\n\n")
        f.write(f"**Answer mode:** `{args.answer_mode}`  \n")
        f.write(f"**Questions run:** {len(results)}  \n")
        f.write(f"**Backend:** {API_BASE}  \n\n")
        f.write("Scoring: ✅ correct · ⚠️ partial · ❌ wrong · 🔴 error\n\n")
        f.write("---\n\n")

        for r in results:
            f.write(f"## {r['id']} — {r['type']} ({', '.join(r['ckb_ids'])})\n\n")
            f.write(f"**Q:** {r['question']}\n\n")
            f.write(f"**Source:** `{r['source']}`\n\n")

            if r["error"]:
                f.write(f"**ERROR:** `{r['error']}`\n\n")
            else:
                f.write(f"**RAG answer** ({'NOT FOUND' if r['not_found'] else 'answered'}, {r['wall_time_s']}s):\n\n")
                f.write(f"> {r['answer']}\n\n")
                f.write(f"**Citations:**  \n{format_citations(r['citations'])}\n\n")
                if r["timings_ms"]:
                    t = r["timings_ms"]
                    timing_str = " · ".join(f"{k}={v}ms" for k, v in t.items() if v)
                    f.write(f"**Timings:** {timing_str}\n\n")

            f.write(f"**Score:** {r['score'] or '_[ ] correct · [ ] partial · [ ] wrong_'}  \n")
            f.write(f"**Notes:** {r['notes'] or '_'}_\n\n")
            f.write("---\n\n")

    print(f"\nDone. Results saved to:")
    print(f"  JSON: {json_path}")
    print(f"  MD:   {md_path}")


if __name__ == "__main__":
    main()
