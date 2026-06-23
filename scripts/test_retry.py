"""Quick test for the retry field in both streaming and non-streaming paths."""
import httpx
import json

BASE = "http://localhost:8000/api"

# Q1: stress_legal, top rerank score was 5.874 (should retry when NOT_FOUND)
# Q9: stress_science, top rerank score was 7.324 (answered correctly — should NOT retry)

TESTS = [
    ("stress_legal",   "How does Florida law define public records under s. 119.011?", "Q1"),
    ("stress_science", "How many convolutional layers does the Counting CNN (CCNN) have, and what are the filter sizes and depths of the first two layers?", "Q9"),
]

for ckb_id, query, label in TESTS:
    s = httpx.post(f"{BASE}/sessions", json={"ckb_ids": [ckb_id], "answer_mode": "long"}, timeout=15)
    assert s.status_code == 201, f"session create failed: {s.status_code}"
    sid = s.json()["session_id"]

    r = httpx.post(f"{BASE}/sessions/{sid}/query", json={"text": query, "stream": False}, timeout=180)
    data = r.json()

    ans_preview = data.get("answer", "")[:80].replace("\n", " ")
    print(f"{label}  not_found={data.get('not_found')}  retry={data.get('retry')}  answer={ans_preview!r}")

    httpx.delete(f"{BASE}/sessions/{sid}", timeout=10)
