"""Verify retry field appears in SSE done event."""
import httpx

BASE = "http://localhost:8000/api"

s = httpx.post(f"{BASE}/sessions", json={"ckb_ids": ["stress_legal"], "answer_mode": "long"}, timeout=15)
sid = s.json()["session_id"]

query = "How does Florida law define public records under s. 119.011?"
import json

with httpx.stream("POST", f"{BASE}/sessions/{sid}/query",
                  json={"text": query, "stream": True}, timeout=180) as resp:
    buf = ""
    for chunk in resp.iter_text():
        buf += chunk
        for block in buf.split("\n\n"):
            if "event: done" in block:
                for line in block.split("\n"):
                    if line.startswith("data: "):
                        payload = json.loads(line[6:])
                        print(f"done event — not_found={payload.get('not_found')}  retry={payload.get('retry')}")
                        print(f"answer: {payload.get('answer','')[:80]!r}")

httpx.delete(f"{BASE}/sessions/{sid}", timeout=10)
