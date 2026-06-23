"""Diagnostic: isolate the Ollama 500 on /api/generate.

Run with: python tests/diag_ollama500.py
"""
import httpx
import json

MODEL = "qwen2.5:14b-instruct"
TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
OPTIONS = {
    "temperature": 0.1,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_predict": 1024,
    "num_ctx": 8192,
}
KEEP_ALIVE = "10m"

# Approximate grounding instructions from packager (long)
LONG_SYSTEM = """\
You are a strictly grounded research assistant. Answer the user query based on the
evidence blocks below. Follow these rules:
1. Only use information from the provided evidence.
2. Cite every factual claim using [D1.C1] style citation markers.
3. If a claim comes from multiple sources, cite all of them.
4. Do not add information not present in the evidence.
5. Use bullet points for concise answers.
6. If the evidence does not contain enough information to answer, respond with:
   "The provided sources do not contain sufficient information to answer this question."
7. Never fabricate citations or make up document content.
8. Keep answers focused and grounded in the evidence.

FORMAT: short bullet list, 3-6 bullets, each with at least one citation.
""" * 3  # repeat to make it long, simulating real grounding instructions


def _call(label: str, prompt: str, stream: bool, **extra_json):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": stream,
        "keep_alive": KEEP_ALIVE,
        "options": OPTIONS,
        **extra_json,
    }
    print(f"\n{'='*60}")
    print(f"TEST: {label}")
    print(f"  stream={stream}  prompt_len={len(prompt)}  extra={list(extra_json.keys())}")
    try:
        if stream:
            with httpx.Client(timeout=TIMEOUT) as c:
                with c.stream("POST", "http://localhost:11434/api/generate", json=payload) as r:
                    print(f"  Status: {r.status_code}")
                    if r.status_code != 200:
                        r.read()
                        print(f"  ERROR BODY: {r.text[:600]}")
                        return False
                    tokens = 0
                    for line in r.iter_lines():
                        if not line:
                            continue
                        d = json.loads(line)
                        if d.get("done"):
                            tokens = d.get("eval_count", 0)
                            break
                    print(f"  OK - completion_tokens={tokens}")
                    return True
        else:
            r = httpx.post("http://localhost:11434/api/generate", json=payload, timeout=TIMEOUT)
            print(f"  Status: {r.status_code}")
            if r.status_code != 200:
                print(f"  ERROR BODY: {r.text[:600]}")
                return False
            d = r.json()
            print(f"  OK - response: {d.get('response', '')[:80]}")
            return True
    except Exception as e:
        print(f"  EXCEPTION: {e}")
        return False


if __name__ == "__main__":
    short = "Hello, tell me one fact."
    long_prompt = LONG_SYSTEM + "\n\nQUERY: Who is mentioned?\n\nEVIDENCE:\n\n[D1.C1] Herman Melville wrote Moby Dick. The blacksmith worked at the forge.\n"

    results = {}
    results["1_nonstream_short"]  = _call("non-stream + short prompt",  short,       stream=False)
    results["2_stream_short"]     = _call("stream    + short prompt",    short,       stream=True)
    results["3_nonstream_long"]   = _call("non-stream + long prompt",    long_prompt, stream=False)
    results["4_stream_long"]      = _call("stream    + long prompt",     long_prompt, stream=True)

    print(f"\n{'='*60}")
    print("SUMMARY:")
    for k, v in results.items():
        print(f"  {k}: {'OK' if v else 'FAIL'}")
