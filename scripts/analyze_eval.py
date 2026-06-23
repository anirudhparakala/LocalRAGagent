import json, sys

data = json.load(open("docs/eval_results/eval_20260504_101201.json"))
ok, fail = 0, 0
for q in data["results"]:
    ans = q.get("answer", "")
    not_found = "Not found" in ans or len(ans) < 50
    status = "FAIL" if not_found else " OK "
    if not_found:
        fail += 1
    else:
        ok += 1
    print(f"{status} {q['id']} — {q['question'][:65]}")
    if not_found:
        for c in (q.get("citations") or [])[:2]:
            title = (c.get("doc_title") or "?")[:35]
            cid = (c.get("chunk_id") or "?")[-10:]
            print(f"       -> {title} [{cid}]")

print(f"\nTotal: {ok}/20 correct, {fail} not found")
