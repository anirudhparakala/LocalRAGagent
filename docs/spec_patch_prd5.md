# CP-PRD5: Static Query Expansion, Answer Containment Metric, Generation Warmup

**Status**: Approved  
**Date**: 2026-04-16  
**Addresses**: SF-05 (query expansion empty on fresh sessions), SF-02B (static synonym expansion), SF-04 (answer containment metric), cold-start latency

---

## Overview

Three targeted improvements:

1. **Static query expansion** — BM25 now expands acronyms and domain terms from a config table on every query, including the first query of a fresh session where the entity registry is empty.
2. **`answer_containment` metric** — honest long-form answer evaluation: does the gold answer appear anywhere in the generated answer? Replaces `token_f1` as the primary answer quality signal.
3. **Generation model warmup** — fires a dummy Ollama generation request at session creation so the first real query never hits a 60–90s cold-load wait.

---

## Part A — Static Query Expansion

### Config (`config/rag_config.yaml`)

Add under the existing `query:` key:

```yaml
query:
  min_citation_density_warn: 0.7   # existing — unchanged
  static_expansion:
    enabled: true
    terms:
      "nlp": ["natural language processing"]
      "ml": ["machine learning"]
      "ai": ["artificial intelligence"]
      "llm": ["large language model"]
      "rag": ["retrieval augmented generation"]
      "api": ["application programming interface"]
      "gpu": ["graphics processing unit"]
      "cpu": ["central processing unit"]
      "sql": ["structured query language"]
      "ui": ["user interface"]
      "ux": ["user experience"]
      "sla": ["service level agreement"]
      "gdpr": ["general data protection regulation"]
      "llc": ["limited liability company"]
      "ip": ["intellectual property"]
```

Keys are lowercase. Values are lists of expansion strings appended to the BM25 query.

### Code: `src/rag/query/understanding.py`

**New function** (pure, no I/O):

```
_static_expand(standalone_query: str, table: dict[str, list[str]]) -> list[str]
```

Behaviour:
- For each key in `table`: match `\b{key}\b` (word-boundary regex, case-insensitive) against `standalone_query.lower()`.
- If matched, append all values from `table[key]` to the result.
- Deduplicate result list preserving insertion order via `dict.fromkeys`.
- Return the list. Returns `[]` if `table` is empty or `None`.

Word-boundary requirement: key `"ml"` MUST NOT match inside `"html"` or `"yaml"`.  
This function scans `standalone_query` text directly — it is **independent of spaCy NER**.

**Updated signature** for `understand_query`:

```python
def understand_query(
    raw_text: str,
    session: SessionState,
    static_expansion: dict | None = None,
) -> QueryUnderstandingResult:
```

`None` and `{}` are equivalent — no expansion.

**Updated Step 7** (term expansion) inside `understand_query`:

```python
session_expanded = _expand_terms(entities, session)
static_expanded = _static_expand(standalone_query, static_expansion or {})
expanded_terms = list(dict.fromkeys(session_expanded + static_expanded))
```

Session terms are first, static terms appended, global dedup applied.  
Static expansion MUST NOT modify `standalone_query` or `dense_query` — it only populates `expanded_terms`, which feeds BM25 only.

### Code: `src/rag/query/pipeline.py`

In `answer_query()`, before the `understand_query` call:

```python
_expansion_cfg = rag_config.query.get("static_expansion", {})
static_expansion = _expansion_cfg.get("terms", {}) if _expansion_cfg.get("enabled", False) else {}
qur = understand_query(raw_text, session, static_expansion=static_expansion)
```

### No changes needed

`planner.py` and `retriever.py` are unchanged — they already wire `qur.expanded_terms` through `QueryForms.expanded_terms` to the BM25 query string (retriever.py lines 61–62).

---

## Part B — `answer_containment` Metric

### Code: `src/rag/eval/metrics_answer.py`

**New function**:

```python
def answer_containment(actual: str, expected: str) -> float:
    """1.0 if normalized expected is a substring of normalized actual, else 0.0."""
```

Behaviour:
- Normalize both strings with the existing `_normalize()` function.
- If `expected` normalizes to `""` → return `1.0`.
- If `actual` normalizes to `""` and `expected` is non-empty → return `0.0`.
- Otherwise: return `1.0` if normalized expected is in normalized actual, else `0.0`.

**Updated `compute_answer_scores`** — add `answer_containment` key:

```python
def compute_answer_scores(actual: str, expected: str) -> Dict[str, float]:
    keywords = expected.lower().split()
    return {
        "exact_match": 1.0 if exact_match(actual, expected) else 0.0,
        "token_f1": token_f1(actual, expected),
        "keyword_coverage": keyword_coverage(actual, keywords),
        "answer_containment": answer_containment(actual, expected),   # NEW
    }
```

Existing keys and their logic are unchanged.

### Code: `src/rag/eval/report.py`

In `pipeline_table[ds_key]`, add alongside `exact_match` and `token_f1`:

```python
"answer_containment": _mean_score("answer_scores", "answer_containment"),
```

### No changes needed

`BenchmarkResult.answer_scores` is already `Optional[Dict[str, float]]` — no schema change.  
`runner.py` stores `compute_answer_scores()` result dict verbatim — no change.  
Old results JSONL without the key degrade gracefully to `None` via `_mean_score`.

---

## Part C — Generation Model Warmup

### Config (`config/rag_config.yaml`)

Add under `models.generation`:

```yaml
models:
  generation:
    # ... existing keys unchanged ...
    warmup_on_session_start: true
```

### Code: `src/rag/query/session.py`

In `create_session()`, add step 2b immediately after the existing step 2 (Ollama model availability check). The existing check and its `SessionCreationError` raise path are unchanged.

Step 2b logic:

```
gen_cfg = rag_config.models.get("generation", {})
if gen_cfg.get("warmup_on_session_start", False):
    host = gen_cfg.get("host", "http://localhost:11434")
    timeouts = gen_cfg.get("timeouts", {})
    connect_s = timeouts.get("connect_s", 10.0)
    read_s = timeouts.get("read_s", 120.0)
    payload = {"model": gen_model_id, "prompt": "hello", "stream": False, "options": {"num_predict": 1}}
    try:
        t0 = time.time()
        with httpx.Client(timeout=httpx.Timeout(connect=connect_s, read=read_s, write=10.0, pool=5.0)) as client:
            client.post(f"{host}/api/generate", json=payload)
        elapsed_ms = int((time.time() - t0) * 1000)
        log.info("Generation model warmed up in %dms", elapsed_ms)
    except Exception as e:
        log.warning("Warmup failed: %s; session created anyway", e)
```

Constraints:
- `import time` is already available (add if not present).
- `log = logging.getLogger(__name__)` must be present at module level (add if not present).
- On any exception (timeout, connection error, HTTP error): log WARNING, do NOT raise, do NOT set any error state. Session creation proceeds normally.
- `SessionCreationError` is NEVER raised by the warmup step.
- The warmup completes (or times out) before `create_session()` returns. It is not fire-and-forget.
- The 120s `read_s` timeout is intentional — it covers cold model load (~30–60s on 8GB GPU).

---

## Files Changed

| File | Change |
|------|--------|
| `config/rag_config.yaml` | Add `query.static_expansion.{enabled,terms}`, add `models.generation.warmup_on_session_start` |
| `src/rag/query/understanding.py` | Add `_static_expand()`, update `understand_query()` signature + step 7 |
| `src/rag/query/pipeline.py` | Read expansion config, pass `static_expansion` kwarg to `understand_query()` |
| `src/rag/query/session.py` | Add warmup step 2b in `create_session()` |
| `src/rag/eval/metrics_answer.py` | Add `answer_containment()`, update `compute_answer_scores()` |
| `src/rag/eval/report.py` | Add `answer_containment` to `pipeline_table` |

**Confirmed unchanged**: `planner.py`, `retriever.py`, `reranker.py`, `config.py`, `models.py`, `runner.py`

---

## Test Coverage Required

### Part A
- `_static_expand("what is NLP?", {"nlp": ["natural language processing"]})` → `["natural language processing"]`
- `_static_expand("HTML and NLP overview", {"nlp": ["natural language processing"]})` → `["natural language processing"]` (not two hits; "nlp" must not match inside "html")
- `_static_expand("no acronyms here", {"nlp": [...]})` → `[]`
- `_static_expand("", {"nlp": [...]})` → `[]`
- `_static_expand("test", {})` → `[]`
- `_static_expand("test", None)` → `[]`  *(pass `None` directly; function must handle it)*
- Dedup: session_expanded already contains `"natural language processing"`, static adds same → final `expanded_terms` has it once
- `enabled: false` in config → `pipeline.py` passes `{}` → `expanded_terms` is session-only (unchanged behaviour)
- Integration: `understand_query("NLP pipeline overview", fresh_session, static_expansion={"nlp": ["natural language processing"]})` → `qur.expanded_terms == ["natural language processing"]`

### Part B
- `answer_containment("The answer is yes indeed", "yes")` → `1.0`
- `answer_containment("no match here", "banana")` → `0.0`
- `answer_containment("", "something")` → `0.0`
- `answer_containment("anything", "")` → `1.0`
- `answer_containment("The year was 1990 according to records", "1990")` → `1.0`
- `compute_answer_scores("The year was 1990", "1990")` → dict contains `"answer_containment": 1.0`
- `compute_answer_scores("no match", "banana")` → dict contains `"answer_containment": 0.0`
- `report.py`: `_mean_score("answer_scores", "answer_containment")` returns correct average across results

### Part C
- Warmup fires when `warmup_on_session_start: true` and model available (mock `httpx.Client.post`)
- Warmup failure: mock `httpx.Client.post` to raise `httpx.ConnectError` → `create_session()` returns successfully, WARNING logged, no exception
- Warmup disabled (`warmup_on_session_start: false`) → `httpx.Client.post` not called for `/api/generate` at session start
- Warmup uses host from config, not hardcoded localhost
