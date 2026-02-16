# Spec Patch: Latency Optimizations (Zero Quality Cost)

**Patch ID**: `spec_patch_latency`
**Applies to**: `docs/architecture.md` §9, `docs/plan.md` CP-07 Patch P3, `config/rag_config.yaml`
**Scope**: Generation pipeline latency — streaming, dynamic context window, VRAM sequencing, model warm-keep
**Quality impact**: None. All fixes are pure engineering; identical tokens, identical model, identical answers.

---

## Problem Statement

Current CP-07 implementation produces correct answers but with unacceptable latency:

- **60-120s non-streaming** for short answers on RTX 4070 Laptop (8GB VRAM)
- `qwen2.5:14b-instruct` (~8.5GB Q4_K_M) exceeds 8GB VRAM → heavy CPU offload → ~3-5 tok/s decode
- `stream: false` hardcoded → user sees nothing until full generation completes
- `num_ctx: 8192` hardcoded → KV cache pre-allocated at max even when prompt is 3-4K tokens → wastes ~1-2GB VRAM → more layers offloaded to CPU
- Embedding model and generation model compete for VRAM simultaneously

**Target**: Reduce perceived latency from 60s → 2-4s TTFT (streaming), reduce total generation time by ~2x via VRAM optimization. No model changes, no quality tradeoffs.

---

## L-1: Streaming Generation

### What changes

`generator.py` switches from `"stream": false` (blocking, full response) to `"stream": true` (token-by-token NDJSON).

### Ollama streaming contract

**Request** (same as current, only `stream` changes):
```json
{
  "model": "qwen2.5:14b-instruct",
  "prompt": "<full prompt>",
  "stream": true,
  "options": { ... }
}
```

**Response**: NDJSON stream, one JSON object per line:
```json
{"model":"qwen2.5:14b-instruct","response":" token","done":false}
{"model":"qwen2.5:14b-instruct","response":" next","done":false}
...
{"model":"qwen2.5:14b-instruct","response":"","done":true,"prompt_eval_count":512,"eval_count":256,"total_duration":...}
```

- Each intermediate chunk has `"done": false` and `"response"` containing one or more tokens
- Final chunk has `"done": true` with timing/token-count metadata (same fields as non-streaming response)
- The generator accumulates all `response` fragments into `final_text`

### Interface change

Current:
```python
def generate_answer(bundle, session, rag_config) -> Tuple[GeneratedAnswer, AnswerOutlineMap]
```

New — add a `token_callback` parameter:
```python
def generate_answer(
    bundle: ContextBundle,
    session: SessionState,
    rag_config: dict,
    token_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[GeneratedAnswer, AnswerOutlineMap]:
```

- `token_callback`: If provided, called with each token fragment as it arrives. Callers (CLI, UI) use this to display streaming output.
- If `None`, generation still streams internally (for VRAM/timeout benefits) but tokens are silently accumulated. The return value is identical either way.
- `AnswerOutlineMap` is still built **after** full generation completes (deterministic post-processing unchanged).

### Implementation sketch

```python
# In generator.py — replaces the current httpx.Client block

with httpx.Client(timeout=httpx.Timeout(timeout, connect=10.0)) as client:
    with client.stream(
        "POST",
        "http://localhost:11434/api/generate",
        json={
            "model": model_id,
            "prompt": full_prompt,
            "stream": True,
            "options": { ... },
        },
    ) as response:
        response.raise_for_status()
        fragments = []
        prompt_tokens = 0
        completion_tokens = 0

        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("response", "")
            if token and token_callback:
                token_callback(token)
            fragments.append(token)

            if chunk.get("done"):
                prompt_tokens = chunk.get("prompt_eval_count", 0)
                completion_tokens = chunk.get("eval_count", 0)

        final_text = "".join(fragments)
```

### Backward compatibility

- Existing callers that don't pass `token_callback` get identical behavior (same return types, same deterministic outline map)
- The `verifier.py` regeneration path passes `token_callback=None` (no streaming on retry — retry is internal, user already sees the first attempt)

### Files touched

- `src/rag/query/generator.py` — streaming implementation + `token_callback` parameter
- No other files change. `verifier.py` already calls `generate_answer()` and will pass `token_callback=None` by default.

---

## L-2: Dynamic `num_ctx` (Context Window Right-Sizing)

### What changes

Instead of hardcoding `num_ctx: 8192` (the model's max), compute the actual context needed per request and set `num_ctx` to that value.

### Why this matters

Ollama pre-allocates KV cache memory based on `num_ctx`. For `qwen2.5:14b-instruct`:
- `num_ctx=8192` → KV cache ≈ 1.5-2GB VRAM
- `num_ctx=4096` → KV cache ≈ 0.75-1GB VRAM
- Delta: **~0.75-1GB freed** → more model layers fit on GPU → faster decode

On 8GB VRAM where every MB counts, this is the difference between 40% and 60% of layers on GPU.

### Formula

```python
actual_num_ctx = estimated_prompt_tokens + max_tokens + 256  # 256 = safety padding
# Clamp to model max
actual_num_ctx = min(actual_num_ctx, context_window)
# Round up to nearest 256 for Ollama alignment
actual_num_ctx = ((actual_num_ctx + 255) // 256) * 256
```

For a typical short-answer query:
- Prompt: ~3500 tokens (evidence + grounding + query)
- Output: 1024 tokens
- Padding: 256
- `actual_num_ctx` = 4780 → rounded to 4864
- Savings: 8192 - 4864 = **3328 tokens of KV cache freed** → ~0.8GB VRAM

### Where it applies

In `generator.py`, replace:
```python
"num_ctx": context_window,
```
with:
```python
"num_ctx": actual_num_ctx,
```

The `estimated_prompt_tokens` is already computed in the current code (line 72 of `generator.py`). No new computation needed.

### Files touched

- `src/rag/query/generator.py` — 3-line change in the Ollama request options block

---

## L-3: VRAM Sequencing via Ollama `keep_alive`

### What changes

Explicitly manage model lifecycle across the query pipeline:

1. **Embed query** → call Ollama `/api/embed` with `keep_alive: "0"` (unload immediately after embedding)
2. **Generate answer** → call Ollama `/api/generate` with `keep_alive: "10m"` (keep warm for follow-up queries)

### Why this matters

Without explicit `keep_alive`, Ollama keeps models loaded for its default duration (5 minutes). During a query:
- Embed model is loaded (~1.2GB) and stays resident
- Generation model loads (~7.5GB) and competes for the remaining ~6.8GB
- Both models loaded = ~8.7GB → exceeds 8GB VRAM → CPU offload

With sequencing:
- Embed model loads, embeds query, unloads → 8GB free
- Generation model loads with full 8GB available → maximum GPU layers → fastest possible decode

### Ollama `keep_alive` contract

Both `/api/embed` and `/api/generate` accept a `keep_alive` field in the request JSON:

```json
{"model": "snowflake-arctic-embed2:568m", "input": "...", "keep_alive": "0"}
```

- `"0"`: Unload model immediately after request completes
- `"10m"`: Keep model loaded for 10 minutes after last request
- `"-1"`: Keep loaded indefinitely

### Config additions

**Embed keep_alive** — add to `ckb_config.yaml` under `runtime.embedding` (respects config routing: `embed_query` receives `ckb_config`, not `rag_config`):
```yaml
runtime:
  embedding:
    model_id: "snowflake-arctic-embed2:568m"
    # ... existing fields ...
    query_keep_alive: "0"           # Unload embed model after query embedding
```

Note: This only applies to `embed_query()` (Phase 2 query path). `embed_chunks()` (Phase 1 ingest) does NOT set `keep_alive` — the embed model should stay loaded during batch embedding.

**Generation keep_alive** — add to `rag_config.yaml` under `models.generation` (alongside existing `model_id` and `decoding`):
```yaml
models:
  generation:
    model_id: "qwen2.5:14b-instruct"
    # ... existing fields ...
    keep_alive: "10m"               # Keep generation model warm between queries
```

### Files touched

- `src/rag/index/embedder.py` — `embed_query()` reads `config.get("embedding", {}).get("query_keep_alive", "0")` and adds `keep_alive` to request JSON
- `src/rag/query/generator.py` — reads `gen_config.get("keep_alive", "10m")` and adds `keep_alive` to request JSON
- `config/ckb_config.yaml` — new `query_keep_alive` field under `runtime.embedding`
- `config/rag_config.yaml` — new `keep_alive` field under `models.generation`

---

## L-4: Generation Timeout Adjustment

### What changes

Current timeout: 60s short, 120s long (hardcoded in `generator.py` line 89-91).

With the VRAM optimizations (L-2 + L-3), decode speed should improve from ~3-5 tok/s to ~8-15 tok/s. But timeouts should still accommodate worst-case:

```python
# Short: 1024 tokens at 5 tok/s worst case + 15s prefill margin
timeout_short = 220.0
# Long: 3072 tokens at 5 tok/s worst case + 20s prefill margin
timeout_long = 640.0
```

**Important**: With streaming (L-1), the timeout applies to the entire stream, not per-token. httpx `stream()` uses a `read` timeout — if no data arrives for `timeout` seconds, it raises. This means even a slow generation won't timeout as long as tokens keep arriving.

For streaming, use httpx `Timeout` with a per-read timeout instead:
```python
timeout = httpx.Timeout(
    connect=10.0,
    read=30.0,     # Max 30s between tokens (very conservative)
    write=10.0,
    pool=10.0,
)
```

This is much safer: a 200s total generation is fine as long as tokens arrive within 30s of each other (they will — decode produces tokens every 0.1-0.3s).

### Config addition

Add to `rag_config.yaml` under `models.generation`:
```yaml
generation:
  timeouts:
    connect_s: 10.0
    read_s: 30.0      # Per-token timeout (streaming); total timeout (non-streaming fallback)
```

### Files touched

- `src/rag/query/generator.py` — timeout construction
- `config/rag_config.yaml` — new `timeouts` section under `models.generation`

---

## L-5: Time Budget Correction

### What changes

The current `time_budgets.budgets_ms.generation` values are aspirational fiction:
```yaml
generation:
  short: 1500    # 1.5s — impossible on any local 14B model
  long: 3500     # 3.5s — impossible
```

These should reflect realistic worst-case targets. Since `time_budgets.behavior_on_exceed.action: "degrade_within_step"` means the system logs and continues (doesn't abort), these serve as monitoring thresholds, not hard limits.

Updated values reflecting 8GB VRAM with optimizations (L-2 + L-3):
```yaml
generation:
  short: 30000   # 30s target (1024 tokens at ~8-15 tok/s + prefill)
  long: 120000   # 120s target (3072 tokens at ~8-15 tok/s + prefill)
```

These are achievable targets, not aspirational. If generation exceeds these, it genuinely indicates a problem (model fully CPU-offloaded, Ollama misconfigured, etc.).

### Files touched

- `config/rag_config.yaml` — update `time_budgets.budgets_ms.generation` values

---

## L-6: Architecture §9 VRAM Correction

### What changes

`docs/architecture.md` §9 says "RTX 4070, 12 GB VRAM". Actual hardware is RTX 4070 Laptop, 8 GB VRAM.

Update the table:

```markdown
## 9. VRAM budget (RTX 4070 Laptop, 8 GB)

| Model | VRAM (approx) | When loaded |
|-------|--------------|-------------|
| `snowflake-arctic-embed2:568m` | ~1.2 GB | Phase 1 build + Phase 2 query (unloaded before generation) |
| `qwen2.5:14b-instruct` (Q4_K_M) | ~7.5 GB | Phase 2 generation only (after embed unload) |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~0.4 GB | Phase 2 reranking (CPU, no VRAM) |
| **Peak (sequenced)** | **~7.5 GB** | Phase 2 generation (embed unloaded) |
| **Headroom** | **~0.5 GB** | OS/driver overhead |
```

**Key change**: Models are never all loaded simultaneously. VRAM sequencing (L-3) ensures embed model unloads before generation model loads. Cross-encoder runs on CPU (it's tiny and CPU-fast).

### Files touched

- `docs/architecture.md` — §9 table update

---

## Summary of Changes

| Patch | What | Latency Impact | Quality Impact | Files |
|-------|------|---------------|----------------|-------|
| L-1 | Streaming generation | TTFT: N/A → 2-4s | None | `generator.py` |
| L-2 | Dynamic `num_ctx` | ~1.5-2x decode speedup | None | `generator.py` |
| L-3 | VRAM sequencing (keep_alive) | ~1.5-2x decode speedup | None | `embedder.py`, `generator.py`, `ckb_config.yaml`, `rag_config.yaml` |
| L-4 | Streaming-aware timeouts | Prevents false timeout kills | None | `generator.py`, `rag_config.yaml` |
| L-5 | Realistic time budgets | Correct monitoring thresholds | None | `rag_config.yaml` |
| L-6 | Architecture VRAM correction | Documentation accuracy | None | `architecture.md` |

### Combined effect (estimated)

| Scenario | Before | After |
|---|---|---|
| Short answer TTFT (streaming) | N/A (blocked) | ~2-4s |
| Short answer total | 45-60s | ~20-30s |
| Long answer TTFT (streaming) | N/A (blocked) | ~2-4s |
| Long answer total | 150-200s | ~80-120s |

L-2 and L-3 compound: freeing KV cache VRAM (L-2) + freeing embed model VRAM (L-3) together can push 60-80% of 14B layers onto GPU, vs ~40-50% currently.

---

## Implementation Checkpoint

These patches apply across multiple existing CPs:

- **L-1, L-2, L-4**: Modify `generator.py` (CP-07 scope) — apply as a follow-up patch to CP-07
- **L-3**: Modify `embedder.py` (CP-05 scope) + `generator.py` — minimal cross-CP touch; config split across `ckb_config.yaml` (embed) and `rag_config.yaml` (generation) per config routing convention
- **L-5, L-6**: Config/docs only

**Recommendation**: Implement as a single patch checkpoint (e.g., **CP-07L** or **CP-07-latency**) after current CP-07 is stable, before proceeding to CP-08. All changes are additive and backward-compatible.
