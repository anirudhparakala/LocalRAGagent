# Spec patch: benchmark CKB query-embedding backend (CP-S03b)

Patches `docs/spec_scaleup.md` Section 6 (CP-S03). Found by the CP-S03 smoke run (2026-12-22): all part-1 tiers failed with `Collection chunks_nomic-ai_nomic-embed-text-v1.5_768_v1 not found`.

## Root cause (measured)
- Benchmark CKBs (`bench_*`) were built in April through Ollama with `snowflake-arctic-embed2:568m` (1024-dim). Their Qdrant collection is `chunks_snowflake-arctic-embed2_568m_1024_v1`.
- Commit `a8a950e` (2026-04-24) changed `config/ckb_config.yaml` to `nomic-ai/nomic-embed-text-v1.5` (768-dim) and replaced `embedder.py` with a sentence-transformers-only implementation. Core CKBs (`stress_*`, `eval_*`) use nomic; benchmark CKBs were never re-embedded.
- `run_tiered_eval.py` (and the older `run_*_eval.py` scripts) build collection names and query embeddings from `ckb_config.yaml` runtime, so they target the wrong collection and cannot embed queries in the benchmark vector space.

## Change
1. `src/rag/index/embedder.py::embed_query`: add an explicit Ollama backend. Selected ONLY when `config["embedding"].get("backend") == "ollama"`; otherwise behavior is unchanged (sentence-transformers). Ollama path: POST `{host}/api/embed` with `{"model": model_id, "input": text, "keep_alive": query_keep_alive}`, one retry after 1 s on HTTP 500, `EmbedError` on any failure or empty result, and the existing VRAM-eviction wait when `query_keep_alive` is 0 (port from git `a8a950e^:src/rag/index/embedder.py`). No query prefix. `embed_chunks` is unchanged (ingest of new benchmark CKBs is out of scope).
2. `config/eval_tiers.yaml`: new top-level key
```
benchmark_embedding:
  backend: ollama
  host: "http://localhost:11434"
  model_id: "snowflake-arctic-embed2:568m"
  dim: 1024
  query_keep_alive: 0     # runner overrides to eval_config.retrieval_only_keep_alive (-1) for retrieval-only mode
```
Required key (validated by `load_tier_config`, ValueError if missing or if `backend`/`model_id`/`dim` absent).
3. `scripts/run_tiered_eval.py::run_p1`: build a deep copy of `ckb_config` whose `runtime["embedding"]` is replaced by `benchmark_embedding`; use it for `QdrantStore`, `BM25Store` and `run_benchmark` for every P1 tier. `run_meta.json` and the report record the embedding model actually used. P2 (HTTP backend, core CKBs) is unchanged.

## Out of scope
Re-embedding any CKB; changing `ckb_config.yaml`; touching `scripts/run_{beir,hotpotqa,legalbench}_eval.py` (they stay broken against the nomic default and are superseded by the tiered harness; noted in the final report).

## Acceptance
1. `embed_query` with no `backend` key behaves exactly as before (sentence-transformers path; model call mocked).
2. With `backend: ollama` it posts the exact payload above, returns the first embedding, retries once on a 500 then succeeds, raises `EmbedError` on a second 500, on an empty `embeddings` list, and on connection errors.
3. `load_tier_config` rejects a config lacking `benchmark_embedding` or any of its three required fields.
4. In `run_p1` the QdrantStore collection name resolves to `chunks_snowflake-arctic-embed2_568m_1024_v1` (unit-testable via a helper that builds the benchmark `CKBConfig`).
5. Smoke run (`--phase p1 --limit 5`) yields `status=ok` for all part-1 tiers, with a sane retrieval signal: at least 3 of 5 SciFact queries have `recall@10 > 0` (sanity, not a metric).

## Commands
```
pytest tests/test_cp_s03_tiers.py -v
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --limit 5 --out eval/runs/tier_smoke2
```

## Vetting
Consistent with CP-S03 (no change to tiers, metrics or counts). Testable (mocked HTTP, config validation, collection-name helper, real smoke). Complete for the failure found. Risk: Ollama embeddings are slower than in-process (about 2 s/query worst case); the plan's 1.8 s/query estimate was measured on this same path. Verdict: APPROVABLE AS-IS. Approved by the orchestrator under the user's standing instruction ("do whatever is right"); user to be informed in the report.
