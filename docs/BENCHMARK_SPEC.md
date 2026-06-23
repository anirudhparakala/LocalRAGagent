# BENCHMARK_SPEC — Public Benchmark Evaluation Stack

**Status**: APPROVED  
**Scope**: Offline, local-first, trusted public benchmark evaluation of the full RAG system  
**Prerequisite**: All backend CPs complete and stable. `answer_query()` → `TurnResult` is the sole backend entrypoint.

---

## 0. Goals

Produce a credible, reproducible, publicly comparable benchmark stack that:

1. Measures retrieval quality against standard IR leaderboards (BEIR nDCG@10)
2. Measures multi-hop QA correctness (HotpotQA)
3. Measures legal domain retrieval and answer quality (LegalBench-RAG)
4. Measures semantic answer quality via a local LLM judge (DeepEval + Ollama)
5. Measures grounding integrity (citation validity, false-refusal rate) — the system's core differentiator
6. Produces a Markdown + JSON report that can be published in README and shown to customers

All runs are fully offline after a one-time dataset download. No cloud APIs at evaluation time.

---

## 1. Architecture Decisions

### 1.1 Single backend entrypoint

All full-pipeline evaluation calls go through exactly one function:

```python
from src.rag.query.pipeline import answer_query
result: TurnResult = answer_query(raw_text, session, ckb_config, rag_config,
                                   bm25_stores, qdrant_store, conn)
```

Retrieval-only evaluation calls Steps 2–5 directly (understand → plan → retrieve → rerank) without calling `answer_query()`. See §1.5.

### 1.2 Synthetic canonical URLs for benchmark documents

Benchmark documents do not have real URLs. Every document ingested via the bulk-text loader gets a synthetic canonical URL:

```
beir://{dataset_name}/{beir_doc_id}
hotpotqa://{split}/{hotpotqa_id}
legalbench://{task_name}/{doc_id}
```

Canonical URLs are constructed by each adapter (not by `bulk_load_documents`) and passed in the document dict as `canonical_url`. The ID derivation chain is:

```python
source_id = generate_source_id(canonical_url)    # → "src_{hash[:12]}"
doc_id    = generate_doc_id(source_id, version=1) # → "doc_{hash}_001"
```

Both are fully deterministic from `canonical_url`. The mapping is persisted in `dataset_manifest.json` per run as `{beir_doc_id: canonical_url}`.

### 1.3 Dedicated benchmark CKBs — never mix with personal CKBs

| Dataset | CKB ID |
|---------|--------|
| BEIR SciFact | `bench_beir_scifact_v1` |
| BEIR NFCorpus | `bench_beir_nfcorpus_v1` |
| BEIR FIQA | `bench_beir_fiqa_v1` |
| BEIR TREC-COVID | `bench_beir_treccovid_v1` |
| HotpotQA | `bench_hotpotqa_v1` |
| LegalBench-RAG | `bench_legalbench_rag_v1` |

CKB IDs are pinned in `config/eval_config.yaml`. Storage lives under `ckb/bench_*` directories.

### 1.4 Two-phase execution (mandatory separation)

**Phase A — Ingest** (run while free, can be run the day before):
- Download datasets
- Bulk-load documents into benchmark CKBs
- Build BM25 indexes and Qdrant collections
- Write `dataset_manifest.json` per dataset

**Phase B — Evaluation** (run overnight):
- Load pre-built stores
- Execute query loop with per-item safety
- Write `results.jsonl` incrementally
- Compute metrics after each dataset completes

Do not combine ingest and evaluation in a single overnight run. Ingest is the higher-risk phase for TREC-COVID.

### 1.5 Retrieval-only mode definition

For BEIR datasets, there are no expected answers — retrieval metrics only. Retrieval-only mode:

1. Build a fresh `SessionState` directly (do NOT call `create_session`) — see §1.6 for construction details
2. Call `understand_query(raw_text, session)` → `QueryUnderstandingResult`
3. Call `build_retrieval_plan(qur, session, rag_config)` → `RetrievalPlan`
   > **Note**: pass the `RAGConfig` dataclass — `planner.py:57` uses `rag_config.retrieval_and_fusion` (attribute access), so passing a raw dict raises `AttributeError`. Same pattern as `create_session` in §1.6.
4. Call `retrieve_candidates(plan, bm25_stores, qdrant_store, conn, runtime_ro)` → `CandidateSet` (use `runtime_ro`, not `ckb_config.runtime` — see §1.6)
5. Call `rerank(plan, candidates, conn)` → `RerankedEvidenceList`
6. Extract `evidence.evidence[*].chunk_id` as retrieved chunk IDs
7. Map chunk IDs → doc IDs via dataset manifest (see §1.9a for the reverse-lookup helper)
8. Compute retrieval metrics against qrels

No Ollama call at any step. No `evaluate_not_found`. No packaging. No session persistence.

**Why `create_session` is NOT used for retrieval-only**: `create_session()` fires an Ollama `/api/tags` HTTP check per call to verify the generation model is available. For retrieval-only BEIR runs (1,321 queries) Ollama may not be running at all — calling `create_session` would raise `SessionCreationError` immediately. The retrieval-only path bypasses `create_session` and builds `SessionState` directly.

**eval_config.yaml override for retrieval-only**: `retrieval_only_keep_alive: "-1"` keeps the embed model loaded between queries. The runner builds a shallow-copy of `ckb_config.runtime` with this value injected under `embedding.query_keep_alive` (the nested key that `embed_query` actually reads) and passes it to `retrieve_candidates` — the original `ckb_config` object is never mutated. `embed_query` checks `keep_alive in (0, "0", "0s")` before calling `_wait_for_embed_eviction`; `"-1"` skips the eviction wait entirely, eliminating ~500ms polling per query (saves ~11 minutes across 1,321 BEIR queries).

**`BM25Store.load()` is mandatory before any query**: `BM25Store.__init__` does NOT auto-load the index (`self.bm25 = None`). Every eval script must call `bm25_store.load()` immediately after constructing a `BM25Store` instance when loading a pre-built index. Omitting this call causes `BM25BuildError("BM25 index not loaded, call load() first")` on the first query. `load()` is NOT called during ingest (the builder path calls `build()` instead).

### 1.6 Session strategy

**Full-pipeline mode** — use `create_session`:
```python
session = create_session(
    ckb_ids=[benchmark_ckb_id],
    answer_mode="long",
    ckb_config=ckb_config.runtime,   # dict
    rag_config=rag_config,            # RAGConfig dataclass
)
```
> **Note**: `create_session`'s type annotation reads `rag_config: dict` but the implementation uses `rag_config.models` (dataclass attribute access — see `session.py:173`). Pass the `RAGConfig` dataclass. The `dict` type annotation is a known inconsistency in the production code that will be corrected in a future refactor.

One fresh session per item. Step 9 (session persistence) writes to the benchmark CKB's SQLite — acceptable since benchmark CKBs are throwaway.

**Retrieval-only mode** — build `SessionState` directly (bypass `create_session`):
```python
from src.rag.models.schemas import SessionState, LastTurnAnchors
from datetime import datetime, timezone
import uuid

now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
session = SessionState(
    session_id=str(uuid.uuid4()),
    ckb_ids=[benchmark_ckb_id],
    answer_mode="long",
    topic_stack=[],
    entity_registry=[],
    last_turn_anchors=LastTurnAnchors(
        last_cited_chunk_ids=[],
        last_cited_doc_ids=[],
        last_outline=None,
    ),
    turn_count=0,
    created_at=now,
    last_updated_at=now,
)
```
Session is never persisted. Rationale: `create_session` fires an Ollama HTTP check that would fail when Ollama is not running (see §1.5).

Also build the keep_alive override dict once per dataset run (not per item) and reuse it:
```python
runtime_ro = {
    **ckb_config.runtime,
    "embedding": {
        **ckb_config.runtime.get("embedding", {}),
        "query_keep_alive": eval_config["retrieval_only_keep_alive"],  # "-1" keeps model loaded; embed_query skips eviction wait for non-"0" values
    },
}
```

### 1.7 Crash safety requirements (mandatory for runner)

The runner MUST implement all three:

1. **Per-item JSONL append + flush**: after every `answer_query()` or retrieval-only call, immediately `json.dumps(result_row)` + `\n` + `file.flush()`. Never buffer in memory.
2. **Resume from checkpoint**: on startup, load existing `results.jsonl`, collect completed item IDs, skip those items in the loop.
3. **Per-item exception isolation**: wrap every item in `try/except Exception`. On failure: write an error row (`{"id": ..., "error": str(e), "status": "failed"}`) to JSONL, log the exception, continue to next item.

### 1.8 Ollama health check

**Full-pipeline mode only.** The runner checks Ollama liveness every `ollama_health_check_interval` queries (configurable, default 25). Health check: `GET /api/tags` with 10s timeout. Not called in retrieval-only mode.

On failure: wait with exponential backoff (5s, 10s, 20s, 40s, up to 5 minutes total). If still failing after 5 minutes: flush results, write `run_interrupted.json` with last completed item ID, raise `OllamaUnreachableError` and exit cleanly.

### 1.9 Gold ID mapping

BEIR qrels reference document-level IDs. Our system operates at chunk level. Mapping chain:

```
BEIR doc_id
  → canonical_url = f"beir://{dataset_name}/{doc_id}"  (from dataset_manifest.json)
  → source row in SQLite (WHERE canonical_url = ?)
  → chunk rows in SQLite (WHERE source_id = source.id)
  → chunk_ids (for retrieval metric comparison)
```

A retrieved chunk is "relevant" if its root doc maps to a qrel-positive BEIR doc_id.

For HotpotQA: gold is at supporting-paragraph level. Gold chunk IDs are those chunks whose parent doc maps to a gold supporting paragraph's article title.

### 1.9a Reverse-lookup helper: chunk_id → dataset doc_id

The runner needs to map retrieved chunk IDs back to dataset-level doc IDs for metric computation. This helper lives in `runner.py`:

```python
def _chunk_ids_to_dataset_doc_ids(
    chunk_ids: List[str],
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],  # canonical_url → dataset_doc_id (inverted manifest)
) -> List[str]:
    """Map chunk_ids → canonical_urls via SQLite, then → dataset doc_ids via inverted manifest.

    Returns doc_ids in the same order as chunk_ids (deduped, insertion-order preserved).
    """
    if not chunk_ids:
        return []
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"""
        SELECT c.chunk_id, s.canonical_url
        FROM chunk c
        JOIN doc d ON d.doc_id = c.doc_id
        JOIN source s ON s.source_id = d.source_id
        WHERE c.chunk_id IN ({placeholders})
        """,
        chunk_ids,
    ).fetchall()
    chunk_to_url = {row["chunk_id"]: row["canonical_url"] for row in rows}
    seen = {}
    for cid in chunk_ids:
        url = chunk_to_url.get(cid)
        if url and url in doc_id_map_inv:
            did = doc_id_map_inv[url]
            if did not in seen:
                seen[did] = None
    return list(seen.keys())
```

**`doc_id_map_inv`** is built once per dataset run by inverting `dataset_manifest.json`'s `doc_id_map`:
```python
doc_id_map_inv = {v: k for k, v in manifest["doc_id_map"].items()}
# e.g. {"beir://beir_scifact/1": "1", "beir://beir_scifact/2": "2", ...}
```
This is computed by the caller before calling `run_benchmark` and passed in via the `run_benchmark` signature (add `doc_id_map_inv: Dict[str, str]` as a parameter).

### 1.10 Dataset size caps

| Dataset | Mode | Corpus docs | Test/eval queries | Generation? |
|---------|------|-------------|-------------------|-------------|
| BEIR SciFact | Retrieval-only | 5,183 (full) | 300 (full) | No |
| BEIR NFCorpus | Retrieval-only | 3,633 (full) | 323 (full) | No |
| BEIR FIQA | Retrieval-only | 57,638 (full) | 648 (full) | No |
| BEIR TREC-COVID | Retrieval-only | 171,332 (full) | 50 (full) | No |
| HotpotQA | Full pipeline | Supporting docs (distractor-dev set) | 1,000 (capped) | Yes + DeepEval |
| LegalBench-RAG | Full pipeline | Format-dependent (verified at download) | Up to 500 (capped) | Yes + DeepEval |

BEIR uses full corpora so nDCG@10 numbers are comparable to published leaderboards.

> **Scale note — TREC-COVID**: ADR-0001 D3 documents a ~100K-chunk soft ceiling for Qdrant local and SQLite. TREC-COVID's 171,332 docs (predominantly PubMed abstracts, ~1–2 chunks each) will produce ~171K–340K chunks, exceeding this ceiling. **This is accepted**: TREC-COVID runs retrieval-only (no Ollama), the 50-query eval set is tiny, and the ingest is a one-time overnight operation where degraded Qdrant-local throughput is tolerable. nDCG@10 correctness is unaffected by Qdrant performance degradation. Do not add a corpus cap — it would make the numbers incomparable to published leaderboards.

### 1.11 DeepEval integration constraints

- Only applies to full-pipeline runs (HotpotQA, LegalBench-RAG)
- Uses the same `qwen2.5:7b-instruct` model as the generation step — no second model loaded
- Runs **sequentially**: generate → judge → write result → next item. Never concurrent.
- Three metrics only: answer relevance, faithfulness, contextual precision
- Judge calls use `keep_alive: "0"` so VRAM is freed before next item's embed step
- DeepEval is configured as a custom `DeepEvalBaseLLM` subclass backed by Ollama `/api/generate`
- `OllamaJudge` must implement **both** `generate(prompt: str) -> str` (sync) and `a_generate(prompt: str) -> str` (async) — DeepEval >=1.4.0 calls `a_generate` internally; implement it as `return self.generate(prompt)` to reuse the sync path

---

## 2. Directory Structure

```
eval/
  datasets/              # Downloaded benchmark data (gitignored if large)
    beir/
      scifact/
        corpus.jsonl
        queries.jsonl
        qrels/test.tsv
      nfcorpus/...
      fiqa/...
      trec-covid/...
    hotpotqa/
      hotpot_dev_distractor_v1.json
    legalbench_rag/
      (format TBD at download, verified in CP-B01)
  runs/                  # One folder per benchmark run (gitignored)
    2026-04-03_beir_baseline/
      results.jsonl
      summary.json
      eval_config_snapshot.yaml
      dataset_manifest.json
      progress.json
  reports/               # Human-readable outputs (not gitignored)
    2026-04-03_beir_baseline.md
    2026-04-03_beir_baseline_summary.json

src/rag/eval/
  __init__.py
  models.py              # BenchmarkItem, BenchmarkResult dataclasses
  bulk_loader.py         # Text → chunk → embed → index, bypasses URL fetcher
  runner.py              # Phase B evaluation loop
  metrics_retrieval.py   # nDCG@k, Recall@k, MRR, Precision@k
  metrics_grounding.py   # Citation validity, false-refusal, cited-in-retrieved
  metrics_answer.py      # Exact match, token overlap, keyword coverage
  semantic_deepeval.py   # DeepEval Ollama judge (answer relevance, faithfulness, contextual precision)
  report.py              # results.jsonl → Markdown + JSON summary
  adapters/
    __init__.py
    beir_adapter.py      # Universal BEIR adapter (all 4 datasets)
    hotpotqa_adapter.py  # HotpotQA distractor-dev adapter
    legalbench_rag_adapter.py  # LegalBench-RAG adapter

scripts/
  download_benchmarks.py  # One-time online download of all datasets
```

---

## 3. Configuration: eval_config.yaml

Location: `config/eval_config.yaml`

```yaml
eval_config_v1:
  # Models — must match rag_config.yaml
  embedding_model: "snowflake-arctic-embed2:568m"
  generation_model: "qwen2.5:7b-instruct"
  reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"

  # Pipeline features
  reranker_enabled: true
  graph_expansion_enabled: true    # enabled; has no effect until graph edges are built for benchmark CKBs
                                   # CP-B02 does not build edges — a future CP will add edge extraction
                                   # to the benchmark ingest pipeline, at which point this activates

  # VRAM sequencing overrides
  retrieval_only_keep_alive: "-1"   # embed model stays loaded for BEIR retrieval runs
  # Note: full-pipeline VRAM sequencing (embed eviction before generation) is owned by
  # the production answer_query() pipeline via rag_config.yaml embed_keep_alive.
  # Do NOT add a benchmark override here — it would conflict with the production value.

  # Runner safety
  ollama_health_check_interval: 25  # check every N queries
  ollama_health_check_timeout_s: 10
  ollama_max_wait_s: 300            # 5 minutes before aborting

  # Benchmark CKBs
  ckb_ids:
    beir_scifact: "bench_beir_scifact_v1"
    beir_nfcorpus: "bench_beir_nfcorpus_v1"
    beir_fiqa: "bench_beir_fiqa_v1"
    beir_treccovid: "bench_beir_treccovid_v1"
    hotpotqa: "bench_hotpotqa_v1"
    legalbench_rag: "bench_legalbench_rag_v1"

  # Dataset caps
  hotpotqa_query_cap: 1000
  legalbench_query_cap: 500

  # Retrieval metrics k values
  retrieval_k_values: [1, 5, 10, 100]

  # Ingest batch sizes (for bulk loader)
  embed_batch_size: 32              # matches existing embed_chunks default
  doc_ingest_batch: 200             # docs per bulk_loader accumulation window before SQLite commit + Qdrant upsert

  # DeepEval
  deepeval_enabled: true
  deepeval_judge_model: "qwen2.5:7b-instruct"  # same as generation model, sequential

  # Eval order (for overnight run)
  eval_order:
    - beir_scifact
    - beir_nfcorpus
    - beir_fiqa
    - beir_treccovid
    - legalbench_rag
    - hotpotqa
```

The runner reads this file at startup and snapshots it to `eval/runs/{run_id}/eval_config_snapshot.yaml`. The snapshot is immutable for the duration of the run.

**Loading pattern** (all scripts that read `eval_config.yaml`):
```python
import yaml
with open("config/eval_config.yaml") as f:
    eval_config = yaml.safe_load(f)["eval_config_v1"]
# Now eval_config["ollama_health_check_interval"] etc. are direct key accesses.
```
The top-level `eval_config_v1:` key is always unwrapped. Never use the raw `yaml.safe_load` result directly.

---

## 4. Data Schemas

### 4.1 BenchmarkItem

```python
@dataclass
class BenchmarkItem:
    id: str                      # Stable: f"{dataset_name}_{query_id}"
    dataset_name: str            # "beir_scifact" | "hotpotqa" | "legalbench_rag"
    query: str                   # Raw query text
    category: str                # "lookup" | "multi_hop" | "comparison" | "legal"
    expected_answer: Optional[str]        # None for retrieval-only items
    gold_doc_ids: List[str]      # BEIR/dataset doc IDs (not our internal IDs)
    answerable: bool             # False → expected not-found behavior
    metadata: Dict[str, Any]     # Dataset-specific fields
```

`id` must be stable across runs (derived from dataset + query_id, not list position). This is required for resume-from-checkpoint.

### 4.2 BenchmarkResult

```python
@dataclass
class BenchmarkResult:
    id: str                        # matches BenchmarkItem.id
    dataset_name: str
    query: str
    status: str                    # "ok" | "failed" | "skipped"
    error: Optional[str]           # populated when status == "failed"

    # Retrieval
    retrieved_chunk_ids: List[str]
    retrieved_doc_ids: List[str]   # mapped from chunk_ids via manifest
    retrieval_scores: Dict[str, float]   # {"recall@10": 0.8, "ndcg@10": 0.72, ...}

    # Answer (full-pipeline only, None for retrieval-only)
    actual_answer: Optional[str]
    verification_status: Optional[str]   # from TurnResult.verified.status
    cited_chunk_ids: Optional[List[str]]
    context_chunk_ids: Optional[List[str]]  # same as cited_chunk_ids; from citation_index, not bundle.evidence_blocks — see CP-B03 note
    grounding_scores: Optional[Dict[str, float]]
    semantic_scores: Optional[Dict[str, float]]   # DeepEval output
    answer_scores: Optional[Dict[str, float]]     # {"exact_match": float, "token_f1": float, "keyword_coverage": float}
                                                  # full-pipeline only (requires expected_answer); None for retrieval-only or unanswerable items

    # PRD1 + PRD2 quality signals (full-pipeline only, None for retrieval-only)
    has_degraded_evidence: Optional[bool]   # from TurnResult.verified.has_degraded_evidence
    verifier_citation_density: Optional[float]  # from TurnResult.verified.citation_density
    # = fraction of factual sentences with ≥1 citation (the verifier's own measure)
    # Named "verifier_citation_density" to distinguish from grounding_scores["citation_density"]
    # which measures citation count per 100 words (see metrics_grounding.py)

    # Timings (ms)
    # full-pipeline: from TurnResult.step_timings_ms — keys: "understand", "plan", "retrieve",
    #                "rerank", "notfound", "package", "generate", "verify"
    # retrieval-only: measured by _run_item — keys: "understand", "plan", "retrieve", "rerank", "total"
    timings: Dict[str, int]
    total_ms: int
```

### 4.3 Run manifest

`dataset_manifest.json` (one per dataset per run):

```json
{
  "dataset_name": "beir_scifact",
  "ckb_id": "bench_beir_scifact_v1",
  "corpus_size": 5183,
  "query_count": 300,
  "embedding_model": "snowflake-arctic-embed2:568m",
  "ingest_completed_at": "2026-04-03T22:15:00",
  "doc_id_map": {
    "1": "beir://beir_scifact/1",
    "2": "beir://beir_scifact/2"
  }
}
```

`doc_id_map` is the BEIR doc_id → canonical_url mapping. Required for qrel resolution.

---

## 5. Checkpoints

### CP-B01 — Foundation

**Goal**: Everything needed before any code runs. All subsequent CPs assume this is done.

**Files created**:
- `config/eval_config.yaml` — as per §3
- `src/rag/eval/__init__.py`
- `src/rag/eval/models.py` — `BenchmarkItem`, `BenchmarkResult` dataclasses per §4
- `src/rag/eval/adapters/__init__.py`
- `scripts/download_benchmarks.py` — downloads all 6 datasets to `eval/datasets/`
- `eval/datasets/.gitkeep`, `eval/runs/.gitkeep`, `eval/reports/.gitkeep`

**`pyproject.toml` update** (do this before any other CP-B01 work):

Add an `eval` optional dependency group alongside the existing `dev` group:
```toml
[project.optional-dependencies]
eval = [
    "beir>=1.0.0",          # verify exact current version on PyPI at install time
    "deepeval>=1.4.0,<2.0.0",
    "datasets>=2.0.0",
]
```
Install with the ADR-0002 pattern: `pip install --no-deps "beir>=1.0.0" "deepeval>=1.4.0,<2.0.0" "datasets>=2.0.0"`.

> **Version note**: The `beir` package on PyPI is at <2.0.0. Verify the exact current version with `pip index versions beir` and update the constraint to match. The acceptance test below will fail immediately if the version constraint is wrong.

**download_benchmarks.py** requirements:
- Downloads via `datasets` (HuggingFace) or direct URL depending on dataset
- BEIR: use `beir` pip package which handles download + format
- HotpotQA: download `hotpot_dev_distractor_v1.json` from the official URL
- LegalBench-RAG: verify format after download, record schema in a `eval/datasets/legalbench_rag/FORMAT.md` note
- Write a `eval/datasets/download_manifest.json` recording: dataset name, download date, source URL, file sizes, file checksums (SHA256)
- Script is idempotent: skips already-downloaded datasets

**`models.py` also exports two serialization helpers** (used by adapters and eval scripts):
```python
def benchmark_item_to_jsonl_line(item: BenchmarkItem) -> str:
    """Serialize BenchmarkItem to a JSON line using dataclasses.asdict()."""
    import dataclasses, json
    return json.dumps(dataclasses.asdict(item))

def load_jsonl(path: str) -> List[BenchmarkItem]:
    """Deserialize a .jsonl file of BenchmarkItem dicts back into BenchmarkItem objects.
    Each line is a JSON object; reconstruct via BenchmarkItem(**json.loads(line)).
    Skips blank lines. Raises on malformed JSON.
    """
    import json
    items = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(BenchmarkItem(**json.loads(line)))
    return items
```
`load_jsonl` is imported directly from `src.rag.eval.models` at every call site.

**Acceptance test**:
- `python scripts/download_benchmarks.py --verify` exits 0 and prints checksums for all datasets
- `from src.rag.eval.models import BenchmarkItem, BenchmarkResult, load_jsonl` imports without error
- `BenchmarkItem` and `BenchmarkResult` have all fields per §4
- Round-trip test: `load_jsonl` on a file written with `benchmark_item_to_jsonl_line` returns identical `BenchmarkItem` objects

---

### CP-B02 — Bulk-Text Loader

**Goal**: Ingest benchmark documents (plain text JSON) into a benchmark CKB without going through the URL fetcher.

**Files created**:
- `src/rag/eval/bulk_loader.py`

**bulk_loader.py interface**:

```python
def bulk_load_documents(
    documents: List[Dict[str, str]],   # [{"doc_id": str, "title": str, "text": str, "canonical_url": str}]
    ckb_id: str,
    dataset_name: str,
    ckb_config: CKBConfig,
    conn: sqlite3.Connection,
    bm25_store: BM25Store,
    qdrant_store: QdrantStore,
    ingest_run_id: str,               # caller creates this before calling (see orchestration below)
) -> Dict[str, str]:
    """Ingest documents into benchmark CKB. Returns doc_id → canonical_url mapping."""
```

`canonical_url` is constructed by the adapter (not here) and passed in each document dict. The caller creates `ingest_run_id` once per dataset (e.g. `f"bench_{dataset_name}_{date}"`) and inserts an `ingest_run` row before calling this function.

**Internal pipeline** (reuses existing modules, no new logic):
1. For each document: read `canonical_url = doc["canonical_url"]` — the adapter pre-built it.
2. Insert the source record and derive IDs:
   ```python
   source_id = generate_source_id(canonical_url)
   now = datetime.now(timezone.utc).isoformat()
   conn.execute("""
       INSERT INTO source (source_id, ckb_id, ingest_run_id, url_original,
                           canonical_url, url_final, domain, status)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)
   """, (source_id, ckb_id, ingest_run_id, canonical_url, canonical_url,
         canonical_url, dataset_name, "completed"))
   doc_id = generate_doc_id(source_id, version=1)
   ```
   > **Do NOT call `ops_source.insert_source`** — it calls `conn.commit()` internally on every row. Use `conn.execute()` directly (as shown) so the commit can be batched with doc and chunk writes.

2b. Insert the doc row (required by `chunk.doc_id` FK — bulk_loader skips parse/quality steps but still needs this row):
   ```python
   import json as _json
   conn.execute("""
       INSERT INTO doc (doc_id, source_id, ckb_id, version, active, title,
                        language, doc_type, parser_used, ocr_used,
                        quality_tier, quality_score, quality_signals_json)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
   """, (doc_id, source_id, ckb_id, 1, True, doc.get("title") or "",
         "en", "article", "bulk_loader", False,
         "OK", 1.0, _json.dumps({})))
   ```
   > **Do NOT call `ops_doc.insert_doc`** — it also calls `conn.commit()` internally. Use `conn.execute()` directly. `quality_tier="OK"` is uppercase — the production convention; the retriever normalises to `"nominal"` at query time.
3. Construct two `DocumentElement` objects from the raw fields — benchmark text is pre-cleaned, so `normalize_text` is skipped:
   ```python
   elements = [
       DocumentElement(element_id=0, element_type="Title", text=doc["title"], metadata={}),
       DocumentElement(element_id=1, element_type="NarrativeText", text=doc["text"], metadata={}),
   ]
   ```
4. Call `chunk_document(elements, doc_id, ckb_id, config=ckb_config, url_final=canonical_url)` → `chunks`
5. Call `chunks, _report = validate_chunks(chunks, ckb_config)`, then call `deduplicate_chunks(chunks, ckb_config.runtime)` — this mutates `chunk.duplicate_of_chunk_id` **in-place** on the `chunks` list and returns a `DedupResult` with count stats only (no `.canonical_chunks` attribute).
6. Accumulate the full `chunks` list (including dup-flagged chunks — they must reach SQLite with their flags set) across `doc_ingest_batch` documents, then:
   ```python
   from ..index.metadata_denorm import denormalize_metadata

   # ckb_base is derived once at function entry (before the per-doc loop):
   #   ckb_base = _resolve_ckb_base(ckb_config.runtime)
   # It is used here for storage_base and in the final-flush block below.

   # Insert ALL chunks to SQLite (including dup-flagged/boilerplate — flags are columns)
   # bulk_insert_chunks commits internally (source + doc rows from steps 2/2b are in the same
   # implicit transaction and are committed here too — no separate conn.commit() needed).
   bulk_insert_chunks(conn, accumulated_chunks, storage_base=ckb_base / ckb_id / "chunks")

   # REQUIRED: copy doc-level fields (quality_tier, quality_score, url_final, token_estimate, etc.)
   # into chunk.metadata_json so Qdrant payload has all 17 fields (ADR-0004 D1).
   # Must run AFTER bulk_insert_chunks (source + doc rows committed above, now readable) and
   # BEFORE embed_chunks. denormalize_metadata reads source/doc from SQLite, updates
   # chunk.metadata_json in-place on the ChunkRecord objects, AND persists to SQLite (own commit).
   denormalize_metadata(conn, accumulated_chunks)

   # Embed only non-dup, non-boilerplate chunks (embed_chunks skips flagged ones internally)
   chunks_with_vectors = embed_chunks(accumulated_chunks, ckb_config.runtime)

   # Upsert embedded chunks to Qdrant
   qdrant_store.upsert(chunks_with_vectors)

   accumulated_chunks.clear()
   ```
   After the per-document loop, flush any remaining partial batch before building the BM25 index:
   ```python
   # Final flush — handles the last partial batch (corpus size is rarely a multiple of doc_ingest_batch)
   if accumulated_chunks:
       bulk_insert_chunks(conn, accumulated_chunks, storage_base=ckb_base / ckb_id / "chunks")
       denormalize_metadata(conn, accumulated_chunks)
       chunks_with_vectors = embed_chunks(accumulated_chunks, ckb_config.runtime)
       qdrant_store.upsert(chunks_with_vectors)
       accumulated_chunks.clear()
   ```
7. After ALL documents for the dataset have been processed and inserted to SQLite, build the BM25 index once:
   ```python
   bm25_store.build(conn)
   ```
   **Do NOT call `bm25_store.build(conn)` inside the batch loop** — `BM25Store` has no incremental `add_chunks` method; it only supports a full rebuild from SQLite. Calling it per-batch would be wasteful and incorrect (each rebuild would overwrite the previous one covering only the current batch's chunks).
8. Return `{doc["doc_id"]: doc["canonical_url"]}` mapping for manifest — trivially built from the input dicts

**What is explicitly NOT included**:
- No URL fetching
- No HTML/PDF parsing
- No OCR
- No graph building (benchmark CKBs are retrieval-only structures — no edge extraction needed)
- No boilerplate suppression (benchmark text is pre-cleaned)
- No `normalize_text` call — `chunk_document` receives `element.text` directly. Because no normalization step runs, the chunker sets `ChunkRecord.text_raw = ChunkRecord.text_norm = element.text`. This is acceptable because benchmark text (BEIR, HotpotQA, LegalBench-RAG) is already clean UTF-8; NFKC normalization has no visible effect.

**Error handling**: If a single document fails (bad text, embed error), log it, record it in a `failed_docs` list, and continue. Raise only if >10% of documents in a batch fail.

**Acceptance test**:
- Ingest 10 BEIR SciFact documents into a test CKB
- Verify chunk count > 0 in SQLite
- Verify Qdrant point count ≤ chunk count (equal unless within-doc near-duplicate chunks exist; `embed_chunks` skips dup-flagged chunks per ADR-0004 D7)
- Verify returned `doc_id_map` has 10 entries with correct `beir://` prefix

---

### CP-B03 — Runner

**Goal**: The core evaluation loop. Per-item safety, JSONL write, resume, health check.

**Files created**:
- `src/rag/eval/runner.py`

**runner.py interface**:

```python
def run_benchmark(
    items: List[BenchmarkItem],
    mode: str,                    # "retrieval_only" | "full_pipeline"
    ckb_id: str,                  # CKB ID for this dataset run; used by _run_item for create_session and bm25_stores lookup
    ckb_config: CKBConfig,
    rag_config: RAGConfig,
    eval_config: dict,
    run_dir: Path,                # eval/runs/{run_id}/
    bm25_stores: Dict[str, BM25Store],   # keyed by ckb_id; caller initializes once per dataset
    qdrant_store: QdrantStore,
    conn: sqlite3.Connection,
    doc_id_map_inv: Dict[str, str],      # canonical_url → dataset_doc_id; built from manifest
    ckb_base: Path,                      # from _resolve_ckb_base(ckb_config.runtime); passed to _load_chunk_texts for file-stored chunk handling
) -> List[BenchmarkResult]:
```

Callers (`run_beir_eval.py`, etc.) initialize `bm25_stores`, `qdrant_store`, and `conn` once per dataset before calling `run_benchmark`, then pass them in. This mirrors the `answer_query` pattern exactly.

The caller also writes `eval_config_snapshot.yaml` to `run_dir` before calling `run_benchmark`.

**Startup sequence**:
1. Scan `run_dir/results.jsonl` for completed item IDs → build `completed_ids` set
2. Filter `items` to exclude `completed_ids` (resume logic)
3. Open `run_dir/results.jsonl` in append mode

**Per-item loop**:
```
# For retrieval-only: build runtime_ro once before the loop (per §1.6); _run_item builds SessionState directly
# For full-pipeline: runtime_ro is unused; create_session is called inside _run_item

failed_count = 0
total = len(remaining_items)
for i, item in enumerate(remaining_items):
    # Ollama health check only in full-pipeline mode (retrieval-only has no Ollama calls)
    if mode == "full_pipeline" and i % eval_config["ollama_health_check_interval"] == 0:
        ollama_host = ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434")
        _check_ollama_health(eval_config, ollama_host)   # raises OllamaUnreachableError on timeout
    try:
        result = _run_item(item, mode, ckb_id, ckb_config, rag_config, eval_config,
                           bm25_stores, qdrant_store, conn,
                           doc_id_map_inv, runtime_ro, judge, ckb_base)
    except Exception as e:
        result = BenchmarkResult(
            id=item.id,
            dataset_name=item.dataset_name,
            query=item.query,
            status="failed",
            error=str(e),
            retrieved_chunk_ids=[],
            retrieved_doc_ids=[],
            retrieval_scores={},
            actual_answer=None,
            verification_status=None,
            cited_chunk_ids=None,
            context_chunk_ids=None,
            grounding_scores=None,
            semantic_scores=None,
            answer_scores=None,
            has_degraded_evidence=None,
            verifier_citation_density=None,
            timings={},
            total_ms=0,
        )
        failed_count += 1
    _append_result(results_file, result)    # json.dumps + \n + flush
    _update_progress(run_dir, i + 1, total, failed_count)
```

`runtime_ro` is built before the loop:
```python
runtime_ro = {
    **ckb_config.runtime,
    "embedding": {
        **ckb_config.runtime.get("embedding", {}),
        "query_keep_alive": eval_config["retrieval_only_keep_alive"],  # "-1" keeps model loaded; skips eviction wait
    },
}
```
`judge` is an `OllamaJudge` instance (or `None` for retrieval-only) built before the loop.

**`_run_item` for retrieval-only**:
1. Build `SessionState` directly using the pattern in §1.6 (NOT `create_session`). Use the pre-built `runtime_ro` dict from the caller (built once per dataset run per §1.6, not per item).
2. Call understand → plan → retrieve (with `runtime_ro`) → rerank
3. Extract chunk IDs from `evidence.evidence[*].chunk_id`
4. Map chunk IDs → dataset doc IDs using `_chunk_ids_to_dataset_doc_ids(chunk_ids, conn, doc_id_map_inv)` (see §1.9a)
5. Compute per-item retrieval metrics (adapter stores per-item qrels in `item.metadata["qrels"]` — no extra parameter needed):
   ```python
   item_qrels = item.metadata.get("qrels", {})   # {doc_id: relevance_score}
   result.retrieval_scores = compute_retrieval_scores(
       retrieved_doc_ids, item_qrels, eval_config["retrieval_k_values"]
   )
   ```
6. Return `BenchmarkResult` with retrieval fields populated, answer fields `None`

**`_run_item` for full-pipeline**:

> **Note on `retrieval_scores`**: Full-pipeline datasets (HotpotQA, LegalBench-RAG) do not have TREC-style qrels per query. `compute_retrieval_scores` is NOT called; `BenchmarkResult.retrieval_scores` is left as `{}` for these items. `aggregate_retrieval_scores` skips results with empty `retrieval_scores`, so no crash or distortion occurs. `report.py` only renders the Retrieval Summary Table for BEIR datasets (those with non-empty `retrieval_scores`).

1. `session = create_session(ckb_ids=[ckb_id], answer_mode="long", ckb_config=ckb_config.runtime, rag_config=rag_config)`
2. Call `answer_query(raw_text, session, ckb_config, rag_config, bm25_stores, qdrant_store, conn)` → `TurnResult`
3. Extract all fields from `TurnResult` into `BenchmarkResult`:
   - `actual_answer` = `turn.verified.final_text`  ← **required; without this DeepEval never fires**
   - `retrieved_chunk_ids` = `[e.chunk_id for e in turn.evidence.evidence]`
   - `retrieved_doc_ids` = `_chunk_ids_to_dataset_doc_ids(retrieved_chunk_ids, conn, doc_id_map_inv)` (see §1.9a)
   - `cited_chunk_ids` = `[e.chunk_id for e in turn.bundle.citation_index]` — chunks the model actually cited; `ContextBundle.citation_index` is `List[CitationEntry]` where `CitationEntry` has fields `citation_id: str` (e.g. "D1.C1"), `chunk_id: str`, `doc_id: str` (see `src/rag/models/schemas.py`); same source as `session.py` `update_session` uses; `VerifiedAnswerResult` does NOT have a `cited_chunk_ids` field
   - `context_chunk_ids` = `cited_chunk_ids`  — set to the same list; see note below
   - `verification_status` = `turn.verified.status`
   - `has_degraded_evidence` = `turn.verified.has_degraded_evidence`
   - `verifier_citation_density` = `turn.verified.citation_density`  (fraction of factual sentences with ≥1 citation — the verifier's own measure)
   - `timings` = `turn.step_timings_ms`
   - `total_ms` = `sum(turn.step_timings_ms.values())`
3b. Compute grounding scores (always, even when answer is "not found"):
   ```python
   from ..eval.metrics_grounding import compute_grounding_scores
   result.grounding_scores = compute_grounding_scores(result, item)
   ```
3c. Compute answer scores (only when expected answer exists):
   ```python
   if item.expected_answer:
       from ..eval.metrics_answer import compute_answer_scores
       result.answer_scores = compute_answer_scores(result.actual_answer or "", item.expected_answer)
   ```
4. Optionally run DeepEval judge (if `eval_config["deepeval_enabled"]` and `result.actual_answer`):
   ```python
   context_texts = _load_chunk_texts(result.cited_chunk_ids, conn, ckb_base)
   result.semantic_scores = compute_semantic_scores(
       item.query, result.actual_answer, item.expected_answer,
       context_texts, judge
   )
   ```
5. Return populated `BenchmarkResult`

> **Note on `context_chunk_ids`**: `turn.bundle.citation_index` contains **all chunks packaged into the prompt as `D#.C#` addressable evidence** (built in `packager.py` from every chunk that fit within the token budget), not only those the model's output text actually cited. Therefore `cited_chunk_ids` here means "evidence chunks made available to the model", not "chunks the model's output text references." The verifier's `citation_density` field (CP-PRD2) is the correct measure of actual in-text citation coverage. Because both `cited_chunk_ids` and `context_chunk_ids` are derived from `citation_index`, they are always identical values — this is why `citation_validity_rate` is always 1.0 for successful pipeline runs (documented in `metrics_grounding.py`). The two fields are kept separate for forward-compatibility if the verifier later exposes a post-revision cited set distinct from the packaged set. Do not attempt to derive `context_chunk_ids` from `bundle.evidence_blocks` — the field semantics are intentionally evidence-index-scoped.

**`_load_chunk_texts`** (private helper, lives in `runner.py`):

```python
def _load_chunk_texts(
    chunk_ids: List[str],
    conn: sqlite3.Connection,
    ckb_base: Path,
) -> List[str]:
    """Return text_norm for each chunk_id in input order. Missing IDs return empty string.

    Handles both inline storage (text_norm column) and file-path storage (text_norm_path column).
    Benchmark chunks are always inline (max chunk ~3200 chars < inline_max_chars 10000) but
    this is defensive for robustness.
    """
    if not chunk_ids:
        return []
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"SELECT chunk_id, text_norm, text_norm_path FROM chunk WHERE chunk_id IN ({placeholders})",
        chunk_ids,
    ).fetchall()
    text_map = {}
    for row in rows:
        if row["text_norm_path"]:
            text_map[row["chunk_id"]] = (ckb_base / row["text_norm_path"]).read_text(encoding="utf-8")
        else:
            text_map[row["chunk_id"]] = row["text_norm"] or ""
    return [text_map.get(cid, "") for cid in chunk_ids]
```

**`_check_ollama_health`**:

```python
def _check_ollama_health(eval_config: dict, ollama_host: str) -> None:
    """Check Ollama liveness. Raises OllamaUnreachableError after ollama_max_wait_s."""
```

- `ollama_host` is passed by the caller (derived from `ckb_config.runtime["embedding"]["host"]` — the same host used by `embed_query`). Callers that already have `ckb_config` available pass `ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434")`.
- At the call site in the runner loop: `_check_ollama_health(eval_config, ckb_config.runtime.get("embedding", {}).get("host", "http://localhost:11434"))`.
- Calls `GET {ollama_host}/api/tags` with `eval_config["ollama_health_check_timeout_s"]` second timeout.
- On failure: exponential backoff starting at 5s, doubling each attempt (5s, 10s, 20s, 40s, 40s, …), repeating the 40s interval until `ollama_max_wait_s` cumulative wait is exhausted. Total attempts = as many as fit within `ollama_max_wait_s`.
- If still failing after `ollama_max_wait_s`: flush results file, write `run_dir/run_interrupted.json` with last completed item ID, raise `OllamaUnreachableError`.

**`_update_progress`** writes `progress.json`:
```json
{
  "completed": 150,
  "total": 1000,
  "last_item_id": "hotpotqa_5b8d18...",
  "elapsed_s": 3600,
  "estimated_remaining_s": 20000,
  "failed_count": 2
}
```

**Acceptance test**:
- Run 5 mock items with mode="retrieval_only"
- Crash (simulate) after item 3
- Restart runner — verify items 1-3 are skipped, items 4-5 are run
- Verify `results.jsonl` has 5 lines, all with `status != null`
- Run 3 mock items, make item 2 raise an exception → verify item 2 has `status="failed"`, items 1 and 3 have `status="ok"`

---

### CP-B04 — Deterministic Metrics

**Goal**: All metrics that don't require a language model judge.

**Files created**:
- `src/rag/eval/metrics_retrieval.py`
- `src/rag/eval/metrics_grounding.py`
- `src/rag/eval/metrics_answer.py`

#### metrics_retrieval.py

Input: `retrieved_doc_ids: List[str]`, `gold_qrels: Dict[str, int]`, `k_values: List[int]`

Functions:
```python
def recall_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float
def precision_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float
def mrr(retrieved: List[str], gold: Dict[str, int]) -> float
def ndcg_at_k(retrieved: List[str], gold: Dict[str, int], k: int) -> float
```

- `gold` for all four functions is `Dict[str, int]` — `{doc_id: relevance_score}` from qrels (0, 1, or 2). `recall_at_k` and `precision_at_k` treat any score ≥ 1 as relevant. `mrr` takes the first doc_id in `retrieved` whose qrel score ≥ 1 and returns its reciprocal rank; 0.0 if none found.
- `ndcg_at_k` uses **graded** DCG gains — do NOT binarize relevance scores. Formula: `gain_i = (2^rel_i - 1) / log2(rank_i + 1)` where `rel_i` is the raw qrel score (0, 1, or 2) for the doc at rank `i`. iDCG is the ideal DCG computed from the gold dict sorted by descending score, truncated to k. This matches the BEIR leaderboard (TREC-standard nDCG). Binarizing would produce wrong numbers for NFCorpus and TREC-COVID which use scores 0/1/2.
- All functions are pure (no I/O), fully deterministic

Per-item aggregate (called inside `_run_item`):
```python
def compute_retrieval_scores(
    retrieved_doc_ids: List[str],
    gold_qrels: Dict[str, int],   # per-item: {doc_id: relevance_score} from item.metadata["qrels"]
    k_values: List[int],
) -> Dict[str, float]:
    # Returns {"recall@1": ..., "recall@10": ..., "ndcg@10": ..., "mrr": ..., ...}
```

Dataset-level aggregate (called by CP-B06 eval scripts after all items complete):
```python
def aggregate_retrieval_scores(
    results: List["BenchmarkResult"],
    k_values: List[int],
) -> Dict[str, float]:
    """Macro-average of per-item retrieval_scores across all non-failed results.
    Skips results with status != "ok" or empty retrieval_scores.
    """
    buckets: Dict[str, List[float]] = {}
    for r in results:
        if r.status != "ok" or not r.retrieval_scores:
            continue
        for key, val in r.retrieval_scores.items():
            buckets.setdefault(key, []).append(val)
    return {key: sum(vs) / len(vs) for key, vs in buckets.items() if vs}
```

#### metrics_grounding.py

Input: `BenchmarkResult` (after full-pipeline run)

Functions:
```python
def citation_validity_rate(result: BenchmarkResult) -> float
    # = |cited_chunk_ids ∩ context_chunk_ids| / |cited_chunk_ids|
    # Since cited_chunk_ids == context_chunk_ids (both from citation_index), this is always 1.0
    # for successful pipeline runs. Included for forward-compatibility when the verifier may
    # expose a post-revision cited set that differs from the bundled set.
    # Returns 1.0 if cited_chunk_ids is empty (vacuously valid — no citations, no invalid ones).

def cited_in_retrieved_rate(result: BenchmarkResult) -> float
    # = |cited_chunk_ids ∩ retrieved_chunk_ids| / |cited_chunk_ids|
    # "Did the model cite from the broader retrieved set at all?"
    # retrieved_chunk_ids = full reranked evidence list (TurnResult.evidence)
    # This catches hallucinated citations that aren't even in the retrieved set.
    # Returns 1.0 if cited_chunk_ids is empty (vacuously valid).

def false_refusal(result: BenchmarkResult, item: BenchmarkItem) -> bool
    # True if item.answerable=True AND verification_status="not_found"

def citation_count_per_100w(result: BenchmarkResult) -> float
    # = len(cited_chunk_ids) / max(1, word_count(actual_answer) / 100)
    # Measures citation density as a rate (citations per 100 words of answer)
    # Stored as grounding_scores["citation_count_per_100w"] — distinct from
    # BenchmarkResult.verifier_citation_density (fraction of sentences with ≥1 citation)
```

Aggregate function:
```python
def compute_grounding_scores(result: BenchmarkResult, item: BenchmarkItem) -> Dict[str, float]:
    """Returns all grounding metrics as floats in [0.0, 1.0].

    false_refusal is bool internally but converted to float (1.0 = refused, 0.0 = not refused)
    so grounding_scores is uniformly Dict[str, float] throughout the codebase.
    """
    return {
        "citation_validity": citation_validity_rate(result),
        "cited_in_retrieved": cited_in_retrieved_rate(result),
        "false_refusal": 1.0 if false_refusal(result, item) else 0.0,
        "citation_count_per_100w": citation_count_per_100w(result),
    }
```

Callers and `report.py` use `grounding_scores["false_refusal"] == 1.0` (not `True`) for failure bucket assignment.

#### metrics_answer.py

Input: `actual_answer: str`, `expected_answer: str`

Functions:
```python
def exact_match(actual: str, expected: str) -> bool
    # Normalize: lowercase, strip punctuation, collapse whitespace

def token_f1(actual: str, expected: str) -> float
    # F1 of token overlap between actual and expected (standard QA metric)

def keyword_coverage(actual: str, keywords: List[str]) -> float
    # fraction of keywords present in actual (case-insensitive)
```

Aggregate:
```python
def compute_answer_scores(actual: str, expected: str) -> Dict[str, float]:
    # Returns {"exact_match": ..., "token_f1": ..., "keyword_coverage": ...}
    # keyword_coverage: keywords are extracted from expected by whitespace-splitting and lowercasing
    # (no stopword removal). Passed to keyword_coverage(actual, keywords) as-is.
```

**Acceptance test** (unit tests, no Ollama):
- `ndcg_at_k(["a","b","c"], {"a":1,"d":1}, k=3)` → `0.6131`  (DCG@3 = (2^1-1)/log2(2) = 1.0; iDCG@3 from ideal order [a,d] = 1/log2(2) + 1/log2(3) = 1.0 + 0.6309 = 1.6309; nDCG@3 = 1.0/1.6309 ≈ 0.6131)
- `ndcg_at_k(["a","b","c"], {"a":2,"b":1}, k=3)` → graded test: DCG = (2^2-1)/log2(2) + (2^1-1)/log2(3) = 3.0 + 0.631 = 3.631; iDCG = same (ideal order is [a,b]); nDCG = 1.0 — assert 1.0
- `recall_at_k(["a","b","c"], {"a":1,"d":1}, k=3)` → 0.5  (first gold doc "a" is in retrieved; "d" is not)
- `mrr(["b","a","c"], {"a":1,"d":1})` → 0.5  (first relevant doc "a" is at rank 2; 1/2 = 0.5)
- `token_f1("the cat sat", "cat sat mat")` → known value
- `false_refusal` returns `True` only when `answerable=True` and status is "not_found"

---

### CP-B05 — BEIR Universal Adapter

**Goal**: One adapter that handles all 4 BEIR datasets (identical format).

**Files created**:
- `src/rag/eval/adapters/beir_adapter.py`

**BEIR format** (all 4 datasets are identical):
- `corpus.jsonl`: `{"_id": str, "title": str, "text": str, ...}`
- `queries.jsonl`: `{"_id": str, "text": str}`
- `qrels/test.tsv`: `query_id\tdoc_id\tscore` (tab-separated, score ∈ {0, 1, 2})

**Adapter interface**:
```python
def load_beir_dataset(
    dataset_name: str,              # "beir_scifact", "beir_nfcorpus", etc.
    data_dir: Path,                 # eval/datasets/beir/{short_name}/
) -> Tuple[List[Dict], List[BenchmarkItem]]:
    """Returns (documents, benchmark_items).
    
    documents: [{"doc_id": str, "title": str, "text": str, "canonical_url": str}] — for bulk_loader
              canonical_url = f"beir://{dataset_name}/{corpus_doc._id}"
    benchmark_items: List[BenchmarkItem] — for runner; per-item qrels embedded in item.metadata["qrels"]
    """
```

**BenchmarkItem construction from BEIR**:
- `id`: f"{dataset_name}_{query._id}"  — e.g. `beir_scifact_42` (no extra `beir_` prefix; `dataset_name` already contains it)
- `dataset_name`: e.g. "beir_scifact"
- `query`: query.text
- `category`: "lookup" (all BEIR items are lookup-style)
- `expected_answer`: `None` (retrieval-only)
- `gold_doc_ids`: from qrels — doc IDs with score ≥ 1
- `answerable`: `True` if len(gold_doc_ids) > 0
- `metadata`: `{"qrels": {doc_id: score for all qrels entries for this query}}`

**Ingest orchestration** (called by CLI, not by adapter):
```
1. load_beir_dataset(dataset_name, data_dir) → documents, items
2. Setup benchmark CKB — exact steps:
   a. ckb_base = ckb_config.ckb_base_dir
      # CKBConfig.from_dict() already calls _resolve_ckb_base() and stores the result in ckb_base_dir.
      # Use ckb_config.ckb_base_dir directly — do NOT call _resolve_ckb_base(ckb_config.runtime) again.
   b. conn = get_db(ckb_base / ckb_id / f"{ckb_id}.db")          # creates file + WAL mode
   c. create_all_tables(conn)                                     # runs DDL from schema.py (IF NOT EXISTS)
   d. from ..db.ops_ingest_run import upsert_ckb
      upsert_ckb(conn, ckb_id, ckb_id)                           # inserts ckb row; required FK for ingest_run; idempotent (CP-PRD4)
   e. qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
      qdrant_store.ensure_collection()
      # REQUIRED: QdrantStore.__init__ does NOT create the collection — it only creates the
      # local storage directory and initializes the Qdrant client. ensure_collection() creates
      # the collection if it does not exist. Omitting this call causes a Qdrant "collection not
      # found" error on the first qdrant_store.upsert() inside bulk_load_documents.
      # (Same pattern as production orchestrator.py:128–129.)
   f. bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)
      # BM25Store.__init__ creates the index directory; index file is built by bulk_load_documents
   g. from src.rag.db.ops_ingest_run import insert_ingest_run
      from datetime import datetime, timezone
      ingest_run_id = f"bench_{ckb_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
      insert_ingest_run(conn, ingest_run_id, ckb_id)
      # Required: source.ingest_run_id is a FK → ingest_run.ingest_run_id.
      # insert_source calls will fail with FK violation if this row does not exist first.
      # Note: insert_ingest_run calls conn.commit() internally. This is intentional and acceptable
      # here because it precedes the bulk_loader's batched insert loop — it does NOT interfere
      # with the batch-level commit strategy inside bulk_load_documents.
3. bulk_load_documents(documents, ckb_id, dataset_name, ckb_config, conn,
                       bm25_store, qdrant_store, ingest_run_id) → doc_id_map
4. write dataset_manifest.json
   ```python
   short_name = dataset_name.replace("beir_", "")  # e.g. "beir_scifact" → "scifact"
   manifest_path = Path(f"eval/datasets/beir/{short_name}/dataset_manifest.json")
   manifest_path.write_text(json.dumps(manifest_dict, indent=2))
   # manifest_dict fields: dataset_name, ckb_id, corpus_size, query_count,
   # embedding_model, ingest_completed_at, doc_id_map (per §4.3)
   ```
   The manifest is written to `eval/datasets/beir/{short_name}/dataset_manifest.json` — `short_name` is always `dataset_name.replace("beir_", "")`. This exact path is read back by `run_beir_eval.py`.
5. update_ckb_status(conn, ckb_id, "ready")  # marks CKB as ready; consistent with production ingest behaviour
6. save items to `eval/datasets/beir/{short_name}/benchmark_items.jsonl` (same `short_name` derivation)
```

> `get_db` and `create_all_tables` are from `src/rag/db/connection.py` and `src/rag/db/schema.py` respectively — same modules used by production CKB setup. The `create_all_tables` DDL uses `CREATE TABLE IF NOT EXISTS` so it is safe to call on an existing DB. `_resolve_ckb_base` is from `src/rag/config.py`; `upsert_ckb`, `insert_ingest_run`, and `update_ckb_status` are from `src/rag/db/ops_ingest_run.py`. `QdrantStore.ensure_collection()` is from `src/rag/index/qdrant_store.py`.

**Acceptance test**:
- Load SciFact → verify 5,183 documents, 300 queries, qrels non-empty
- Verify every BenchmarkItem has stable `id` (deterministic on re-load)
- Verify `gold_doc_ids` non-empty for answerable items

---

### CP-B06 — First BEIR Retrieval Baseline

**Goal**: Run all 4 BEIR datasets retrieval-only. Validate the full ingest + eval pipeline end-to-end.

**Files created**:
- `scripts/run_beir_ingest.py` — ingest all 4 BEIR datasets
- `scripts/run_beir_eval.py` — evaluate all 4, write results

**run_beir_ingest.py** sequence:
```
for dataset in [scifact, nfcorpus, fiqa, trec-covid]:
    load dataset
    setup CKB (SQLite, QdrantStore, BM25Store) — fresh if not exists, skip if manifest exists
    bulk_load_documents(...)
    write dataset_manifest.json
    log: "Ingest complete: {dataset}, {N} docs, {M} chunks"
```

**run_beir_eval.py** sequence:
```python
run_id = f"{date}_beir_baseline"
# create eval/runs/{run_id}/
# snapshot eval_config.yaml

beir_datasets = [d for d in eval_config["eval_order"] if d.startswith("beir_")]
for dataset in beir_datasets:
    short_name = dataset.replace("beir_", "")                       # e.g. "beir_scifact" → "scifact"
    ckb_id = eval_config["ckb_ids"][dataset]                        # e.g. "bench_beir_scifact_v1"
    items = load_jsonl(f"eval/datasets/beir/{short_name}/benchmark_items.jsonl")  # from src.rag.eval.models
    # Per-item qrels are already embedded in item.metadata["qrels"] by the adapter — no top-level qrels dict needed
    # Build inverted manifest for gold-ID mapping (required by run_benchmark)
    manifest = json.loads(Path(f"eval/datasets/beir/{short_name}/dataset_manifest.json").read_text())
    doc_id_map_inv = {v: k for k, v in manifest["doc_id_map"].items()}
    # Setup stores (load pre-built index; do NOT rebuild)
    ckb_base = ckb_config.ckb_base_dir  # already resolved by CKBConfig.from_dict(); do NOT call _resolve_ckb_base() again
    conn = get_db(ckb_base / ckb_id / f"{ckb_id}.db")
    qdrant_store = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_base)
    bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_base)
    bm25_store.load()   # REQUIRED: BM25Store.__init__ does not auto-load; raises BM25BuildError if index missing
    bm25_stores = {ckb_id: bm25_store}
    results = run_benchmark(items, mode="retrieval_only", ckb_id=ckb_id, ...,
                            doc_id_map_inv=doc_id_map_inv, ckb_base=ckb_base)
    scores = aggregate_retrieval_scores(results, eval_config["retrieval_k_values"])
    # append to run summary
# write summary.json
```

**Expected output** (`summary.json` excerpt):
```json
{
  "run_id": "2026-04-03_beir_baseline",
  "datasets": {
    "beir_scifact": {
      "queries_run": 300,
      "ndcg@10": 0.XX,
      "recall@100": 0.XX,
      "mrr": 0.XX
    }
  }
}
```

**Acceptance criteria**:
- All 4 datasets complete without error
- nDCG@10 for SciFact ≥ 0.45 (BM25 baseline from BEIR paper is ~0.665; our hybrid without graph edges should reach 0.45–0.60 at this CP; graph expansion is configured but has no effect until a future CP adds edge extraction to the benchmark ingest pipeline)
- No `status="failed"` rows > 1% of queries
- `results.jsonl` line count matches query count for each dataset

---

### CP-B07 — HotpotQA Adapter

**Goal**: Map HotpotQA distractor-dev set into our schema. Handle supporting-fact paragraph tracking.

**Files created**:
- `src/rag/eval/adapters/hotpotqa_adapter.py`

**HotpotQA distractor format** (`hotpot_dev_distractor_v1.json`):
```json
[{
  "_id": "...",
  "question": "...",
  "answer": "...",
  "type": "bridge" | "comparison",
  "level": "easy" | "medium" | "hard",
  "context": [["article_title", ["sentence0", "sentence1", ...]], ...],
  "supporting_facts": [["article_title", sent_idx], ...]
}]
```

**Document extraction** from HotpotQA:
- Each `(article_title, sentences)` pair in `context` becomes one document dict with `canonical_url` pre-built by the adapter
- `doc_id` is derived from the **article title only** (not the item id) so that the same article appearing in multiple items maps to a single document:
  ```python
  doc_id = "hotpotqa_" + re.sub(r"[^a-z0-9]+", "_", article_title.lower()).strip("_")
  canonical_url = f"hotpotqa://distractor/{doc_id}"
  # Document dict: {"doc_id": doc_id, "title": article_title, "text": " ".join(sentences), "canonical_url": canonical_url}
  ```
- Deduplicate across items by `doc_id` (title-derived). **First-occurrence wins**: iterate through the seed-42 shuffled item list; the first time a `doc_id` is seen, record that article's text; skip on subsequent encounters.
- `gold_doc_ids` stores the normalized doc_id strings (same formula applied to `supporting_facts` article titles), so the SQLite lookup `WHERE canonical_url = f"hotpotqa://distractor/{doc_id}"` resolves directly without a separate mapping table.

**BenchmarkItem construction**:
- `id`: f"hotpotqa_{item._id}"
- `category`: map using `_HOTPOT_CATEGORY = {"bridge": "multi_hop", "comparison": "comparison"}`; set `category = _HOTPOT_CATEGORY.get(item["type"], "multi_hop")`. Do NOT use `item["type"]` directly — the raw value `"bridge"` is not a valid `BenchmarkItem.category` and would silently break the per-category report breakdown.
- `expected_answer`: item.answer
- `gold_doc_ids`: normalized `doc_id` strings derived from `supporting_facts` article titles using the same formula as document extraction (`"hotpotqa_" + re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")`)
- `answerable`: True (HotpotQA always has answers)
- `metadata`: `{"level": item.level, "supporting_facts": item.supporting_facts}`

**Cap enforcement**: Take first 1,000 items after shuffling with fixed seed `42` (deterministic subset selection).

**Corpus scope**: The corpus consists only of articles from the **1,000 selected query items** (their `context` arrays). Articles from items 1,001–7,405 of the full distractor-dev set are NOT ingested. This is intentional: it keeps ingest time manageable (~1-2 hours vs ~12+ hours for the full set) and the retrieval system is evaluated on answering those 1,000 questions with the context provided for those questions. The corpus will therefore contain approximately 5,000–10,000 unique articles (each item has ~10 context paragraphs; 1,000 items × 10 paragraphs = 10,000 instances max, unique count after dedup by article title is strictly ≤ 10,000 — real count TBD at download time).

**Acceptance test**:
- Load adapter → verify ≤ 1,000 items
- Same items on re-load (deterministic shuffle)
- All items have non-empty `expected_answer` and `gold_doc_ids`
- Document dedup: same article title appears only once in documents list

---

### CP-B08 — HotpotQA Full Pipeline + DeepEval

**Goal**: Run 1,000 HotpotQA items through the full pipeline. Integrate DeepEval semantic scoring.

**Prerequisite**: `deepeval>=1.4.0,<2.0.0` was already added to the `eval` optional dependency group in CP-B01. Verify it is present in `pyproject.toml` before implementing this checkpoint. If the full `eval` group was added in CP-B01 as specified, no additional `pyproject.toml` change is needed here.

**Files created**:
- `src/rag/eval/semantic_deepeval.py`
- `scripts/run_hotpotqa_ingest.py`
- `scripts/run_hotpotqa_eval.py`

#### semantic_deepeval.py

```python
class OllamaJudge(DeepEvalBaseLLM):
    """DeepEval LLM judge backed by Ollama /api/generate."""
    def __init__(self, model_id: str, host: str, timeout_s: int = 120): ...
    def generate(self, prompt: str) -> str: ...
    async def a_generate(self, prompt: str) -> str:
        # DeepEval >=1.4.0 requires a_generate; delegate to sync generate.
        return self.generate(prompt)
    def get_model_name(self) -> str: ...

def compute_semantic_scores(
    question: str,
    actual_output: str,
    expected_output: str,
    retrieval_context: List[str],   # chunk texts from cited chunks
    judge: OllamaJudge,
) -> Dict[str, float]:
    """Run 3 DeepEval metrics. Returns {"answer_relevance": ..., "faithfulness": ..., "contextual_precision": ...}

    Error handling: wrap each metric's .measure() call individually in try/except Exception.
    On any failure (Ollama timeout, DeepEval parse error, etc.), set that metric's score to -1.0.
    Never raise — always return a complete dict with all three keys. After all three metrics have
    been measured, call _wait_for_generation_eviction(judge.model_id, judge.host) once to free
    VRAM before the next item's answer_query() call. Example structure:

        scores = {}
        test_case = LLMTestCase(...)
        try:
            m = AnswerRelevancyMetric(model=judge)
            m.measure(test_case)
            scores["answer_relevance"] = m.score
        except Exception:
            scores["answer_relevance"] = -1.0
        # ... repeat for faithfulness, contextual_precision ...
        try:
            _wait_for_generation_eviction(judge.model_id, judge.host)  # issues keep_alive=0 ping, then polls until model is gone
        except Exception:
            pass  # non-fatal: model will time out on its own keep_alive
        return scores
    """
```

Three metrics:
- `AnswerRelevancyMetric` — is the answer relevant to the question?
- `FaithfulnessMetric` — is the answer supported by the retrieval context?
- `ContextualPrecisionMetric` — are the retrieved chunks useful given the question?

All three use `OllamaJudge` as the evaluation model. Scores are 0.0–1.0 on success, -1.0 on failure.

**Integration into runner `_run_item`** (full-pipeline mode):
```python
if eval_config["deepeval_enabled"] and result.actual_answer:
    context_texts = _load_chunk_texts(result.cited_chunk_ids, conn, ckb_base)
    result.semantic_scores = compute_semantic_scores(
        item.query, result.actual_answer, item.expected_answer,
        context_texts, judge
    )
```

**OllamaJudge requirements**:
- Uses `keep_alive: "10m"` for all `generate()` calls — model stays loaded across the three metrics within a single item. Do NOT use `keep_alive: "0"` inside `generate()`; that would evict VRAM between DeepEval's internal sub-calls (DeepEval metrics like `FaithfulnessMetric` call `generate()` multiple times internally), forcing a full model reload (~30–60s) for each sub-call and making judging impractically slow.
- Implements a private `_wait_for_generation_eviction(model_id: str, host: str)` directly inside `semantic_deepeval.py`. The function has two responsibilities: **(1) issue a keep_alive=0 ping** to Ollama (`POST {host}/api/generate` body `{"model": model_id, "prompt": "", "keep_alive": "0"}`) to schedule eviction, then **(2) poll** `GET {host}/api/tags` until the model no longer appears in the running model list (duplicate the polling logic from `embedder._wait_for_embed_eviction`, ~15 lines). Do **not** import the private function from embedder.py; the eval stack must remain self-contained and must not modify production code.
- `_wait_for_generation_eviction` is called **once at the end of `compute_semantic_scores()`**, after all three metrics have been measured. Because the function issues the keep_alive=0 ping itself as its first step, the caller does not need a separate trigger call — just call `_wait_for_generation_eviction(judge.model_id, judge.host)` directly. This guarantees VRAM is freed before the next item's `answer_query()` call.
- On Ollama timeout: returns `{"answer_relevance": -1, "faithfulness": -1, "contextual_precision": -1}` — signals judge failure without crashing the run
- Never runs concurrently with `answer_query()`

**run_hotpotqa_ingest.py**: analogous to `run_beir_ingest.py` — ingest all unique HotpotQA supporting + distractor articles. Apply the same orchestration (steps 2a–2g) from CP-B05, including `qdrant_store.ensure_collection()` after `QdrantStore(...)` (step 2e), `insert_ingest_run`, and `update_ckb_status`.

**run_hotpotqa_eval.py**: analogous to `run_beir_eval.py` — full-pipeline mode, DeepEval enabled. Before calling `run_benchmark`, load `dataset_manifest.json` and build `doc_id_map_inv = {v: k for k, v in manifest["doc_id_map"].items()}` exactly as shown in CP-B06. Setup stores using the same pattern as CP-B06, including `bm25_store.load()` after `BM25Store(...)` construction (required — BM25Store does not auto-load).

**Acceptance criteria**:
- All 1,000 items complete (overnight run)
- `status="failed"` < 2% of items
- `semantic_scores` populated for items with non-null `actual_answer`
- Judge failures (score = -1) logged but do not crash run
- Summary reports: token_f1, exact_match, citation_validity, false_refusal, answer_relevance, faithfulness averages

---

### CP-B09 — LegalBench-RAG Adapter and Run

**Goal**: Legal domain retrieval and QA evaluation.

**Files created**:
- `src/rag/eval/adapters/legalbench_rag_adapter.py`
- `scripts/run_legalbench_ingest.py`
- `scripts/run_legalbench_eval.py`

**Format dependency**: LegalBench-RAG format is verified during CP-B01 download. The adapter is written against the actual downloaded format. `eval/datasets/legalbench_rag/FORMAT.md` (written during CP-B01) defines the field names used by this adapter.

**General adapter requirements** (format-independent):
- Map legal documents into `{"doc_id": str, "title": str, "text": str}` for bulk_loader
- Map queries into `BenchmarkItem` with `category="legal"`
- Map gold evidence into `gold_doc_ids`
- Cap at 500 items with deterministic shuffle seed `42`
- `canonical_url = f"legalbench://{task_name}/{doc_id}"`

**Full pipeline + DeepEval**: same pattern as HotpotQA. Reuses `OllamaJudge` from `semantic_deepeval.py`. Apply the same ingest orchestration (steps 2a–2g from CP-B05), including `qdrant_store.ensure_collection()` after `QdrantStore(...)` (step 2e), and the same `doc_id_map_inv` construction before `run_benchmark` (as shown in CP-B06). Store setup for the eval script follows the CP-B06 pattern, including `bm25_store.load()` after `BM25Store(...)` construction (required — BM25Store does not auto-load).

**Acceptance criteria**:
- Adapter loads without error against downloaded data
- All items have `category="legal"`
- Run completes (full pipeline + DeepEval) within cap

---

### CP-B10 — Report Generation

**Goal**: Convert raw `results.jsonl` + `summary.json` into human-readable output.

**Files created**:
- `src/rag/eval/report.py`
- `scripts/generate_report.py`

**report.py interface**:
```python
def generate_report(
    run_dir: Path,          # eval/runs/{run_id}/
    output_dir: Path,       # eval/reports/
) -> Tuple[Path, Path]:     # (markdown_path, json_path)
```

**Markdown report sections** (in order):
1. Run metadata (date, config snapshot, total queries, total time)
2. Retrieval summary table (one row per BEIR dataset: nDCG@10, Recall@100, MRR)
3. Full-pipeline summary table (HotpotQA + LegalBench-RAG: EM, Token-F1, citation validity, false-refusal, answer relevance, faithfulness)
4. Per-dataset failure analysis:
   - Failure bucket counts: `retrieval_miss` | `false_refusal` | `invalid_citation` | `judge_failure` | `pipeline_error`
5. Per-category breakdown (lookup / multi_hop / comparison / legal)
6. Raw config snapshot (collapsed YAML block)

**Failure bucket assignment logic**:
- `retrieval_miss`: recall@10 = 0.0
- `false_refusal`: `grounding_scores.false_refusal = 1.0`
- `invalid_citation`: `grounding_scores.citation_validity < 0.5`
- `judge_failure`: any semantic_score = -1
- `pipeline_error`: `status = "failed"`

**JSON summary** mirrors the Markdown structure, machine-readable. All scores rounded to 4 decimal places.

**Acceptance test**:
- `generate_report(run_dir, output_dir)` produces both files without error
- Markdown contains all 6 sections
- JSON is valid and parseable
- All score values are floats in [0, 1] (or -1 for judge failures)

---

## 6. Overnight Run Playbook

This is the intended sequence for a full overnight benchmark run after all CPs are implemented.

### Day before (ingest — can run while you work):
```bash
python scripts/download_benchmarks.py          # if not already done
python scripts/run_beir_ingest.py              # ~2-4 hours for TREC-COVID
python scripts/run_hotpotqa_ingest.py          # ~1-2 hours
python scripts/run_legalbench_ingest.py        # ~30 min
```

### Night (evaluation — start before sleeping):
```bash
python scripts/run_beir_eval.py                # ~1-2 hours (retrieval-only, fast)
python scripts/run_legalbench_eval.py          # ~2-4 hours (full pipeline)
python scripts/run_hotpotqa_eval.py            # ~8-16 hours (full pipeline + DeepEval)
```

### Morning (report):
```bash
python scripts/generate_report.py --run-dir eval/runs/latest
```

**If something crashes overnight**: check `progress.json` for last completed item. Re-run the interrupted script — resume logic handles continuation automatically.

---

## 7. What This Spec Does NOT Include

- Threshold tuning (OK_THRESHOLD, not-found signal weights) — measurement only
- A/B comparison tooling — run two separate configs manually and diff `summary.json`
- Concurrent query load testing
- Frontend for displaying results
- LLM-as-judge for BEIR (no expected answers to judge against)
- Automated CI integration — benchmark runs are manual and time-gated

---

## 8. Dependencies to Add

Add an `eval` optional dependency group to `pyproject.toml` (standard PEP 517 format — this project uses `[project.optional-dependencies]`, not Poetry):

```toml
[project.optional-dependencies]
eval = [
    "beir>=1.0.0",           # verify exact current PyPI version at install time; see CP-B01 note
    "deepeval>=1.4.0,<2.0.0",  # pin minor to avoid Ollama integration breaks
    "datasets>=2.0.0",       # HuggingFace datasets (already likely present)
]
```

All three dependencies are added in **CP-B01** as the full `eval` group. The block above is the complete target state for CP-B01.

These are evaluation-only dependencies. They do not affect production code paths.

---

## 9. Future Enhancements (planned, not yet implemented)

The following benchmark dimensions are identified as valuable additions to the evaluation stack.
They are not part of the current CP-B01–CP-B10 scope and require separate spec + checkpoint work.

### 9.1 Adversarial / Unanswerable Queries
**Dataset**: SQuAD 2.0 unanswerable subset or TriviaQA filtered set  
**Measures**: False refusal rate (system correctly says "I don't know") and hallucination rate (system confidently answers when it shouldn't)  
**Why**: Current benchmarks only test answerable queries. Production systems get unanswerable queries constantly.  
**New metric needed**: `hallucination_rate` — fraction of unanswerable queries where the system produces a confident answer with citations.

### 9.2 Hallucination Rate (FActScore / FELM)
**Dataset**: FELM benchmark or FActScoring Wikipedia subset  
**Measures**: Sentence-level factual accuracy of generated answers against a ground-truth knowledge source  
**Why**: nDCG@10 and citation validity do not catch cases where the system retrieves correctly but paraphrases incorrectly.  
**New metric needed**: `factual_precision` — fraction of generated sentences that are verifiably correct.

### 9.3 Multi-Turn / Conversational QA
**Dataset**: QReCC or TopiOCQA  
**Measures**: Whether the system correctly resolves coreferences and follow-up questions across turns (e.g. "What about his brother?" after asking about a person)  
**Why**: The production system has full session/topic-stack infrastructure but no benchmark exercises it. Multi-turn failure modes (context drift, wrong entity substitution) are invisible in single-turn benchmarks.  
**New metric needed**: `turn_accuracy` — fraction of follow-up turns answered correctly given correct prior turns.

### 9.4 Long-Context Retrieval (SCROLLS)
**Dataset**: SCROLLS benchmark (QMSum, NarrativeQA, QuALITY subtasks)  
**Measures**: Whether the system can retrieve and synthesize evidence from documents >10 pages  
**Why**: All current benchmarks use short documents (<1 page). Real user CKBs contain long PDFs, legal contracts, and research papers where chunking strategy, graph edges, and context packaging all matter.  
**New metric needed**: `long_doc_recall@10` — recall on documents where the answer spans multiple chunks.

---

## 9.5 Known Benchmark Limitations

**LegalBench-RAG (trademark task)**: The `nguha/legalbench` trademark classification task expects single-word label outputs ("arbitrary", "descriptive", "generic", etc.). This system is a citation-first RAG agent designed to produce long cited answers — changing output format to single labels would break core behavior. This benchmark is therefore **not a valid measure of this system's quality**. Replacement: ContractNLI or LegalQA datasets which expect natural-language answers and are a better fit for RAG evaluation. Keep citation_validity and false_refusal_rate as the primary legal domain signals until the benchmark is replaced.

**HotpotQA token_f1 / exact_match**: Gold answers are 1–5 words; system generates multi-sentence cited answers. These metrics are invalid for this output format. Use keyword_coverage and citation_validity instead.

---

## 10. Non-Negotiables

1. `eval_config.yaml` must be snapshotted before every run. Changing config mid-run is forbidden.
2. `results.jsonl` is append-only. Never overwrite. Create new run folder for each run.
3. Benchmark CKB IDs (`bench_*`) must never be used in non-benchmark contexts.
4. DeepEval scores are secondary. Report them but do not use them as the primary quality signal.
5. BEIR nDCG@10 numbers are only comparable to published results if the full corpus is ingested.
6. Future enhancement benchmarks (§9) require their own CKB IDs, adapters, and checkpoint specs before implementation. Do not reuse existing benchmark CKBs.
6. The bulk-text loader must never modify the existing ingest pipeline code.
