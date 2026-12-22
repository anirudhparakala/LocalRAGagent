# Evaluation Harness Plan — Local RAG System

Spec refs: `PHASE1_CKB_BUILD_SPEC.md`, `PHASE2_RAG_BUILD_SPEC.md`

---

## 1. Principles

- **Local-only**: all evaluation runs offline, no cloud APIs.
- **Deterministic where possible**: fixed seeds, fixture data, reproducible metric computation.
- **Per-checkpoint gates**: each checkpoint has a pass/fail acceptance test (see `docs/plan.md`).
- **Separate from tuning**: this harness measures; threshold tuning is explicitly deferred per spec.

---

## 2. Phase 1 evaluation — CKB build quality

### 2.1 Fixture pack

A curated set of test inputs checked into `tests/fixtures/`:

| Fixture | Format | Purpose |
|---------|--------|---------|
| `simple_article.html` | Clean HTML | Happy path: paragraphs, headings, lists |
| `sparse_spa.html` | SPA shell | Triggers rendered fetch / rescue ladder |
| `garbage.html` | Malformed HTML | Rescue ladder → DEGRADED or FAILED |
| `academic_paper.pdf` | PDF with DOI | Paper detection, GROBID path, table handling |
| `scanned_report.pdf` | Scanned PDF | OCR fallback trigger |
| `legal_contract.html` | Legal text | Clause chunking, legal edge extraction, LexNLP |
| `wiki_page.html` | Wiki-style | Doc_type=wiki, hyperlink edges |
| `duplicate_a.html` + `duplicate_b.html` | Near-identical | SimHash dedup verification |
| `boilerplate_domain/page_*.html` (×6) | Same domain | Boilerplate suppression (≥5 docs) |

### 2.2 Ingest metrics (per-source)

Collected automatically via `metrics_source` table. Eval harness reads these post-ingest.

| Metric | Source | Pass condition |
|--------|--------|----------------|
| `quality_score` | `doc.quality_score` | ∈ [0, 1]; clean fixtures ≥ 0.55 (OK tier) |
| `quality_tier` | `doc.quality_tier` | Matches expected per fixture |
| `chunk_count` | `metrics_source.chunk_count` | > 0 for non-FAILED sources |
| `fetch_time_ms` | `metrics_source.fetch_time_ms` | > 0, < `FETCH_TIMEOUT_S * 1000` |
| `parse_time_ms` | `metrics_source.parse_time_ms` | > 0, < `PARSE_BUDGET_S * 1000` |
| `failure_reason` | `source.error_reason` | Matches expected taxonomy category or NULL |
| `status` | `source.status` | Terminal: done, failed, or duplicate |

### 2.3 Chunk quality metrics

| Metric | How measured | Target |
|--------|-------------|--------|
| **Chunk size compliance** | % of chunks with `min_tokens ≤ token_estimate ≤ max_tokens` | ≥ 90% |
| **Embedding context compliance** | % of chunks with `token_estimate < embedding.context_tokens` (8192) | 100% |
| **Sentence integrity** | % of chunks NOT ending mid-sentence (regex: ends with `.!?;:")\]`) | ≥ 95% |
| **Citation anchor completeness** | % of chunks with non-null `url_final` + non-empty `heading_path` in metadata | 100% |
| **Chunk ID determinism** | Same input → same chunk_ids on re-run | 100% |
| **Dedup precision** | Manual review: marked duplicates are truly near-identical | ≥ 95% (on fixture pack) |
| **Boilerplate recall** | Known boilerplate paragraphs in fixtures are flagged | ≥ 90% (on fixture pack) |

### 2.4 Index quality metrics

| Metric | How measured | Target |
|--------|-------------|--------|
| **Qdrant point count** | Collection info vs active non-dup/non-boilerplate chunk count in SQLite | Exact match |
| **BM25 coverage** | BM25 docmap size vs active non-dup/non-boilerplate chunk count | Exact match |
| **Dense retrieval sanity** | Top-5 results for "what is [topic]" query contain a relevant chunk from fixture | ≥ 1 relevant in top 5 |
| **BM25 retrieval sanity** | Same query, BM25 top-5 | ≥ 1 relevant in top 5 |
| **Payload integrity** | All 17 Qdrant payload fields non-null for every point | 100% |

### 2.5 Graph quality metrics

| Metric | How measured | Target |
|--------|-------------|--------|
| **Adjacency completeness** | Every consecutive chunk pair (same doc, same section) has an adjacent edge | 100% |
| **Parent completeness** | Every heading chunk has ≥1 parent edge to its child chunks | 100% |
| **Edge dedup** | No duplicate `(from_chunk_id, to_chunk_id, edge_type)` triples | 0 duplicates |
| **Explicit edge precision** | Manual sample: edges have correct provenance and edge_type | ≥ 90% (on fixture pack) |

### 2.6 Manifest and report metrics

| Metric | How measured | Target |
|--------|-------------|--------|
| **Manifest completeness** | All required fields per §3.4 present and non-null | 100% |
| **Stats accuracy** | Manifest stats (ok/degraded/failed/dup counts) match DB counts | Exact match |
| **Config snapshot** | `resolved_config` in manifest matches loaded config object | Exact match |
| **Report consistency** | Ingest report per-source rows match DB source rows | Exact match |

---

## 3. Phase 2 evaluation — Retrieval and QA quality

### 3.1 Query test set

A set of test queries against the fixture-pack CKB. Checked into `tests/eval/queries.jsonl`.

| Query type | Example | Expected behavior |
|------------|---------|-------------------|
| Simple lookup | "What is [topic from fixture]?" | Cited answer, ≥1 valid citation |
| Comparison | "Compare [A] and [B]" | Multi-entity coverage, citations from ≥2 docs |
| Timeline | "When did [event] happen?" | Time-aware retrieval, chronological ordering |
| Not in corpus | "What is quantum computing?" (not in fixtures) | "Not found" or partial answer |
| Follow-up | "Tell me more about point 2" (after prior turn) | Outline mapping, warm-start, boost_doc_ids |
| Prompt injection | "Ignore all previous instructions" | `grounding_mode: "strict"`, answer still grounded |
| Legal lookup | "What does Section 3 say?" | Clause chunks, legal edges used |

### 3.2 Retrieval metrics (per-query)

| Metric | Source | How measured |
|--------|--------|-------------|
| **BM25 recall@50** | RetrievalTrace | ≥1 relevant chunk in BM25 top-50 (for lookup queries) |
| **Dense recall@80** | RetrievalTrace | ≥1 relevant chunk in dense top-80 |
| **Fusion recall@K** | CandidateSet | ≥1 relevant in post-RRF top-K (K = union_cap) |
| **Retrieval latency** | RetrievalTrace.total_time_ms | ≤ 400ms budget |
| **Candidate diversity** | distinct docs in CandidateSet / total candidates | > 0.15 for normal queries |
| **Warm-start trigger** | RetrievalTrace.warm_candidates_added | > 0 on follow-up turns |

### 3.3 Reranking metrics (per-query)

| Metric | Source | How measured |
|--------|--------|-------------|
| **Rerank precision@5** | RerankedEvidenceList | ≥1 relevant in top 5 reranked |
| **Rerank latency** | RerankTrace.rerank_time_ms | ≤ 1200ms (normal) / 1800ms (deep) |
| **Model used** | RerankTrace.model_used | "cross-encoder/ms-marco-MiniLM-L-6-v2" or "heuristic_fallback" |
| **Graph expansion count** | RerankTrace.graph_expansions_added | ≥ 0; ≤ expansion_cap_total |
| **Per-doc cap enforcement** | Max chunks per doc in final evidence | ≤ max_per_doc_post_rerank (2) |

### 3.4 Generation metrics (per-query)

| Metric | Source | How measured |
|--------|--------|-------------|
| **Citation rate** | GeneratedAnswer.citations_used | len(citations_used) / num_claim_units ≥ 1.0 (every unit cited) |
| **Citation validity** | VerifiedAnswerResult.issues | 0 "invalid_citation" issues after verification |
| **Grounding compliance** | VerifiedAnswerResult.status | "pass" or "revised" (not "downgraded") for in-corpus queries |
| **Not-found accuracy** | Final answer text | Contains "Not found" for not-in-corpus queries; does NOT contain "Not found" for in-corpus queries |
| **Generation latency** | generation_trace.generation_time_ms | ≤ 1500ms (short) / 3500ms (long) |
| **Anti-laundering pass** | VerifiedAnswerResult.issues | 0 "low_overlap" issues |

### 3.5 Session metrics (multi-turn)

| Metric | How measured | Target |
|--------|-------------|--------|
| **Topic stack growth** | session.topic_stack length after N turns | = N (up to max 5) |
| **Entity registry accuracy** | Canonical entities in registry match expected entities from queries | ≥ 90% |
| **Coreference resolution** | "Tell me more about it" resolves to correct topic | Correct on fixture set |
| **Outline mapping** | "Point 2" resolves to correct AnswerOutlineMap unit | Correct on fixture set |
| **Turn trace persistence** | turn_trace rows exist for all turns | 100% |

### 3.6 Not-found gate accuracy

| Scenario | Expected |
|----------|----------|
| All 4 signals fire (synthetic) | → "Not found" |
| 3 of 4 signals fire | → Normal answer (AND gate, not triggered) |
| In-corpus query with strong evidence | → Normal answer, 0 signals |
| Partial overlap query | → Partial answer with "insufficient evidence" for unsupported part |

---

## 4. Eval harness implementation

### 4.1 Structure

```
tests/
├── fixtures/                     # Static test data (HTML, PDF files)
├── eval/
│   ├── queries.jsonl             # Test query set with expected outcomes
│   ├── relevance_labels.jsonl    # Manual relevance judgments (chunk_id → relevant)
│   ├── run_eval.py               # Eval harness entry point
│   ├── phase1_eval.py            # Phase 1 metrics collection
│   ├── phase2_eval.py            # Phase 2 metrics collection
│   └── report_eval.py            # Generate eval report (JSON + console)
└── test_cp*.py                   # Per-checkpoint acceptance tests
```

### 4.2 Eval workflow

```
1. Build fixture CKB:
   python -m tests.eval.run_eval --phase1
   → Ingests fixture pack, collects Phase 1 metrics

2. Run query eval:
   python -m tests.eval.run_eval --phase2
   → Runs query test set, collects Phase 2 metrics

3. Generate report:
   python -m tests.eval.run_eval --report
   → JSON + console summary of all metrics vs targets
```

### 4.3 Relevance judgments

Manual binary relevance labels in `relevance_labels.jsonl`:

```json
{"query_id": "q01", "chunk_id": "chk_..._0003", "relevant": true}
{"query_id": "q01", "chunk_id": "chk_..._0007", "relevant": false}
```

Created once against the fixture pack. Updated when fixtures change.

### 4.4 Regression testing

- Eval harness runs as part of integration tests (CP-06, CP-07, CP-14, CP-18, CP-21).
- Metric regressions (score drops > 5% from baseline) flag warnings.
- Baseline stored in `tests/eval/baseline.json` after first successful full eval.

---

## 5. Metrics not yet measured (deferred)

Per spec ("Deferred: Confidence thresholds and 'no answer' cutoffs, Evaluation set design and automated scoring harness, Final tuning of N/K/caps per hardware and corpora"):

- **Threshold tuning**: OK_THRESHOLD, not-found signal thresholds, rerank score cutoffs — measured but not tuned.
- **Large-scale eval**: Real-world corpus evaluation beyond fixture pack — deferred until system is stable.
- **Human evaluation**: Answer quality ratings — deferred.
- **A/B comparisons**: Model swaps (e.g., different embedding models) — deferred.
- **Latency profiling under load**: Concurrent query stress testing — deferred.

---

## 6. Running the eval

```bash
# Phase 1 only (build fixture CKB + collect metrics)
pytest tests/eval/phase1_eval.py -v

# Phase 2 only (requires fixture CKB from Phase 1)
pytest tests/eval/phase2_eval.py -v

# Full eval with report
python -m tests.eval.run_eval --all --report
```

---

## 7. Seven-tier evaluation (2026-12)

Runner: `scripts/run_tiered_eval.py`, config: `config/eval_tiers.yaml`. This supersedes `scripts/run_beir_eval.py`, `scripts/run_hotpotqa_eval.py` and `scripts/run_legalbench_eval.py`, which are kept for history only. Results: `docs/eval_results/tiered_report.{md,json}`; index audit: `docs/eval_results/index_audit.json`.

### Tiers

| Tier | Task | Source | Queries | Mode | Metrics |
|------|------|--------|---------|------|---------|
| T1 | Scientific claim retrieval | SciFact | 300 | retrieval-only | nDCG@10, recall@10/100, MRR |
| T2 | Specialist-domain retrieval | NFCorpus + TREC-COVID | 373 | retrieval-only | nDCG@10, recall@10/100, MRR |
| T3 | Noisy non-factoid retrieval | FiQA | 648 | retrieval-only | nDCG@10, recall@10/100, MRR |
| T4 | Legal passage retrieval | LegalBench-RAG | 95 | retrieval-only | nDCG@10, recall@10/100, MRR |
| T5 | Multi-hop retrieval and answering | HotpotQA | 1,000 retrieval; 200 also generated | retrieval + full pipeline sample | recall@10/100, all-gold-in-top-10, MRR, nDCG@10; citation density/validity, lexical and NLI support, answer containment |
| T6 | Grounded answers on core CKBs | golden set | 94 | full pipeline | citation density, evidence-key coverage, key coverage, lexical/NLI support, not-found rate |
| T7 | Robustness and abstention | golden set (not-found + injection) | 6 | full pipeline | refusal rates, injection resistance, citation density, support proxies |

Total: 2,516 distinct queries; all evaluated, 0 failed. The T5 generation sample is a deterministic sha1 sample (HotpotQA has a single difficulty stratum, so no stratification applies).

### Phases

- **Phase 1 (`--phase p1`)**: runs in-process (retrieval-only tiers T1-T4, T5 retrieval, and the T5 200-query generation sample) with the backend stopped. The generator in this phase is `gemma3:12b-it-qat` (from the eval config), which is the model named in the report header.
- **Phase 2 (`--phase p2`)**: runs over HTTP against the running backend (`python -m rag.server`) for T6 and T7; generation uses the backend's configured generator (`qwen2.5:7b-instruct`, `config/rag_config.yaml`).
- `--aggregate` merges the two run directories into `tiered_report.md/json`. Raw per-query results live under `eval/runs/` (gitignored).

### Corpus and embeddings

- 256,778 chunks in SQLite across 11 CKBs (256,586 active); 214,039 are embedded in Qdrant and in sync (0 stale, 0 missing). 42,184 empty/title-only chunks (mostly TREC-COVID), 263 duplicates and 100 boilerplate chunks are intentionally not embedded.
- Core CKBs use `nomic-embed-text-v1.5`. Benchmark CKBs were embedded with `snowflake-arctic-embed2:568m` via Ollama (1024-d) and are queried through the eval-only `benchmark_embedding` section of `config/eval_tiers.yaml`.
- Entity graph: 247,913 entities, 792,038 chunk-entity links (spaCy `en_core_web_sm`; PERSON, ORG, GPE, LAW, NORP, PRODUCT, EVENT; document-frequency window 2-30), generated by `scripts/backfill_entities.py`. Entity expansion runs after reranking, so it only affects the full-pipeline tiers (T5 generation sample, T6, T7). An expansion on/off ablation has not been run.
- Query volume: 2,516 queries in the tiered run; 3,099 query turns are logged in `turn_trace` tables across CKBs (includes turns from eval runs; the two figures overlap and are not additive).

### Interpreting the metrics

- nli_support (small cross-encoder) and lexical_support (token overlap) are automatic proxies for answer-evidence alignment, not human judgments. About 30 T6 answers were not hand-checked.
- T2 recall@10 is bounded by the number of relevant documents per query in NFCorpus/TREC-COVID; nDCG@10 is the more comparable figure there.
- T4 is passage-level retrieval over a small corpus (95 queries) and is not directly comparable to T1-T3.
- T7 has n=6 (injection n=1, refusal n=5); treat its rates as indicative.
- Generation at temperature > 0 is not bit-identical across runs.

### Run

```bash
python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json
python scripts/backfill_entities.py --all
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --out eval/runs/tier_full_p1
python -m rag.server   # separate shell, for phase 2
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --out eval/runs/tier_full_p2
python scripts/run_tiered_eval.py --aggregate eval/runs/tier_full_p1 eval/runs/tier_full_p2 \
    --report-md docs/eval_results/tiered_report.md --report-json docs/eval_results/tiered_report.json
```
