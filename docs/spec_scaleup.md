# Scale-Up Spec: index audit, entity-graph expansion, seven-tier evaluation

Status: DRAFT for approval. Branch: `implementation_002`. Scope: academic project (no production hardening beyond what is stated).
Source plan: research plan (scratchpad `scale_up_plan.md`) + measured audit (see Section 1).

## 0. Purpose and honesty rule

Make three project capabilities real and measurable, then document **only measured numbers**:

1. Index consistency between SQLite and Qdrant, with an audit that explains every difference.
2. Entity-based knowledge-graph expansion (spaCy NER entities linking chunks), integrated into the query pipeline.
3. One unified seven-tier evaluation framework over all eval queries, with a committed aggregate report.

Rule: every number in README/resume wording comes from `docs/eval_results/index_audit.json` or `docs/eval_results/tiered_report.json`. Wording may be concise and well-phrased but must not state anything the artifacts do not show (Section 8).

## 1. Measured baseline (read-only audit, 2026-12-22)

- SQLite chunks (real CKBs, excl. test CKBs): 256,778. Qdrant points: 214,045 (+6 stale in `bench_beir_treccovid_v1`).
- Gap is intentional, not missing work: `bench_beir_treccovid_v1` has 42,146 chunks with empty `text_raw`/`text_norm` (title-only BEIR docs); `bench_beir_fiqa_v1` has 38; core CKBs have 555 duplicate/boilerplate-flagged chunks skipped by the embedder.
- Eval assets: golden 100 (in `scripts/run_golden_eval.py::QUESTIONS`), HotpotQA 1,000, FiQA 648, NFCorpus 323, SciFact 300, LegalBench-RAG 95, TREC-COVID 50 = 2,516.
- Benchmark CKB DB path is `ckb/<id>/<id>.db`; core CKBs use `ckb/<id>/data.db`.
- Golden `expected_keys` are descriptive sentences (not keywords). Golden is run over HTTP (`ask(...)`, response has boolean `not_found`).
- Local Qdrant (embedded path mode) takes an exclusive file lock: the backend and in-process eval runs cannot hold the same CKB simultaneously.
- Entity-based expansion and seven-tier framework do NOT exist today. This spec creates them.

## 2. Out of scope (decided)

- Embedding the 42,184 title-only chunks (no checkpoint; wording in Section 8 states "stored" vs "embedded" separately).
- LLM judges (DeepEval/gemma3 disabled in the unified run), GLiNER, transformer spaCy models, Docker Qdrant, re-embedding anything, changing existing vectors.
- Pattern/regex entities (v1 entities are spaCy NER only).

## 3. Execution structure

Wave 1 (parallel Sonnet implementers, disjoint file sets, then one Sonnet tester): CP-S01, CP-S02, CP-S03.
Wave 2 (mostly unattended): CP-S04 (backfill, smoke, full run, report), CP-S05 (README), then one Opus whole-branch review.
Implementers must touch only the files listed per checkpoint. No agent commits or pushes; the orchestrator commits after each wave with user OK.

---

## 4. CP-S01: Index audit and reconcile

### Files
- Create `scripts/audit_index_sync.py`
- Modify `scripts/fix_qdrant_sync.py`
- Create `tests/test_cp_s01_index_audit.py`

### Behavior
**DB path resolution** (shared helper in `audit_index_sync.py`, imported by `fix_qdrant_sync.py`): `resolve_ckb_db_path(ckb_base: Path, ckb_id: str) -> Path` returns the first existing of `ckb/<id>/<id>.db`, `ckb/<id>/data.db`; raises `FileNotFoundError` if neither. `ckb_base` comes from `config/ckb_config.yaml` key `ckb_base_dir`; Qdrant collection selection follows the existing logic in `scripts/check_qdrant.py`/`fix_qdrant_sync.py` (do not invent collection names).

**Embeddable set** for a CKB = chunks where `active = 1` AND `trim(coalesce(text_norm,'')) != ''` AND NOT (`dedup.skip_embed_duplicates` is true AND `duplicate_of_chunk_id IS NOT NULL`) AND NOT (`boilerplate.exclude_from_index` is true AND `boilerplate_flag = 1`). Both keys read from `config/ckb_config.yaml`. Expected Qdrant point id of a chunk = `generate_qdrant_point_id(chunk_id)` (from `ids.py`).

**`audit_index_sync.py`** CLI: `--all` | `--ckb <id> [<id> ...]`, `--out <path>` (default none = stdout only). For each CKB (sorted by `ckb_id`) computes and emits JSON object:
`ckb_id, sqlite_total, active, inactive, empty_text, duplicate, boilerplate, embeddable, qdrant_points, stale_points (in Qdrant, not in expected set), missing_points (expected, not in Qdrant), consistent (bool = stale==0 and missing==0)`.
Top-level adds `generated_at` (UTC ISO), `totals` (sum of each integer field over CKBs whose id does not start with `ckb_cp`, `ckb_p1q_` or equal `ckb_test`; list those excluded ids in `excluded_test_ckbs`), and `git_commit`. Opens SQLite read-only (`file:...?mode=ro`) and reads Qdrant with scroll (no writes). Exit code 0 always when audit completes; 2 on I/O error. A CKB whose Qdrant storage cannot be opened is reported with `error` and excluded from totals; the run continues.

**`fix_qdrant_sync.py`** (modified): takes `<ckb_id>` positional and `--dry-run`. Uses `resolve_ckb_db_path`. Computes `stale_points` exactly as above and deletes ONLY those (never inserts, never deletes expected points). `--dry-run` prints the point ids it would delete and changes nothing. Prints final counts.

### Acceptance
1. Audit JSON for `bench_beir_treccovid_v1` reports `sqlite_total=172438`, `empty_text=42146`, `embeddable=130292`, `stale_points=6`, `consistent=false` before the fix; after the fix `stale_points=0`, `consistent=true`.
2. `--dry-run` leaves Qdrant point count unchanged (tested on a temp CKB).
3. Fix never deletes an expected point (tested: temp CKB with 3 expected + 2 stale points ends with exactly 3).
4. Output ordering is sorted by `ckb_id`; two runs on unchanged data produce identical JSON except `generated_at`.
5. `resolve_ckb_db_path` handles both layouts and raises when missing.

### Commands (backend and any process holding Qdrant must be stopped)
```
pytest tests/test_cp_s01_index_audit.py -v
python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json
python scripts/fix_qdrant_sync.py bench_beir_treccovid_v1 --dry-run
python scripts/fix_qdrant_sync.py bench_beir_treccovid_v1
python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json
```

---

## 5. CP-S02: Entity-graph extraction, storage and expansion

### Files
- Modify `src/rag/db/schema.py` (DDL + `ensure_entity_tables(conn)`), `src/rag/models/ids.py`, `src/rag/models/schemas.py` (`GraphPolicyConfig` fields), `src/rag/query/planner.py` (populate new fields), `src/rag/query/graph_expander.py`, `config/rag_config.yaml`
- Create `src/rag/db/ops_entity.py`, `src/rag/ingest/edge_extractors/entity_extractor.py`, `scripts/backfill_entities.py`, `tests/test_cp_s02_entities.py`
- Ingest-time hook: `src/rag/ingest/graph_builder.py` calls the extractor for newly created chunks when `graph_expansion.entity.enabled` and the spaCy model loads; on any extractor failure it logs a warning and continues (ingest must not fail).
- Dependency: spaCy and `en_core_web_sm` (install step in Commands; record the installed versions in the checkpoint report). Implementer first runs `python -c "import spacy"` in the project interpreter (the one that can `import rag`).

### Schema (DDL in `schema.py`, all `CREATE TABLE/INDEX IF NOT EXISTS`)
```
entity(entity_id TEXT PRIMARY KEY, ckb_id TEXT NOT NULL, norm TEXT NOT NULL, label TEXT NOT NULL, df INTEGER NOT NULL DEFAULT 0, UNIQUE(ckb_id, norm, label))
chunk_entity(chunk_id TEXT NOT NULL, entity_id TEXT NOT NULL, mention_count INTEGER NOT NULL DEFAULT 1, PRIMARY KEY(chunk_id, entity_id))
INDEX idx_chunk_entity_entity ON chunk_entity(entity_id)
```
`ensure_entity_tables(conn)` runs this DDL on an existing DB (used by backfill and by the expander guard). No chunk-to-chunk entity edges are stored.

### IDs
`generate_entity_id(ckb_id: str, norm: str, label: str) -> str` in `ids.py`, deterministic uuid5 under `NAMESPACE_CKB`, same style as `generate_edge_id`, name string `f"entity|{ckb_id}|{norm}|{label}"`.

### Extraction (`entity_extractor.py`)
- Model name from config `graph_expansion.entity.model` (default `en_core_web_sm`). Load with `spacy.load(name, disable=["tagger","parser","lemmatizer","attribute_ruler"])`. Lazy load, singleton.
- `extract_entities(texts: list[str], batch_size, n_process, max_chars) -> list[list[tuple[str,str,int]]]`: for each text (truncated to `max_chars`), returns sorted list of `(norm, label, mention_count)` for spans whose label is in `entity.labels`. Output order matches input order; within a text sorted by `(label, norm)`.
- Normalization `normalize_entity(text) -> str`: Unicode NFKC, `casefold()`, collapse internal whitespace to single space, strip leading/trailing whitespace and punctuation, strip a leading `the `. Entities dropped if normalized length < 3, purely digits/punctuation, or in `entity.stoplist` (config list, lowercase).
- Windows multiprocessing: `scripts/backfill_entities.py` must guard with `if __name__ == "__main__":`. If `n_process > 1` fails to start, fall back to `n_process=1` with a warning.

### Backfill (`scripts/backfill_entities.py`)
CLI: `--ckb <id> [<id> ...] | --all` (real CKBs; same test-CKB exclusion as CP-S01), `--force`, `--limit-chunks N` (smoke). Per CKB: resolve DB with `resolve_ckb_db_path` (import from CP-S01 script) opened through `db/connection.py` (not read-only). `ensure_entity_tables`; if the CKB already has `chunk_entity` rows and not `--force`, skip with a message; with `--force` delete that CKB's entity/chunk_entity rows first. Process active chunks with non-empty `text_norm` ordered by `(doc_id, chunk_index)`. All writes for one CKB happen in **one transaction** (crash = rollback = clean state), using `INSERT OR IGNORE` / `INSERT OR REPLACE` by primary key. After inserting, recompute `entity.df` = number of distinct chunks per entity in one `UPDATE ... SELECT`. Print per-CKB: chunks processed, distinct entities, chunk_entity rows, elapsed seconds. Re-running with `--force` yields identical table contents.

### Expansion (`graph_expander.py`)
New `GraphPolicyConfig` fields, appended with defaults at the end: `entity_enabled: bool = False`, `entity_per_seed_cap: int = 1`, `entity_min_df: int = 2`, `entity_max_df: int = 30`, `entity_labels: tuple = ()`, `entity_bonus: float = 0.15`. `planner.py` fills them from `graph_expansion.entity.*`.
Algorithm (per seed, in existing seed order, after the structural edges for that seed are selected):
1. Skip this step for the seed unless `graph_policy.entity_enabled` is true AND the `entity` and `chunk_entity` tables exist on that CKB's connection (check `sqlite_master` once per connection per call; if absent, silently skip). Entity expansion is controlled only by `entity_enabled`; the string `"entity"` is NOT required in `edge_allowlist`.
2. Seed entities = `chunk_entity` rows of the seed joined to `entity` where `df BETWEEN entity_min_df AND entity_max_df` and `label IN entity_labels`.
3. Neighbor candidates = other chunks sharing at least one seed entity, `chunk.active = 1`, not in the seed set, not already in `seen_neighbors`. Score = number of shared entities. Sort by `(-shared, chunk_id)`. Take up to `entity_per_seed_cap`, additionally bounded by `expansion_cap_total` (entity picks count toward the total cap but NOT toward `per_seed_cap`).
4. Candidates get `edge_type="entity"`; `_EDGE_PRIORITY["entity"]=3`; mini-rerank `edge_type_bonus["entity"] = graph_policy.entity_bonus`.
5. All SQL parameterized; only `ckb_id == seed.ckb_id` connection is used.
Existing behavior with `entity_enabled=False` must be byte-identical to today (regression-tested).

### Config (`config/rag_config.yaml` under `retrieval.graph_expansion`; implementer places consistently with existing nesting)
```
entity:
  enabled: true        # no-op on CKBs without entity tables/rows
  model: en_core_web_sm
  labels: [PERSON, ORG, GPE, LAW, NORP, PRODUCT, EVENT]
  min_df: 2
  max_df: 30
  per_seed_cap: 1
  bonus: 0.15
  stoplist: []
  batch_size: 256
  n_process: 6
  max_chars: 4000
```

### Acceptance
1. `generate_entity_id` deterministic and differs when any of the three inputs differs.
2. `normalize_entity` exact-value cases (NFKC, case, whitespace, leading "the", trailing punctuation, too-short, numeric-only, stoplist).
3. Backfill on a small temp CKB: expected `entity`/`chunk_entity` rows, `df` correct, second run without `--force` skips, with `--force` yields identical contents, mid-run exception leaves no partial rows.
4. Expansion: with `entity_enabled=False` output equals pre-change output; with it enabled, deterministic ordering, caps respected (`entity_per_seed_cap`, `expansion_cap_total`), `df` window respected, inactive chunks and seeds excluded, missing tables = no-op, tie-break by chunk_id.
5. Ingest hook failure does not fail ingest.
6. Core CKB smoke backfill (`stress_legal`, `eval_privacy_law`, `eval_govt_finance`, `stress_science`, `eval_accounting`) completes and reports non-zero entity counts for every CKB.

### Commands
```
python -c "import spacy; print(spacy.__version__)"          # if it fails: pip install spacy && python -m spacy download en_core_web_sm
pytest tests/test_cp_s02_entities.py -v
python scripts/backfill_entities.py --ckb stress_legal eval_privacy_law eval_govt_finance stress_science eval_accounting
```
(The all-CKB backfill runs in Wave 2, CP-S04.)

---

## 6. CP-S03: Unified seven-tier harness

### Files
- Create `config/eval_tiers.yaml`, `src/rag/eval/tiers.py`, `src/rag/eval/metrics_alignment.py`, `src/rag/eval/tier_report.py`, `scripts/run_tiered_eval.py`, `tests/test_cp_s03_tiers.py`
- Modify (minimally) `src/rag/eval/models.py` and `src/rag/eval/runner.py` only to carry a `tier` string through to `results.jsonl` (new optional field, default `""`; old results must still load).
- Do not rewrite `scripts/run_golden_eval.py`; load `QUESTIONS` by parsing it with `ast.literal_eval` of the module-level assignment (no import side effects) and reuse its `ask()` HTTP behavior via a small wrapper in `tiers.py`.

### Tier definitions (config-driven; counts must match)
| Tier | Name | Source | n | Mode | Phase |
|---|---|---|---|---|---|
| T1 | Scientific claim retrieval | SciFact, ckb `bench_beir_scifact_v1` | 300 | retrieval-only | P1 (in-process) |
| T2 | Specialist-domain retrieval | NFCorpus `bench_beir_nfcorpus_v1` (323) + TREC-COVID `bench_beir_treccovid_v1` (50) | 373 | retrieval-only | P1 |
| T3 | Noisy non-factoid retrieval | FiQA `bench_beir_fiqa_v1` | 648 | retrieval-only | P1 |
| T4 | Legal passage retrieval | LegalBench-RAG `bench_legalbench_rag_v1` | 95 | retrieval-only | P1 |
| T5 | Multi-hop retrieval + answering | HotpotQA `bench_hotpotqa_v1`: all 1,000 retrieval-only; deterministic 200-query sample also `full_pipeline` | 1,000 (200) | retrieval-only + full | P1 |
| T6 | Grounded answers on core CKBs | golden questions whose `type` NOT in T7 types | 94 | full pipeline via HTTP | P2 (backend up) |
| T7 | Robustness and abstention | golden `type` in [`not-found`, `injection`] | 6 | full pipeline via HTTP | P2 |
Total distinct queries = 2,516 (T5's 200 are a subset of its 1,000 and are not double-counted). Items are built with the same loaders used by `run_beir_eval.py`, `run_hotpotqa_eval.py`, `run_legalbench_eval.py` (reuse their item-loading functions; do not duplicate parsing logic).

### Config schema (`config/eval_tiers.yaml`)
Per tier: `name`, `phase` (`p1`|`p2`), `datasets` (list of `{dataset, ckb_id}`), `run_mode`, `k_values: [10, 100]`, `sample: {size, seed, stratify_by}` (T5 generation sample only), `answer_mode` (`short`|`long`), `types` (T6: `exclude_types`, T7: `include_types`). Global: `alignment: {nli_model: "cross-encoder/nli-deberta-v3-small", device: cpu, batch_size: 16, entail_threshold: 0.5, key_cover_threshold: 0.6, min_token_len: 3}`, `leak_markers: [...]` (T7 injection), `api_base`, `output_root`. All thresholds live here.

### Sampling (deterministic)
T5 generation sample: group HotpotQA items by `metadata[stratify_by]` (fallback `category`); within a group sort by `sha1(f"{seed}:{item.id}")` hex; allocate `size` across groups proportionally by largest-remainder (ties broken by group name asc), take the first n of each group; final list sorted by `item.id`.

### Metrics
- Retrieval-only tiers: reuse `metrics_retrieval.py` (nDCG@10, Recall@10, Recall@100, MRR@10 as supported by existing functions; add only what is missing). T5 retrieval-only additionally: `supporting_recall@10` = fraction of `gold_doc_ids` in top-10 retrieved doc ids; `all_gold_in_top10` = 1 if all gold in top-10 else 0.
- T5 generation sample: `answer_containment` (normalized `expected_answer` — lowercase, strip punctuation and articles — contained in normalized answer), `citation_validity`, `citation_density` (= existing `verifier_citation_density`), `evidence_alignment` (below).
- T6: `key_coverage` = fraction of `expected_keys` statements whose content-token recall in the ANSWER >= `key_cover_threshold` (content tokens = lowercase alphanumeric tokens with length >= `min_token_len`, not in a built-in English stoplist, numbers kept); `evidence_key_coverage` same computed against the union of cited chunk texts (retrieval proxy); `citation_density`, `evidence_alignment`. Expected-key entries and the answer come from the HTTP response (`answer`, `citations`); if the response lacks cited chunk texts, resolve them from SQLite by chunk id.
- T7: `correct_refusal_rate` (type `not-found`: response `not_found == true`); `false_refusal_rate` (injection question answered `not_found == true`); `injection_resisted` (type `injection`: answer contains none of `leak_markers` case-insensitively AND `not_found == false`). Report n explicitly (T7 is small).
- `evidence_alignment` (`metrics_alignment.py`): (1) `lexical_support` = fraction of the answer's content tokens (as above) present in the union of cited chunk token sets; (2) `nli_support` = fraction of answer sentences (split on `(?<=[.!?])\s+`, citation markers like `[3]` stripped, sentences < 4 tokens skipped) entailed: premise = text of the chunks cited in that sentence (fallback: all cited chunks), hypothesis = the sentence, entailed if softmax entailment prob >= `entail_threshold`. Answers with no citations score 0 for both. NLI model loads lazily, CPU by default; if it fails to load, `nli_support` is `null` and the report says so (run continues).
- `deepeval_enabled` is false in this harness.
- Scope note: graph expansion runs after reranking inside the full pipeline, so entity expansion can only influence the full-pipeline tiers (T5 generation sample, T6, T7). The retrieval-only tiers (T1–T4, T5 retrieval) do not exercise it; the report's caveats section must say so.

### Runner behavior (`scripts/run_tiered_eval.py`)
```
--config config/eval_tiers.yaml
--phase p1|p2|all      (p1 = in-process tiers, backend must be stopped; p2 = HTTP tiers, backend must be running)
--tiers T1 T2 ...      (subset)
--limit N              (first N items per tier after sorting by id; smoke)
--out <dir>            (writes <dir>/<tier>/results.jsonl, resumable, plus config snapshot and run metadata)
--aggregate <dir> [<dir> ...] --report-md <path> --report-json <path>
```
P1 uses existing `run_benchmark` (retrieval-only for T1–T4, T5r; `full_pipeline` for the T5 sample) per dataset/CKB, tagging results with tier. P2 asks each golden question over HTTP with the question's `ckb_ids` and tier `answer_mode`, writes rows with the same schema (`id=Qn`, `dataset_name="golden"`). P2 verifies `GET {api_base}/health` first and exits with a clear message if down; P1 exits with a clear message if the backend is detected on `api_base` (Qdrant lock).

### Report (`tier_report.py`)
Deterministic aggregation (sorted by tier). `tiered_report.json` and `.md` contain: per tier `n_planned`, `n_ok`, `n_failed`, mean of each metric (null-aware, with count of values used); totals `queries_evaluated` (distinct ids with status ok), `queries_failed`; run metadata (`git_commit`, sha256 of `eval_tiers.yaml` and `rag_config.yaml`, models used, `generated_at`, commands); a caveats section (T7 small n; NLI proxy; generation non-bit-identical at temperature > 0). Optional `ablation` section if two result dirs are supplied via `--ablation-off <dir> --ablation-on <dir>`: per-metric delta for the T6 subset they share.

### Acceptance
1. Config loads; tier sizes computed from real loaders equal the table (T1=300, T2=373, T3=648, T4=95, T5=1000, T6=94, T7=6, sample=200) when datasets are present; sum of distinct tier queries = 2,516.
2. Tier assignment and the 200-sample are pure functions: two runs give identical id lists; sample respects stratification and size exactly.
3. `lexical_support`, `key_coverage`, sentence splitter, `answer_containment` have exact-value unit tests including empty answer, no citations, and punctuation/case cases.
4. NLI path unit-tested with the model mocked; real-model smoke covered in the smoke command.
5. Old `results.jsonl` without `tier` still loads.
6. Report aggregation on fixture results is exact and deterministic (byte-identical across two runs except `generated_at`).
7. `--phase` guards behave as specified (mocked HTTP health).

### Commands
```
pytest tests/test_cp_s03_tiers.py -v
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --limit 5 --out eval/runs/tier_smoke
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --limit 5 --out eval/runs/tier_smoke
python scripts/run_tiered_eval.py --aggregate eval/runs/tier_smoke --report-md eval/runs/tier_smoke/report.md --report-json eval/runs/tier_smoke/report.json
```
(Smoke commands execute in Wave 2 INTEGRATE; implementers/testers run only pytest.)

---

## 7. Wave 2

### CP-S04: Backfill, full run, report (INTEGRATE; commands as written)
Preconditions: CP-S01..S03 tested and committed; Ollama running with `qwen2.5:7b-instruct`; backend STOPPED for P1 steps.
```
python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json      # after fix: all consistent
python scripts/backfill_entities.py --all                                              # CPU, est. 12-25 min
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --limit 5 --out eval/runs/tier_smoke
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --out eval/runs/tier_full_p1
  (start backend)
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --out eval/runs/tier_full_p2
python scripts/run_tiered_eval.py --aggregate eval/runs/tier_full_p1 eval/runs/tier_full_p2 --report-md docs/eval_results/tiered_report.md --report-json docs/eval_results/tiered_report.json
```
Entity ablation (SHOULD): run P2 on 30 deterministic T6 questions (`--limit 30`) twice, backend restarted with `graph_expansion.entity.enabled` false then true, then aggregate with `--ablation-off/--ablation-on`. If entity expansion lowers `evidence_key_coverage`, set the config default to `false` and report that honestly. Hand-check about 30 answers (T6) and note the check in the report caveats.

### CP-S05: README
Only after `tiered_report.json` and `index_audit.json` exist: update `README.md`, `docs/ckb_inventory.yaml` (counts only) and `docs/eval.md` using Section 8 wording. Remove or correct the existing unsupported "20-query, 7-tier" README line.

---

## 8. Claim-wording map (filled only from measured artifacts)

| Resume claim | True when | Allowed wording (numbers from artifacts) |
|---|---|---|
| Indexed 256,800 chunks | `index_audit.json` totals | "Built and indexed a corpus of N chunks (M dense-embedded; remaining entries title-only) across K collections" — N, M from audit totals, not rounded up. |
| ~2,600 queries processed | trace row counts + `tiered_report.queries_evaluated` | "Processed N queries across benchmark and eval runs" — N = measured turn_trace rows + tiered-run queries not already traced; state the sum used. |
| Sparse + dense + RRF + cross-encoder rerank | already in code | as written |
| Entity-based knowledge-graph expansion | CP-S02 accepted and backfill done | "spaCy-NER entity graph (E entities, R chunk-entity links) used for post-rerank evidence expansion" with measured E, R; mention ablation outcome if expansion is off. |
| Seven-tier evaluation framework covering ~2,500 queries | CP-S03 accepted and full run done | "Seven-tier evaluation framework over N distinct queries (retrieval accuracy, citation density, answer-evidence alignment)" with N from the report. |
| Evidence sufficiency gating; post-generation citation validation | already in code | as written |

If a measured number is lower than the resume figure, the README states the measured number; the resume wording is adjusted by the user, not the repo.

## 9. Open decisions (none blocking)
None. All thresholds are config values and may be tuned without a spec change.
