# PHASE 2 CONSOLIDATED SPEC (Steps 1–9)

Offline, low-latency, citation-first conversational RAG layer on top of one or more selected CKBs. Thresholds and eval tuning are explicitly deferred.

## Phase 2 goals

- **Offline:** run fully local (Ollama + local DB/indexes).
- **Low latency:** interactive, conversational pace.
- **Citation-first:** every claim is backed by chunk-level citations.
- **Robust:** handles follow-ups, ambiguity, and “not in corpus” cleanly.
- **Reproducible:** log what was retrieved and why.

## Shared artifacts and assumptions

### From Phase 1 (already built)

- Chunk store (SQLite or equivalent): chunk text, rerank_text, chunk metadata, doc metadata, token estimates.
- BM25 index over normalized chunk text.
- Qdrant local collection for dense retrieval with payload fields:
  - `ckb_id, doc_id, chunk_id, doc_type, language, published_at, quality_tier, quality_score, active, boilerplate_flag, duplicate_of, heading_path, page, chunk_index`
- Graph store: adjacency edges, parent edges (explicit cross-doc edges optional but not used online by default).

### Global invariants in Phase 2

- Always restrict to selected CKBs for the session.
- Always rerank (no “rerank only sometimes”).
- Graph expansion is post-rerank (seeded), not early.
- Session memory is not evidence.

---

## STEP 1) Session and CKB selection

### Purpose

Create a session context: selected knowledge bases, answer mode, and persistent session id.

### Inputs

- User-selected `ckb_ids[]`
- User preferences:
  - `answer_mode`: `short | long`
  - citation strictness: always on (fixed)

### Outputs

- `SessionState` initialized:
  - `session_id`
  - `selected_ckb_ids`
  - `answer_mode`
  - empty topic stack, entity registry, last outline
- `SessionContext` passed into later steps

### Requirements

- Must support selecting multiple CKBs.
- Must support changing selected CKBs mid-session (updates `SessionState`).

---

## STEP 2) Query understanding and reformatting (non-LLM)

### Purpose

Turn raw user text (often conversational) into:

- a standalone retrieval query
- structured routing signals
- follow-up resolution without calling an LLM every time

### Inputs

- `user_raw_text`
- `SessionState` (topic stack, entity registry, last outline, last cited docs)

### Outputs: `QueryUnderstandingResult`

Required fields:

- `standalone_query`
- `intent_label`: `lookup | explanation | comparison | timeline | evidence | verification | other`
- `entities[]` (canonical + aliases)
- `expanded_terms[]`
- `time_hints` (optional)
- `needs_resolution + resolution_method`: `direct | probe | clarify`
- `needs_decomposition + subquestion_estimate` (flag only, decomposition later)
- `boost_doc_ids[]` (for follow-ups)
- `filters`: selected `ckb_ids`, optional doc_type/language hints
- `grounding_mode`: `normal | strict`
- ambiguity candidate list and clarify options (if used)

### Mechanisms

- Deterministic normalization and alias expansion.
- Rule-based intent classification.
- NER extraction (spaCy optional but recommended).
- Heuristic coreference + topic-based resolution.
- Multi-hypothesis resolution using cheap retrieval probes when ambiguous.
- Prompt-injection pattern detection to force strict grounding mode.

---

## STEP 3) Retrieval plan router

### Purpose

Convert `QueryUnderstandingResult` + session context into a deterministic `RetrievalPlan`:

- which retrieval components run
- filters/exclusions/boosts
- candidate budgets and rerank pool size
- graph expansion policy
- observability tags

### Inputs

- `QueryUnderstandingResult`
- `SessionState`
- Phase 1 index availability (BM25, Qdrant, graph)

### Output: `RetrievalPlan`

Must include:

- Query forms: `bm25_query, dense_query, expanded_terms, must_have_terms`
- Hard filters: selected CKBs, `active=true`
- Exclusions: boilerplate, duplicates
- Soft boosts: language/doc_type/time/quality; follow-up `boost_doc_ids`
- Retriever enablement: BM25 + dense default on
- Fusion: RRF (`rrf_k` fixed)
- Budgets: `N_bm25, N_dense, N_warm, union_cap`; per-doc caps pre/post rerank
- Rerank: `enabled=true`, `K_rerank` capacity
- Coverage constraints for comparison/multi-entity
- Graph policy: enabled/disabled, `seed_k`, depth, edge allowlist, caps, mini-rerank expansions
- Trace tags

### Default posture

- Default to hybrid retrieval (BM25 + dense + RRF).
- Graph expansion only for explanation/timeline/legal continuity; off for evidence mode.
- Explicit cross-doc graph edges are not used online unless precomputed with high precision.
- Add a policy switch: deep mode can expand explicit edges to depth 2 (adjacent/parent still depth 1).

---

## STEP 4) Candidate generation and fusion

### Purpose

Execute retrieval according to plan and output a clean candidate pool for reranking.

### Inputs

- `RetrievalPlan`
- BM25 index, Qdrant, chunk/doc stores
- Session warm-start info (last cited docs)

### Outputs

- `CandidateSet` (pre-rerank)
- `RetrievalTrace` (counts/timings/exclusions/diversity)

### Responsibilities

- Retrieve top N from BM25 and dense.
- Apply hard filters and exclusions.
- Add warm candidates from boost docs for follow-ups.
- Union and dedupe:
  - canonical replacement for duplicates
  - remove boilerplate
  - overlap dedupe within doc
- Enforce pre-rerank diversity caps (max chunks per doc).
- Apply RRF fusion into single ranked list.
- Apply soft boosts as tie-break nudges.
- Enforce `union_cap`.
- Emit coverage warnings if comparison entities lack representation (no failures here).

---

## STEP 5) Reranking (always on)

### Purpose

Produce final ranked evidence list from fused candidates.

### Inputs

- `RetrievalPlan` (`K_rerank`, text field, per-doc post-rerank cap)
- `CandidateSet`
- Chunk store (fetch `rerank_text`)

### Outputs

- `RerankedEvidenceList` (top K evidence chunks with scores and provenance)
- `RerankTrace` (model used, batch size, timings, cache hits)

### Reranker selection

- Primary: offline cross-encoder reranker (batching required).
- Fallback: deterministic heuristic rerank combining fusion rank, retriever ranks, metadata boosts, proximity signals.

### Diversity shaping

- Enforce post-rerank cap: max chunks per doc in top-K.

### Graph integration (if enabled by Step 3)

- Use top `seed_k` reranked chunks as seeds.
- Expand via allowed edges with strict caps.
- Mini-rerank expansion set and merge into final evidence list with provenance.
- When deep mode, allow two-hop traversal only on explicit edges.

---

## STEP 6) Evidence assembly and context packaging

### Purpose

Turn reranked evidence into a compact, structured context bundle ready for generation.

### Inputs

- `RerankedEvidenceList`
- `RetrievalPlan` intent and grounding mode
- Chunk and doc metadata (title, url/path, date, heading path, page)
- Token estimates per chunk if available

### Outputs: `ContextBundle`

Includes:

- strict grounding instruction block
- query block
- structured evidence block with stable chunk IDs
- citation index mapping IDs to doc metadata
- bundle trace (included/dropped ids and reasons, token estimate)

### Requirements

- Deterministic chunk selection and truncation (no thresholds):
  - preserve diversity, drop lowest-ranked first
  - truncate chunk text if needed
  - keep citation IDs stable
- Grouping:
  - default group by document
  - group by subquestion only when decomposition exists later
- Citation scheme:
  - doc ids `D1..`
  - chunk ids `D1.Ck`
- Document-type handling:
  - tables: include header + minimal rows
  - PDFs/books: include page, heading path
  - legal: include clause/section labels if present

---

## STEP 7) Answer generation (Ollama)

### Purpose

Generate a user answer strictly from the context bundle.

### Inputs

- `ContextBundle`
- `SessionState` answer_mode
- Ollama model config (model name, decoding settings)

### Outputs

- `GeneratedAnswer` (`final_text`, `citations_used`, generation trace)
- `AnswerOutlineMap` for follow-ups

### Requirements

- Strict grounding prompt:
  - only use evidence provided
  - cite every claim with chunk ids
  - say “Not found in selected sources” when missing
  - refuse to speculate
- Two output modes:
  - short: 5–8 bullets, cite every bullet
  - long: multi-paragraph, citations per sentence or per claim cluster
- Post-generation validators:
  - citation id validity
  - format validity
  - one regeneration attempt if invalid
- Graph expansion is not performed here.

---

## STEP 8) Post-generation verification (lightweight)

### Purpose

Ensure the answer is citation-complete and non-speculative.

### Inputs

- `GeneratedAnswer` (or revised output)
- `ContextBundle` allowed citation IDs and evidence texts
- Verification policy config (no thresholds)

### Outputs

- `VerifiedAnswerResult`:
  - `status`: `pass | revised | downgraded_insufficient_evidence`
  - `final_text`
  - issues map + trace

### Checks

- Citation ID validity: all citations exist in bundle.
- Coverage: every claim unit has citation.
  - short: each bullet is a unit
  - long: sentence-based claim units using deterministic “factual language” triggers
- Anti-laundering sanity check (lightweight):
  - entity/keyword overlap between claim unit and cited evidence

### Remediation

- One revise pass using Ollama, or
- Downgrade by removing uncited units and appending “insufficient evidence” statement.

---

## STEP 9) Session memory and reproducibility traces

### Purpose

Turn the system into a conversational agent and enable debugging.

### Inputs

- All artifacts from Steps 2–8 for the completed turn

### Outputs

#### A) Updated `SessionState` (hot)

- selected CKBs, answer mode
- last turn anchors: raw query, standalone query, intent, time hints
- last cited chunk/doc ids
- topic stack (max 5)
- entity registry alias map
- last answer outline map (units with entities and chunk ids)

#### B) Persisted `TurnTrace` (flight recorder)

- plan snapshot
- candidates pre-rerank (top M)
- reranked top K with scores
- context included/dropped ids with reasons
- final answer and citations
- verification status/issues
- timings per step

### Feedback into future turns

- Step 2 uses `SessionState` for:
  - coref/ellipsis resolution
  - “point k” mapping via outline map
  - alias expansion via entity registry
- Step 3 uses `SessionState` for:
  - follow-up boosts to `last_cited_docs`
  - warm candidate pull enabling Step 4 speedups
- Session memory is never treated as evidence for generation.

---

## Deferred (explicitly not in this document)

- Confidence thresholds and “no answer” cutoffs
- Evaluation set design and automated scoring harness
- Final tuning of N/K/caps per hardware and corpora