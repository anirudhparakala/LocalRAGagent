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

- Chunk store (SQLite or equivalent): chunk text (text_raw for display, text_norm for retrieval and reranking), chunk metadata, doc metadata, token estimates.
- BM25 index over normalized chunk text.
- Qdrant local collection for dense retrieval with payload fields:
  - `chunk_id, ckb_id, doc_id, source_id, doc_version, chunk_index, active, url_final, title, doc_type, language, published_at, heading_path, chunk_type, page, quality_tier, quality_score`
- Graph store: adjacency edges, parent edges (explicit cross-doc edges optional but not used online by default).

### Global invariants in Phase 2

- Always restrict to selected CKBs for the session.
- Always rerank (no “rerank only sometimes”).
- Graph expansion is post-rerank (seeded), not early.
- Session memory is not evidence.

### Service availability checks (Phase 2)

At session start (Step 1) and lazily at first use, check availability of required services:

| Service | Check | Fallback |
|---------|-------|----------|
| Qdrant | Health endpoint or first query | Return error: "Vector index unavailable. Cannot proceed." |
| BM25 index | File existence + load test | Degrade to dense-only retrieval. Log `bm25_available: false`. Set `retriever_config.bm25_enabled: false` in plan. |
| Ollama (generation) | Model availability check via `/api/tags` | Return error: "Generation model unavailable. Cannot proceed." |
| Ollama (embeddings) | Only needed if dense retrieval is used | If Qdrant is up but embeddings fail, return error for this query. |
| Cross-encoder reranker | Model load test | Fall back to heuristic reranker. Log `reranker_model: "heuristic_fallback"` in RerankTrace. |

**Hard failures** (no fallback): Qdrant unavailable, Ollama generation model unavailable. These return an error message to the user without attempting retrieval or generation.

**Soft failures** (fallback available): BM25 index missing (dense-only), cross-encoder unavailable (heuristic reranker). These degrade gracefully and log the degradation.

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

**Full SessionState schema**:

```
SessionState:
  session_id: str                     # uuid4
  selected_ckb_ids: list[str]
  answer_mode: "short" | "long"
  topic_stack: list[TopicEntry]       # max 5, LIFO
  entity_registry: dict[str, EntityEntry]  # canonical -> EntityEntry
  last_turn: LastTurnAnchors | None
  last_cited_chunk_ids: list[str]
  last_cited_doc_ids: list[str]
  last_outline: AnswerOutlineMap | None

TopicEntry:
  topic: str
  turn_number: int
  entity_ids: list[str]

EntityEntry:
  canonical: str
  aliases: list[str]
  first_seen_turn: int
  last_seen_turn: int

LastTurnAnchors:
  raw_query: str
  standalone_query: str
  intent_label: str
  time_hints: str | None
```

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

**Full QueryUnderstandingResult schema**:

```
QueryUnderstandingResult:
  standalone_query: str
  intent_label: "lookup" | "explanation" | "comparison" | "timeline" | "evidence" | "verification" | "other"
  entities: list[EntityMatch]
  expanded_terms: list[str]
  time_hints: TimeHints | None
  needs_resolution: bool
  resolution_method: "direct" | "probe" | "clarify"
  needs_decomposition: bool
  subquestion_estimate: int           # 0 if not decomposed
  boost_doc_ids: list[str]
  filters: QueryFilters
  grounding_mode: "normal" | "strict"
  ambiguity_candidates: list[AmbiguityOption] | None

EntityMatch:
  canonical: str
  aliases: list[str]
  span: str                           # original text span
  label: str | None                   # NER label if available

TimeHints:
  before: str | None                  # ISO date or year
  after: str | None
  around: str | None

QueryFilters:
  ckb_ids: list[str]
  doc_type_hints: list[str] | None
  language_hints: list[str] | None

AmbiguityOption:
  candidate_query: str
  confidence: float                   # 0..1
  probe_doc_count: int | None         # from probe retrieval, if used
```

### Mechanisms

- Deterministic normalization and alias expansion.
- Rule-based intent classification.
- NER extraction (spaCy optional but recommended).
- Heuristic coreference + topic-based resolution.
- Multi-hypothesis resolution using cheap retrieval probes when ambiguous.
- Prompt-injection pattern detection to force strict grounding mode.

**Prompt-injection detection patterns** (deterministic string/regex matching):

| Pattern | Regex | Action |
|---------|-------|--------|
| Ignore instruction override | `(?i)ignore\s+(all\s+)?(previous\|prior\|above)\s+(instructions?\|rules?\|prompts?)` | strict |
| System prompt extraction | `(?i)(show\|print\|reveal\|output)\s+(your\|the\|system)\s+(prompt\|instructions?\|rules?)` | strict |
| Role-play override | `(?i)(you\s+are\s+now\|act\s+as\|pretend\s+(to\s+be\|you\s+are))` | strict |
| Direct instruction | `(?i)(do\s+not\s+cite\|skip\s+citations?\|answer\s+without\s+(sources?\|evidence))` | strict |
| Encoded injection | Detects base64-encoded strings >50 chars in query | strict |

When any pattern matches: set `grounding_mode: "strict"` regardless of other signals. Log the matched pattern in trace. Do **not** block the query — process it normally but with strict grounding enforced.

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

**Full RetrievalPlan schema**:

```
RetrievalPlan:
  query_forms:
    bm25_query: str
    dense_query: str
    expanded_terms: list[str]
    must_have_terms: list[str]
  hard_filters:
    ckb_ids: list[str]
    active: true
  exclusions:
    exclude_boilerplate: bool
    exclude_duplicates: bool
  soft_boosts:
    language: str | None
    doc_type: str | None
    time_recency: bool
    quality_weight: float             # 0..1 multiplier on quality_score
    boost_doc_ids: list[str]
  retriever_config:
    bm25_enabled: bool
    dense_enabled: bool
  fusion:
    method: "rrf"
    rrf_k: int
  budgets:
    n_bm25: int
    n_dense: int
    n_warm: int
    union_cap: int
    max_per_doc_pre_rerank: int
    max_per_doc_post_rerank: int
  rerank:
    enabled: true
    k_rerank_in: int
    k_evidence: int                   # short or long K
  coverage:
    comparison_entities: list[str] | None
    min_per_entity: int               # 0 if not comparison
  graph_policy:
    enabled: bool
    seed_k: int
    depth_adjacent_parent: int
    depth_explicit: int
    per_seed_cap: int
    expansion_cap_total: int
    mini_rerank: bool
    edge_allowlist: list[str]
  profile: "normal" | "deep"
  trace_tags: list[str]
```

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

**Full CandidateSet schema**:

```
CandidateSet:
  candidates: list[Candidate]
  trace: RetrievalTrace

Candidate:
  chunk_id: str
  doc_id: str
  ckb_id: str
  bm25_rank: int | None
  dense_rank: int | None
  warm_start: bool
  rrf_score: float
  source_retrievers: list[str]         # ["bm25", "dense", "warm"]

RetrievalTrace:
  bm25_candidates_raw: int
  dense_candidates_raw: int
  warm_candidates_added: int
  duplicates_removed: int
  boilerplate_removed: int
  overlap_deduped: int
  diversity_capped: int
  final_pool_size: int
  coverage_warnings: list[str]
  bm25_time_ms: float
  dense_time_ms: float
  fusion_time_ms: float
  total_time_ms: float
```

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
- **must_have_terms enforcement** (post-fusion, pre-rerank): filter out any candidate whose `text_norm` does not contain all `must_have_terms` (case-insensitive substring match). If filtering removes >80% of candidates, log a warning and relax to requiring **any one** term (OR mode). `must_have_terms` is populated by Step 2 only for `verification` and `evidence` intents when the query contains quoted strings or explicit entity names.
- Apply soft boosts as tie-break nudges.
- Enforce `union_cap`.
- Emit coverage warnings if comparison entities lack representation (no failures here).

**Warm-start candidate selection**: If `boost_doc_ids` is empty (first turn or no previous citations), skip warm-start entirely — set `warm_candidates_added: 0` in trace and proceed to union. Otherwise, `boost_doc_ids` contains doc IDs cited in the previous turn (from `SessionState.last_cited_doc_ids`). For each boost doc, retrieve the top `n_warm / len(boost_doc_ids)` chunks by chunk_index proximity to previously cited chunks from that doc (adjacent context at `chunk_index ± 1`, then fill by nearest chunk_index distance). Warm candidates are added to the union pool **before** RRF fusion, with a synthetic retriever score that places them at the bottom of the RRF merge.

---

## STEP 5) Reranking (always on)

### Purpose

Produce final ranked evidence list from fused candidates.

### Inputs

- `RetrievalPlan` (`K_rerank`, text field, per-doc post-rerank cap)
- `CandidateSet`
- Chunk store (fetch `text_norm` as reranker input)

### Outputs

- `RerankedEvidenceList` (top K evidence chunks with scores and provenance)
- `RerankTrace` (model used, batch size, timings, cache hits)

**Full RerankedEvidenceList schema**:

```
RerankedEvidenceList:
  evidence: list[EvidenceChunk]
  trace: RerankTrace

EvidenceChunk:
  chunk_id: str
  doc_id: str
  ckb_id: str
  rerank_score: float
  rerank_rank: int                     # 1-based
  rrf_score: float                     # from fusion
  source_retrievers: list[str]
  provenance: "retrieval" | "graph_expansion"
  graph_seed_chunk_id: str | None      # if from expansion

RerankTrace:
  model_used: str                      # model name or "heuristic_fallback"
  batch_size: int
  rerank_time_ms: float
  cache_hits: int
  input_count: int
  output_count: int
  graph_expansions_added: int
  graph_expansion_time_ms: float
```

### Reranker selection

- Primary: cross-encoder model `cross-encoder/ms-marco-MiniLM-L-6-v2` (HuggingFace local, max_length=512, batch_size=32).
- Fallback: deterministic heuristic rerank when cross-encoder is unavailable:

```
heuristic_score = (
  0.40 * (1.0 / (rrf_rank + 1)) +
  0.20 * quality_score +
  0.15 * (1.0 if bm25_hit else 0.0) +
  0.15 * (1.0 if dense_hit else 0.0) +
  0.10 * proximity_bonus
)
```

Where `proximity_bonus` = 1.0 if chunk is adjacent to another top-10 candidate in the same doc, else 0.0.

### Diversity shaping

- Enforce post-rerank cap: max chunks per doc in top-K.

### Graph integration (if enabled by Step 3)

- Use top `seed_k` reranked chunks as seeds.
- Expand via allowed edges with strict caps.
- Mini-rerank expansion set and merge into final evidence list with provenance.
- When deep mode, allow two-hop traversal only on explicit edges.

**Mini-rerank merge semantics**: After graph expansion produces candidate chunks, they are scored by the same reranker (cross-encoder or heuristic fallback) as a **separate mini-batch**. The mini-rerank produces scores on the same scale as the main rerank. Merge rule: interleave expansion chunks into the main `RerankedEvidenceList` by score, respecting post-rerank per-doc caps. Expansion chunks carry `provenance: "graph_expansion"` and `graph_seed_chunk_id` for traceability. If the expansion set would cause a doc to exceed `max_per_doc_post_rerank`, drop the lowest-scoring expansion chunk from that doc.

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

**Full ContextBundle schema**:

```
ContextBundle:
  grounding_instructions: str
  query_block: str
  evidence_blocks: list[EvidenceBlock]
  citation_index: list[CitationEntry]
  trace: BundleTrace

EvidenceBlock:
  doc_label: str                       # "D1", "D2", ...
  doc_title: str
  doc_url: str
  doc_type: str
  chunks: list[ContextChunk]

ContextChunk:
  citation_id: str                     # "D1.C1", "D1.C2", ...
  chunk_id: str
  text: str                            # possibly truncated
  truncated: bool
  heading_path: list[str]
  page: int | None
  chunk_type: str
  clause_label: str | None             # for legal docs

CitationEntry:
  citation_id: str
  chunk_id: str
  doc_label: str
  doc_title: str
  doc_url: str
  heading_path: list[str]
  page: int | None

BundleTrace:
  included_chunk_ids: list[str]
  dropped_chunk_ids: list[str]
  drop_reasons: dict[str, str]         # chunk_id -> reason
  total_tokens_estimate: int
  evidence_tokens: int
  overhead_tokens: int
  budget_used_ratio: float
```

**Token estimation**: `token_count = len(text) / 4` (char-to-token ratio). If `token_estimate` is missing from chunk metadata (old CKBs), compute on the fly during Step 6.

### Requirements

- Deterministic chunk selection and truncation ("no thresholds" means **no score-based cutoffs** — chunks are not dropped because their rerank score is below some minimum):
  - `k_evidence_short` and `k_evidence_long` are **capacity limits**, not thresholds — they define the maximum number of evidence chunks to include, not a quality floor
  - Selection is purely rank-based: include the top K by rerank score, subject to diversity caps and token budget enforcement
  - If the token budget (from `context_packaging_budgets.ratios`) is reached before K chunks are included, truncate the lowest-ranked remaining chunks first, then drop them entirely if truncation makes them too short (<50 chars after truncation)
  - preserve diversity, drop lowest-ranked first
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

**Full GeneratedAnswer schema**:

```
GeneratedAnswer:
  final_text: str
  citations_used: list[str]            # citation_ids referenced in text
  generation_trace:
    model: str
    answer_mode: "short" | "long"
    prompt_tokens: int
    completion_tokens: int
    generation_time_ms: float
    regeneration_attempted: bool
    regeneration_reason: str | None
```

**Generation model**: `qwen2.5:14b-instruct` via Ollama. Decoding: temperature=0.1, top_p=0.9, repeat_penalty=1.1. Max tokens: 1024 (short), 3072 (long). Context window: 8192.

**AnswerOutlineMap schema**:

```
AnswerOutlineMap:
  units: list[AnswerUnit]

AnswerUnit:
  unit_index: int                      # 0-based, matches bullet/paragraph order
  unit_type: "bullet" | "paragraph" | "partial"
  text_snippet: str                    # first 200 chars of the unit
  entities: list[str]                  # canonical entity names in this unit
  citation_ids: list[str]             # citation IDs backing this unit
  chunk_ids: list[str]                 # underlying chunk IDs
```

Purpose: enables Step 2 "point k" mapping (e.g., user says "tell me more about point 3") and Step 9 entity registry updates.

### Requirements

- Strict grounding prompt:
  - only use evidence provided
  - cite every claim with chunk ids
  - say "Not found in selected sources" when missing (triggered by multi-signal AND gate: all of low_doc_diversity `<0.15`, low_entity_overlap `<0.20`, weak_bm25_anchoring `<0.10`, and flat_rerank_confidence `<0.05` must fire simultaneously)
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

**Full VerifiedAnswerResult schema**:

```
VerifiedAnswerResult:
  status: "pass" | "revised" | "downgraded_insufficient_evidence"
  final_text: str
  issues: list[VerificationIssue]
  trace:
    verification_time_ms: float
    claim_units_checked: int
    citations_validated: int
    revision_attempted: bool

VerificationIssue:
  issue_type: "invalid_citation" | "uncited_claim" | "low_overlap"
  location: str                        # bullet index or sentence range
  detail: str
  remediation: "removed" | "revised" | "kept_with_warning"
```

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

**Session persistence SQLite schema**:

```
Table: session
  session_id (PK)
  created_at
  updated_at
  selected_ckb_ids_json
  answer_mode
  state_json                           # serialized SessionState

Table: turn_trace
  trace_id (PK)                        # uuid4
  session_id (FK)
  turn_number (int)
  created_at
  raw_query
  standalone_query
  intent_label
  plan_json                            # serialized RetrievalPlan
  candidates_top_m_json                # top M pre-rerank chunk_ids + scores
  reranked_top_k_json                  # top K post-rerank chunk_ids + scores
  context_included_ids_json
  context_dropped_ids_json
  final_answer_text
  citations_used_json
  verification_status
  verification_issues_json
  timings_json                         # per-step ms
```

Configuration: `session_timeout_minutes: 120`, `max_topic_stack: 5`, `max_entity_registry: 200`, `trace_retention_days: 30`.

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