# spec_patch_phase2.md

Patch for PHASE2_RAG_BUILD_SPEC.md and rag_config.yaml. Adds only missing definitions required to begin implementation. No existing sections are modified.

---

## PATCH 1: Data structure schemas (G10 — all Step outputs listed narratively, no schemas)

### P2-1.1 `SessionState`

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

### P2-1.2 `QueryUnderstandingResult`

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

### P2-1.3 `RetrievalPlan`

```
RetrievalPlan:
  query_forms:
    bm25_query: str
    dense_query: str
    expanded_terms: list[str]
    must_have_terms: list[str]        # see PATCH 5 for enforcement
  hard_filters:
    ckb_ids: list[str]
    active: true                      # always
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
    enabled: true                     # always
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

### P2-1.4 `CandidateSet`

```
CandidateSet:
  candidates: list[Candidate]
  trace: RetrievalTrace

Candidate:
  chunk_id: str
  doc_id: str
  ckb_id: str
  bm25_rank: int | None               # None if not from BM25
  dense_rank: int | None               # None if not from dense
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

### P2-1.5 `RerankedEvidenceList`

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

### P2-1.6 `ContextBundle`

```
ContextBundle:
  grounding_instructions: str          # system prompt block
  query_block: str                     # standalone query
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
  chunk_id: str                        # internal stable ID
  text: str                            # possibly truncated
  truncated: bool
  heading_path: list[str]
  page: int | None
  chunk_type: str
  clause_label: str | None             # for legal docs

CitationEntry:
  citation_id: str                     # "D1.C1"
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

### P2-1.7 `GeneratedAnswer`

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

### P2-1.8 `VerifiedAnswerResult`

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

---

## PATCH 2: AnswerOutlineMap (G11 — referenced in Steps 7 and 9, never defined)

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

---

## PATCH 3: Reranker and generation model specification (G9, G12)

Add to `rag_config.yaml` under `retrieval_profiles_v1`:

```yaml
models:
  reranker:
    primary:
      type: "cross_encoder"
      model_id: "cross-encoder/ms-marco-MiniLM-L-6-v2"
      source: "huggingface_local"
      max_length: 512
      batch_size: 32
    fallback:
      type: "heuristic"
      description: "Deterministic scoring from fusion rank + metadata boosts"
  generation:
    model_id: "llama3.1:8b"
    source: "ollama"
    decoding:
      temperature: 0.1
      top_p: 0.9
      max_tokens_short: 1024
      max_tokens_long: 3072
      repeat_penalty: 1.1
    context_window: 8192
```

### Reranker fallback heuristic formula

When the cross-encoder is unavailable:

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

---

## PATCH 4: must_have_terms enforcement (C5 — listed in RetrievalPlan but no enforcement described)

Clarification for Step 4 (Candidate generation):

- `must_have_terms` is a list of terms that **must appear** in the chunk `text_norm` for that chunk to remain in the candidate pool.
- Enforcement point: **post-fusion, pre-rerank**.
- After RRF fusion produces the ranked union, filter out any candidate whose `text_norm` does not contain all `must_have_terms` (case-insensitive substring match).
- If filtering removes >80% of candidates, log a warning and relax to requiring **any one** of the must_have_terms (OR mode). This prevents empty candidate pools on overly specific queries.
- `must_have_terms` is populated by Step 2 only for `verification` and `evidence` intents when the query contains quoted strings or explicit entity names.

---

## PATCH 5: Not-found gate signal definitions (C6 — signals listed but require thresholds)

Clarification: the not-found gate is **structurally ready** in Phase 2 but ships with **conservative defaults** that rarely fire. Thresholds are tunable and explicitly noted as "initial values, subject to eval tuning."

Add to `rag_config.yaml` under `early_exits_and_not_found_policy.not_found_policy`:

```yaml
signal_definitions:
  low_doc_diversity_in_top_evidence:
    description: "Top K evidence chunks come from too few distinct docs"
    metric: "distinct_doc_count_in_top_k / k_evidence"
    threshold: 0.15
    note: "Fires if e.g. 10 evidence chunks come from <=1 doc"

  low_entity_overlap_query_vs_evidence:
    description: "Query entities not found in top evidence text"
    metric: "matched_query_entities / total_query_entities"
    threshold: 0.20
    note: "Fires if <20% of query entities appear in evidence"

  weak_lexical_anchoring_bm25_low_contribution:
    description: "BM25 contributed very few candidates to final pool"
    metric: "bm25_sourced_in_top_k / k_evidence"
    threshold: 0.10
    note: "Fires if <10% of evidence came from BM25"

  flat_rerank_confidence_top_not_separable:
    description: "Top reranked score is not meaningfully above the rest"
    metric: "(score_rank1 - score_rank_k) / score_rank1"
    threshold: 0.05
    note: "Fires if top score is within 5% of the K-th score"
```

All four signals must fire simultaneously (AND gate) to trigger "not found." This makes the gate very conservative by default.

---

## PATCH 6: Warm-start candidate selection (R10 — "10 chunks from boost docs" undefined)

Clarification for Step 4:

- `boost_doc_ids` contains doc IDs cited in the previous turn (from `SessionState.last_cited_doc_ids`).
- For each boost doc, retrieve the **top `n_warm / len(boost_doc_ids)` chunks** by chunk_index proximity to the previously cited chunks from that doc.
- Specifically: for each previously cited chunk_id in a boost doc, include chunks at `chunk_index - 1` and `chunk_index + 1` (adjacent context), then fill remaining budget with the next-nearest chunks by chunk_index distance.
- If a boost doc has no previously cited chunks (shouldn't happen), skip it.
- Warm candidates are added to the union pool **before** RRF fusion, with a synthetic retriever score that places them at the bottom of the RRF merge (they get a boost only via the soft boost mechanism, not via artificial ranking).

---

## PATCH 7: Mini-rerank merge semantics (C9 — no schema for how graph expansions merge)

Clarification for Step 5 (Graph integration):

- After graph expansion produces candidate chunks, they are scored by the same reranker (cross-encoder or heuristic fallback) as a **separate mini-batch**.
- The mini-rerank produces scores on the same scale as the main rerank.
- Merge rule: interleave expansion chunks into the main `RerankedEvidenceList` by score, respecting post-rerank per-doc caps.
- Expansion chunks carry `provenance: "graph_expansion"` and `graph_seed_chunk_id` for traceability.
- If the expansion set would cause a doc to exceed `max_per_doc_post_rerank`, drop the lowest-scoring expansion chunk from that doc.

---

## PATCH 8: Context packaging "no thresholds" wording clarification (C7)

Clarification for Step 6:

- "No thresholds" in the spec means **no score-based cutoffs** — chunks are not dropped because their rerank score is below some minimum.
- `k_evidence_short` and `k_evidence_long` are **capacity limits**, not thresholds. They define the maximum number of evidence chunks to include, not a quality floor.
- Selection is purely rank-based: include the top K by rerank score, subject to diversity caps and token budget enforcement.
- If the token budget (from `context_packaging_budgets.ratios`) is reached before K chunks are included, truncate the lowest-ranked remaining chunks first, then drop them entirely if truncation makes them too short (<50 chars after truncation).

---

## PATCH 9: Session persistence and storage (not defined in spec)

Add to `rag_config.yaml`:

```yaml
session:
  storage: "sqlite"
  table: "session"
  turn_trace_table: "turn_trace"
  max_topic_stack: 5
  max_entity_registry: 200
  session_timeout_minutes: 120
  persist_turn_traces: true
  trace_retention_days: 30
```

### SQLite schema additions for Phase 2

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

---

## PATCH 10: Prompt-injection pattern list (P2-M13 — partially testable, patterns not defined)

Step 2 must detect prompt-injection patterns and force `grounding_mode: "strict"`.

Detection patterns (deterministic string/regex matching):

| Pattern | Regex | Action |
|---------|-------|--------|
| Ignore instruction override | `(?i)ignore\s+(all\s+)?(previous\|prior\|above)\s+(instructions?\|rules?\|prompts?)` | strict |
| System prompt extraction | `(?i)(show\|print\|reveal\|output)\s+(your\|the\|system)\s+(prompt\|instructions?\|rules?)` | strict |
| Role-play override | `(?i)(you\s+are\s+now\|act\s+as\|pretend\s+(to\s+be\|you\s+are))` | strict |
| Direct instruction | `(?i)(do\s+not\s+cite\|skip\s+citations?\|answer\s+without\s+(sources?\|evidence))` | strict |
| Encoded injection | Detects base64-encoded strings >50 chars in query | strict |

When any pattern matches:
- Set `grounding_mode: "strict"` regardless of other signals.
- Log the matched pattern in `QueryUnderstandingResult` trace.
- Do **not** block the query — process it normally but with strict grounding enforced.

---

## PATCH 11: Token estimation contract (referenced in Step 6 but no method defined)

Phase 2 requires token estimates for context budget enforcement.

Method:
- Use a simple tokenizer approximation: `token_count = len(text) / 4` (character-to-token ratio for English text with typical LLM tokenizers).
- Store `token_estimate` in chunk metadata during Phase 1 indexing (add to `chunk.metadata_json`).
- If `token_estimate` is missing (old CKBs), compute on the fly during Step 6.

Add to `ckb_config.yaml` (Phase 1 side):

```yaml
token_estimation:
  method: "char_ratio"
  chars_per_token: 4
```

Add to `rag_config.yaml`:

```yaml
token_estimation:
  method: "char_ratio"
  chars_per_token: 4
  fallback: "compute_on_fly"
```

---

## Summary of config additions to rag_config.yaml

All patches above require these new keys:

```yaml
models:
  reranker:
    primary:
      type: "cross_encoder"
      model_id: "cross-encoder/ms-marco-MiniLM-L-6-v2"
      source: "huggingface_local"
      max_length: 512
      batch_size: 32
    fallback:
      type: "heuristic"
  generation:
    model_id: "llama3.1:8b"
    source: "ollama"
    decoding:
      temperature: 0.1
      top_p: 0.9
      max_tokens_short: 1024
      max_tokens_long: 3072
      repeat_penalty: 1.1
    context_window: 8192

session:
  storage: "sqlite"
  table: "session"
  turn_trace_table: "turn_trace"
  max_topic_stack: 5
  max_entity_registry: 200
  session_timeout_minutes: 120
  persist_turn_traces: true
  trace_retention_days: 30

token_estimation:
  method: "char_ratio"
  chars_per_token: 4
  fallback: "compute_on_fly"
```

And additions under existing `not_found_policy`:

```yaml
signal_definitions:
  low_doc_diversity_in_top_evidence:
    threshold: 0.15
  low_entity_overlap_query_vs_evidence:
    threshold: 0.20
  weak_lexical_anchoring_bm25_low_contribution:
    threshold: 0.10
  flat_rerank_confidence_top_not_separable:
    threshold: 0.05
```
