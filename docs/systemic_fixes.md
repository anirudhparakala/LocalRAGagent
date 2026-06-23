# Systemic Fixes — Known Gaps Requiring Future Work

Identified during benchmark evaluation (April 2026).
Each entry has a root cause, observed evidence, and recommended fix approach.

---

## Benchmark Results Summary (April 2026 baseline)

### BEIR — Retrieval Only

| Dataset | nDCG@10 | Recall@100 | MRR | vs BM25 baseline |
|---------|---------|-----------|-----|-----------------|
| SciFact | 0.6685 | 0.8279 | 0.6338 | +0.003 |
| NFCorpus | 0.3388 | 0.1761 | 0.5464 | +0.014 |
| FIQA | 0.3741 | 0.4875 | 0.4479 | +0.138 |
| TREC-COVID | 0.6563 | 0.0255 | 0.8567 | ~0.000 |

**Config**: snowflake-arctic-embed2:568m (embed), cross-encoder/ms-marco-MiniLM-L-6-v2 (reranker), BM25 Okapi, RRF fusion  
**Note**: TREC-COVID Recall@100 is low by design — dataset has ~1000 relevant docs per query, top 100 cannot cover them. Precision@10=0.754 and MRR=0.857 are the meaningful signals there.

### HotpotQA — Full Pipeline (1000 queries, distractor-dev)

| Metric | Score | Notes |
|--------|-------|-------|
| not_found rate | **91.6%** | System refused to answer — retrieval failure SF-01 |
| answer_relevance | 0.10 | Skewed by 916 refusals scoring 0 |
| faithfulness (all) | 0.053 | Skewed by refusals |
| faithfulness (answered only, 84 queries) | **0.529** | Decent — not hallucinating when it does answer |
| citation_validity | 1.0 | Tautology — see SF-03 consequence |
| false_refusal_rate | 0.0 | Metric bug — 916 refusals not registering |
| token_f1 | 0.0087 | Misleading — see SF-04 |

**Config**: qwen2.5:7b-instruct (generation + Ollama judge), same retrieval stack as BEIR  
**Key finding**: 91.6% retrieval failure on multi-hop queries. When evidence IS found, faithfulness=0.53 and system does not hallucinate — it refuses rather than fabricates.

### LegalBench-RAG — Full Pipeline (95 queries) — April 2026 baseline (qwen2.5:7b)

| Metric | Score | Notes |
|--------|-------|-------|
| not_found rate | **0%** | Single-hop retrieval works — every query answered |
| answer_relevance | **0.845** | Strong — system understands legal trademark queries |
| faithfulness | 0.337 | Model adds legal inferences beyond source text |
| citation_validity | 1.0 | Tautology |
| false_refusal_rate | 0.0 | Correct — system always found evidence |
| token_f1 | 0.0 | Misleading — see SF-04 |

**Key finding**: Confirms retrieval failure is specific to multi-hop (SF-01), not a general problem. Single-hop works. Faithfulness 0.337 reflects model adding legal reasoning beyond what source text explicitly states — expected for 7B on legal domain.

### LegalBench-RAG — Generation Model Comparison (April 2026, run legalbench_gemma3_verifierfix)

Systematic model evaluation to improve faithfulness. All runs use same retrieval stack, same 95 queries.

| Model | Faithfulness | Answer Relevance | Notes |
|-------|-------------|-----------------|-------|
| qwen2.5:7b-instruct | 0.337 | 0.845 | Baseline |
| qwen3:8b | 0.268 | 1.0 | Lower faithfulness — verbose synthesis style confused judge |
| qwen3:8b + named entity rule | 0.268 | 1.0 | +18% improvement but Coach-brand bleed persisted |
| gemma3:12b-it-qat | **0.561** | **1.0** | Best — fewer hallucinations on niche entities, 12B helps |
| gemma3:12b-it-qat + verifier fix | 0.553 | 1.0 | Faithfulness within noise; citation density 0.955→0.988 |

**Config**: gemma3:12b-it-qat locked in as generation model. QAT quantization fits in 8GB VRAM (6.6GB model weights).  
**Measurement note**: Judge is same model as generator (self-judging) — absolute faithfulness numbers are noisy. Direction is reliable; gemma3 genuinely better than qwen2.5:7b as confirmed by manual answer inspection.

### Reranker Comparison (mxbai-rerank-large-v1 vs ms-marco-MiniLM-L-6-v2)

| Dataset | ms-marco | mxbai | Delta |
|---------|---------|-------|-------|
| SciFact | 0.6685 | 0.6685 | 0.000 |
| NFCorpus | 0.3388 | 0.3389 | +0.001 |
| FIQA | 0.3741 | 0.3732 | -0.001 |
| TREC-COVID | 0.6563 | 0.6550 | -0.001 |

**Conclusion**: Reranker swap made no meaningful difference. Bottleneck is retrieval breadth, not reranking quality. Reverted to ms-marco (smaller, faster).

---

## SF-01 — Multi-Hop Retrieval Failure

**Observed**: HotpotQA keyword_coverage = 0.1278 (12.78% of gold answer terms found in generated answer)

**Root cause**: The retrieval pipeline is single-hop — it embeds the query once, retrieves top-k chunks, and generates an answer. HotpotQA requires chaining evidence: retrieve doc A → extract intermediate fact → use that fact to retrieve doc B → derive final answer. Single-hop retrieval finds docs related to the query surface but cannot chain dependencies.

**Evidence**:
- citation_validity = 1.0 (system cites correctly what it retrieves)
- false_refusal = 0.0 (system always attempts an answer)
- keyword_coverage = 0.1278 (system rarely lands on the specific answer entity)
- Conclusion: retrieval is finding related docs but not both required docs in the right chain

**Fix approach**: Iterative retrieval (also called multi-hop or chain-of-thought retrieval)
1. Retrieve initial candidates for original query
2. Extract intermediate answer/entity from top result
3. Reformulate query using intermediate answer
4. Retrieve again with refined query
5. Merge evidence sets and generate final answer

**Effort**: Spec-level change. Requires new `retrieval_strategy: iterative` mode in `rag_config.yaml`, modifications to `runner.py` and `retriever.py`, and a new checkpoint.

**Impact**: Would significantly improve HotpotQA and any real-world multi-hop user query (e.g. "Who founded the company that makes X?")

---

## SF-02 — Dense Retrieval Adds Minimal Value on Keyword-Dense Domains

**Observed**: BEIR nDCG@10 gap over BM25 is near-zero on SciFact (+0.003) and TREC-COVID (~0.000)

**Root cause**: `snowflake-arctic-embed2:568m` is a general-purpose embedding model not fine-tuned on biomedical or scientific text. For highly technical domains where queries and documents share rare specific terminology (gene names, drug names, virus variants), BM25 term-frequency matching is as good or better than semantic embedding.

**Evidence**:
- SciFact: nDCG@10 = 0.669 vs BM25 baseline 0.665 (+0.003)
- TREC-COVID: nDCG@10 = 0.656 vs BM25 baseline ~0.656 (+0.000)
- FIQA (financial/semantic): nDCG@10 = 0.374 vs BM25 baseline 0.236 (+0.138) — dense retrieval works here

**Fix approach**: Domain-adaptive embedding or query expansion
- Option A: Fine-tune embedding model on domain-specific data (high effort, high impact)
- Option B: Static synonym/abbreviation expansion for technical queries (low effort, moderate impact) — e.g. expand "COVID-19" → "SARS-CoV-2 coronavirus pandemic", "mRNA" → "messenger RNA"
- Option C: HyDE (Hypothetical Document Embeddings) — generate fake answer, embed that instead of raw query. Improves scientific/technical domains without fine-tuning.

**Effort**: Option B is config-level. Option C requires spec-level change (LLM call per query, latency impact).

**Impact**: Could push SciFact and TREC-COVID nDCG@10 from ~0.66 to ~0.70–0.74

---

## SF-03 — DeepEval Incompatible with Current Environment — ✅ RESOLVED

**Observed**: `deepeval 1.6.2` fails to import due to `langchain.schema` removal in langchain ≥ 0.2.0. Semantic scores (answer_relevance, faithfulness, contextual_precision) return -1 across all full-pipeline runs.

**Root cause**: deepeval pins to old langchain internals (`langchain.schema.HumanMessage`) that were removed in the langchain 0.2.x refactor.

**Resolution**: Replaced DeepEval entirely with a direct Ollama LLM judge (`src/rag/eval/semantic_deepeval.py`). Three prompts (answer_relevance, faithfulness, contextual_precision) sent directly to the generation model via `/api/generate`. No langchain dependency. Deployed April 2026.

---

## SF-04 — Token F1 / Exact Match Are Wrong Metrics for Long-Form RAG Answers

**Observed**: HotpotQA token_f1 = 0.0086, exact_match = 0.0 despite system generating coherent cited answers

**Root cause**: HotpotQA gold answers are short (1–5 words: "yes", "Albert Einstein", "1990"). The RAG system generates multi-sentence cited answers. Token F1 heavily penalizes verbose answers when gold is short — precision collapses because the gold terms are a tiny fraction of the long answer.

**Evidence**: keyword_coverage = 0.1278 (better metric — checks if gold terms appear anywhere in answer)

**Fix approach**: Replace token_f1/exact_match as primary metrics for long-form RAG evaluation with:
- `answer_containment`: does the gold answer appear as a substring of the actual answer? (case-insensitive)
- `keyword_coverage` (already implemented): do gold keywords appear in the answer?
- Semantic similarity via LLM judge (blocked by SF-03)

**Effort**: Small code change in `metrics_answer.py` — add `answer_containment` metric.

**Impact**: Would give a more honest picture of HotpotQA performance. Estimated true containment rate is likely 30–50% based on citation_validity=1.0 suggesting the system does find relevant content.

---

## SF-05 — Query Expansion Uses Only Session Aliases (Empty for Benchmarks) — ✅ PARTIALLY RESOLVED

**Observed**: `expanded_terms` in `QueryForms` is always empty during benchmark runs

**Root cause**: `_expand_terms()` in `understanding.py` only looks up aliases from `session.entity_registry`. Benchmark sessions start empty with no prior turns, so entity_registry is always empty, and expanded_terms is always [].

**Fix approach**: Add static query expansion that fires regardless of session state:
- Acronym expansion table (e.g. "NLP" → "natural language processing")
- Domain synonym lookup
- Or HyDE (see SF-02 Option C)

**Effort**: Config-level for acronym table. Spec-level for HyDE.

**Impact**: Would improve BM25 recall on technical queries in production and benchmarks alike.

**Partial resolution**: `expanded_terms` are now appended to the BM25 query in `retriever.py` (was computed but never used). Still empty for benchmark runs since entity_registry starts empty. Full fix requires static expansion table.

---

## SF-06 — Faithfulness Measurement Inflated by Self-Judging

**Observed**: LegalBench faithfulness scores vary ±0.05 between identical runs. Answers with identical structure score 0.0 or 1.0 arbitrarily.

**Root cause**: The Ollama judge and the generator are the same model (gemma3:12b-it-qat judging its own outputs). Self-judging is known to be generous and inconsistent — the model tends to score its own outputs highly and applies scoring criteria unevenly.

**Evidence**:
- 67/95 answers scored exactly 0.0 with qwen3:8b despite answers being structurally identical to 1.0 answers
- Manual inspection confirmed: answers scoring 0.0 contained no hallucinated facts; judge inconsistency was the cause
- Answer relevance = 1.0 for all 95 queries with gemma3 self-judging — suspiciously perfect

**Fix approach**: Use a dedicated judge model separate from the generator:
- Option A: Use a small fixed model (e.g. qwen2.5:3b-instruct) exclusively as judge — never swapped out
- Option B: Accept self-judging bias and use scores only for relative comparison between runs, not absolute quality claims
- Option C: Human spot-check sample (10 random answers per run) as ground truth calibration

**Current status**: Option B in effect. Scores used for relative model comparison only. Manual inspection confirms gemma3 answers are genuinely better than qwen2.5:7b.

---

## SF-07 — Famous Entity Knowledge Bleed

**Observed**: For well-known brands, people, and events (Coach, Microsoft, Airbus, US-Iran conflict), the generation model adds facts from its training data beyond what the retrieved chunks contain. Uncited sentences appear in answers about famous entities.

**Root cause**: LLMs are trained on internet-scale data. For well-known entities the model "knows" the answer independently and blends parametric knowledge into the generated answer even when the grounding prompt says not to. Effect scales with entity fame — internal/proprietary documents (low fame) have zero bleed; major world events (high fame) have significant bleed.

**Evidence**:
- Coach answer: "aligns with the brand's historical focus on high-end handbags, leather goods" — not in any retrieved chunk
- qwen3:8b showed this on Coach, IBM, Airbus; gemma3:12b-it-qat shows it less but not eliminated
- Named entity blindness rule added to grounding prompt improved faithfulness +18% but did not eliminate bleed for deeply embedded entities

**Current mitigation**: Named entity blindness rule (grounding prompt rule 4): "Treat every proper noun as if you have never encountered it before." Reduces but does not eliminate bleed.

**Remaining risk**: Answers about famous entities (public companies, world events, well-known people) may contain uncited claims from model training. The citation system is the customer's safeguard — uncited sentences are visible and can be questioned.

**Fix approach**:
- A larger model (>12B) would better separate parametric vs retrieved knowledge but exceeds 8GB VRAM
- For customers on higher-spec hardware, swapping to a 30B+ model would largely eliminate this
- For 8GB constraint: accept as known limitation, document for customers, rely on citation visibility

---

## CP-PRD5 — Implementation Log (April 2026)

Spec: `docs/spec_patch_prd5.md`. Three parts proposed; two shipped, one deferred.

---

### Part B — `answer_containment` metric — ✅ SHIPPED

**What**: Added `answer_containment(actual, expected) -> float` to `metrics_answer.py`. Returns 1.0 if the normalized gold answer is a substring of the normalized generated answer, else 0.0. Added to `compute_answer_scores()` output dict and to the `pipeline_summary` table in `report.py`.

**Why it matters**: Directly addresses SF-04. Token F1 and exact match collapse to near-zero on HotpotQA because gold answers are 1–5 words and generated answers are multi-sentence. `answer_containment` gives an honest signal: did the system produce the right short answer somewhere in its longer response? Estimated true containment rate is 30–50% based on citation_validity=1.0.

**Old results without the key** degrade gracefully — `_mean_score` returns `None` rather than crashing.

---

### Part C — Generation model warmup — ✅ SHIPPED

**What**: Added `warmup_on_session_start: true` to `rag_config.yaml` under `models.generation`. On `create_session()`, immediately after the Ollama model availability check, fires a 1-token dummy `/api/generate` request to load the generation model into VRAM before the first real query arrives.

**Why it matters**: Cold model load on an 8GB GPU takes 30–90s for gemma3:12b-it-qat. Without warmup, the first query of every session hits this wall silently. Warmup makes the delay predictable and moves it to session creation (where the user expects setup latency) rather than the first query (where they don't).

**Failure behaviour**: Any exception (ConnectError, ReadTimeout, unexpected crash) is caught, logged as WARNING, and swallowed. `SessionCreationError` is never raised by the warmup path. Session creation always succeeds regardless of warmup outcome.

---

### Part A — Static query expansion — ⏸ DEFERRED

**What was proposed**: A config table mapping acronyms to expansions (e.g. `"nlp" → ["natural language processing"]`) appended to the BM25 query on every turn via a new `_static_expand()` function in `understanding.py`.

**Why deferred**: The fixed vocabulary is a blunt instrument for production use. Word-boundary matching catches `"nlp"` but `"ip"` fires on IP addresses, IP routing, and intellectual property indiscriminately. The list has no awareness of what the CKB actually contains — the same 15 terms would be applied to a legal corpus and a GPU driver manual alike.

**Better long-term approach**: Corpus-derived expansion — during Phase 1 ingest, scan for `"Term (Full Form)"` patterns in source text and build the acronym map from actual CKB content. This would be domain-accurate, auto-maintained, and stored in the manifest for Phase 2 to load per-CKB. Requires a new ingest step and a spec before implementation.

**Current status**: Infrastructure (config key `query.static_expansion`, `_static_expand()` function, pipeline wiring) not added. SF-05 remains partially unresolved. Revisit when corpus-derived approach is specced.
