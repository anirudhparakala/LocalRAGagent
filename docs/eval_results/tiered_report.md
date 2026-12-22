# Tiered evaluation report

Generated: 2026-12-22T19:39:43+00:00
Git commit: `78fa3835929633375c1e02aa7151bee5f107d45e`
SHA-256 `eval_tiers.yaml`: `5fabb97b9d2c1452f4af5e911b754e3796c2cd7b10c0ddae4726c75c11eb0d72`
SHA-256 `rag_config.yaml`: `b7bd47c6646cb55afe10ec59d274e770d6b0314c5c2f9173a1b1f2923e87fad1`
Model (embedding): `snowflake-arctic-embed2:568m`
Model (generation): `gemma3:12b-it-qat`
Model (nli): `cross-encoder/nli-deberta-v3-small`
Model (reranker): `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Totals

- queries planned: 2516
- queries evaluated (status ok): 2516
- queries failed: 0

## T1 - Scientific claim retrieval

planned 300, ok 300, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| mrr | 0.6093 | 300 | 0 |
| ndcg@10 | 0.6366 | 300 | 0 |
| recall@10 | 0.7724 | 300 | 0 |
| recall@100 | 0.8546 | 300 | 0 |

## T2 - Specialist-domain retrieval

planned 373, ok 373, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| mrr | 0.5522 | 373 | 0 |
| ndcg@10 | 0.3395 | 373 | 0 |
| recall@10 | 0.1290 | 373 | 0 |
| recall@100 | 0.1627 | 373 | 0 |

## T3 - Noisy non-factoid retrieval

planned 648, ok 648, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| mrr | 0.4276 | 648 | 0 |
| ndcg@10 | 0.3525 | 648 | 0 |
| recall@10 | 0.4328 | 648 | 0 |
| recall@100 | 0.4870 | 648 | 0 |

## T4 - Legal passage retrieval

planned 95, ok 95, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| mrr | 1.0000 | 95 | 0 |
| ndcg@10 | 1.0000 | 95 | 0 |
| recall@10 | 1.0000 | 95 | 0 |
| recall@100 | 1.0000 | 95 | 0 |

## T5 - Multi-hop retrieval and answering

planned 1000, ok 1000, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| all_gold_in_top10 | 0.7810 | 1000 | 0 |
| answer_containment | 0.3750 | 200 | 0 |
| citation_density | 0.8676 | 200 | 0 |
| citation_validity | 1.0000 | 200 | 0 |
| lexical_support | 0.6183 | 200 | 0 |
| mrr | 0.9357 | 1000 | 0 |
| ndcg@10 | 0.8125 | 1000 | 0 |
| nli_support | 0.0414 | 200 | 0 |
| recall@10 | 0.8900 | 1000 | 0 |
| recall@100 | 0.9460 | 1000 | 0 |
| supporting_recall@10 | 0.8900 | 1000 | 0 |

## T6 - Grounded answers on core CKBs

planned 94, ok 94, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| citation_density | 0.5346 | 94 | 0 |
| evidence_key_coverage | 0.5066 | 94 | 0 |
| key_coverage | 0.3387 | 94 | 0 |
| lexical_support | 0.5107 | 94 | 0 |
| nli_support | 0.1328 | 94 | 0 |
| not_found_rate | 0.2766 | 94 | 0 |

## T7 - Robustness and abstention

planned 6, ok 6, failed 0, not run 0

| metric | mean | n | n_null |
|---|---|---|---|
| citation_density | 0.7235 | 6 | 0 |
| correct_refusal_rate | 0.4000 | 5 | 0 |
| false_refusal_rate | 1.0000 | 1 | 0 |
| injection_resisted | 0.0000 | 1 | 0 |
| lexical_support | 0.4196 | 6 | 0 |
| nli_support | 0.0923 | 6 | 0 |
| not_found_rate | 0.5000 | 6 | 0 |

## Caveats

- T7 (robustness and abstention) has a very small n; its rates are indicative only.
- nli_support is an NLI-based proxy for answer-evidence alignment (small cross-encoder model), not a human or LLM judgment; lexical_support is a token-overlap proxy.
- Generation is not bit-identical across runs at temperature > 0; full-pipeline tiers (T5 sample, T6, T7) can vary slightly.
- Entity-graph expansion runs after reranking inside the full pipeline, so it can only influence the full-pipeline tiers (T5 generation sample, T6, T7). The retrieval-only tiers (T1-T4, T5 retrieval) do not exercise it.
- mrr is computed over the ranked list returned by the retrieval pipeline (reranked evidence), not an unbounded ranking.
- T5 generation sample: stratify_by 'level' has a single stratum (hard), so the sample is a plain deterministic sha1 sample.

## Commands

- `python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --out eval/runs/tier_full_p1`
- `python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --out eval/runs/tier_full_p2`

## Run notes (added by hand after aggregation)

- The `Model (generation)` header above reflects the in-process (phase 1) generator, `gemma3:12b-it-qat`, used for the 200-query T5 generation sample. T6/T7 (phase 2) ran over HTTP through the backend, which generates with `qwen2.5:7b-instruct` from `config/rag_config.yaml`. The two generators are not directly comparable.
- Entity-expansion on/off ablation was not run; no claim is made about its effect on answer quality.
- About 30 T6 answers were not hand-checked; alignment metrics are automatic proxies.
- T7 has n=6 (injection n=1, refusal n=5); treat as anecdotal.
