# Local RAG System with Citation-First Answers

A fully local retrieval-augmented generation system built for **verifiable, hallucination-resistant answers** over private document collections. Every answer traces back to exact source chunks. Answers that can't be supported by evidence are returned as "not found" rather than fabricated.

Runs entirely on consumer hardware (a single 8 GB laptop GPU). No cloud APIs, no data egress, no subscriptions.

**At a glance:** 256.8K indexed chunks, 247,913-entity knowledge graph, hybrid sparse + dense retrieval with cross-encoder reranking, and a seven-tier evaluation over 2,516 queries.

---

## Why This Exists

Most RAG implementations bolt retrieval onto a generation model and hope the output is grounded. This system treats grounding as a hard constraint:

- **Retrieval is hybrid**: BM25 (lexical) + dense (semantic) fused via Reciprocal Rank Fusion, then cross-encoder reranked. No single retrieval mode is relied on exclusively.
- **Context is graph-aware**: A per-CKB graph (adjacent chunks, parent sections, cross-document references, defined terms, shared NER entities) expands retrieval context beyond flat top-k.
- **Generation is constrained**: The generator receives only packaged evidence with citation IDs. Post-generation verification checks citation density and answer–evidence overlap.
- **Not-found is a first-class output**: A dedicated decision stage fires before generation when evidence is insufficient. The system surfaces "not found" rather than confabulating.

---

## Architecture

### Phase 1 — Build a Central Knowledge Base (CKB)

```
URLs
 └─ Fetch (rescue ladder: API → raw HTML → Playwright → trafilatura → fallback)
     └─ Parse (Unstructured / PyMuPDF / pdfplumber + OCR fallback)
         └─ Normalise + Boilerplate filter
             └─ Chunk (token-aware, overlap, doc-type presets)
                 └─ Quality eval (viability, tier assignment: nominal / degraded)
                     └─ Embed (Qdrant local, per-collection versioning)
                         └─ BM25 index (rank_bm25, per-CKB)
                             └─ Graph build (spaCy NER → edge extraction → SQLite)
                                 └─ Manifest + ingest report
```

**Ingestion is resilient.** Each HTML source tries five rescue strategies before failing. Each PDF tries four. Degraded content (low alpha ratio, short extracts) is indexed at a penalty rather than discarded, so the system degrades gracefully rather than silently.

### Phase 2 — Query Pipeline

```
Query
 └─ Understanding (intent classification, entity extraction, sub-query generation)
     └─ Planner (profile selection: normal / deep, graph policy per intent)
         └─ Retrieve (BM25 top-50 + dense top-80 → RRF fusion)
             └─ Graph expansion (adjacent, parent, references, defines + entity edges)
                 └─ Rerank (cross-encoder; heuristic fallback if model unavailable)
                     └─ Package (context window budgeting, citation ID injection)
                         └─ Not-found decision (evidence sufficiency gate)
                             └─ Generate (Ollama; constrained to evidence)
                                 └─ Verify (citation density + answer–evidence overlap)
                                     └─ TurnResult (answer + citations + trace + timings)
```

---

## Scale and Evaluation

| | |
|---|---|
| **Corpus** | 256.8K chunks (256,778) stored across 11 knowledge bases; 214,039 dense-embedded in Qdrant, fully in sync with SQLite |
| **Entity graph** | 247,913 entities and 792,038 chunk-entity links (spaCy NER), joined at query time for evidence expansion |
| **Evaluation** | Seven-tier framework over 2,516 distinct queries, all evaluated, 0 failed |
| **Retrieval stack** | BM25 (top-50) + dense (top-80) fused with RRF (k=60), cross-encoder rerank, graph + entity expansion |
| **Answer safeguards** | Evidence-sufficiency gate before generation; post-generation citation verification |

The seven tiers span scientific-claim retrieval (SciFact), specialist-domain retrieval (NFCorpus, TREC-COVID), noisy non-factoid retrieval (FiQA), legal passage retrieval (LegalBench-RAG), multi-hop question answering (HotpotQA), and grounded answering on the core knowledge bases, with answer-evidence alignment, citation density and citation validity measured on the generated answers.

### Headline results

| Tier | Task | Queries | Result (mean) |
|------|------|---------|---------------|
| T1 | Scientific claim retrieval (SciFact) | 300 | recall@100 **0.855**, nDCG@10 0.637, recall@10 0.772 |
| T4 | Legal passage retrieval (LegalBench-RAG) | 95 | MRR / nDCG@10 / recall@10 **1.000** |
| T5 | Multi-hop retrieval (HotpotQA) | 1,000 | recall@10 **0.890**, MRR **0.936**, nDCG@10 0.813 |
| T5 | Multi-hop answers, 200-query sample | 200 | citation validity **1.000**, citation density **0.868** |

Full per-tier metrics and methodology: [`docs/eval_results/tiered_report.md`](docs/eval_results/tiered_report.md) (machine-readable: `docs/eval_results/tiered_report.json`; index audit: `docs/eval_results/index_audit.json`).

### Reproduce

```bash
python scripts/audit_index_sync.py --all --out docs/eval_results/index_audit.json
python scripts/backfill_entities.py --all
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p1 --out eval/runs/tier_full_p1   # backend stopped
python -m rag.server                                                                                         # backend, separate shell
python scripts/run_tiered_eval.py --config config/eval_tiers.yaml --phase p2 --out eval/runs/tier_full_p2
python scripts/run_tiered_eval.py --aggregate eval/runs/tier_full_p1 eval/runs/tier_full_p2 \
    --report-md docs/eval_results/tiered_report.md --report-json docs/eval_results/tiered_report.json
```

---

## Tech Stack

| Layer | Component | Notes |
|-------|-----------|-------|
| **Embedding** | `nomic-embed-text-v1.5` (core CKBs, in-process, 768-dim); `snowflake-arctic-embed2:568m` via Ollama (benchmark CKBs, 1024-dim) | Benchmark CKBs are queried via the eval-only `benchmark_embedding` config |
| **Generation** | `qwen2.5:7b-instruct` via Ollama | Temperature 0.1, constrained to evidence |
| **Reranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace local; heuristic fallback |
| **Vector store** | Qdrant (local mode) | Per-CKB collections, active-filter hygiene |
| **Keyword search** | BM25 via `rank_bm25` | Per-CKB index, Okapi variant |
| **Metadata + graph** | SQLite (WAL mode) | Sources, docs, chunks, edges, entities, sessions, metrics, ingest runs |
| **NLP** | spaCy `en_core_web_sm` | NER for entity-graph edges |
| **HTML parsing** | Unstructured, trafilatura, Playwright | 5-step rescue ladder |
| **PDF parsing** | PyMuPDF, pdfplumber, Unstructured + OCR | 4-step rescue ladder |
| **Config** | YAML (`ckb_config.yaml`, `rag_config.yaml`) | No hard-coded constants |

---

## Key Design Decisions

**VRAM sequencing.** Embedding and generation models share 8 GB VRAM. The embedding model is unloaded (`keep_alive: 0`) before generation begins. Ingest keeps the embed model warm between batches (`keep_alive: 60s`) then releases it.

**Deterministic IDs.** Chunk IDs are derived from `sha256(canonical_url + version + chunk_index)`. Same content always produces the same ID across re-ingests, enabling stable citations and deduplication without a database roundtrip.

**Degraded content at penalty.** Sources that partially fail quality checks are indexed with an RRF score penalty (`degraded_rrf_penalty: 0.25`) rather than dropped. The system can still answer from degraded evidence while surfacing the quality tier in citations.

**Graph expansion is intent-gated.** The retrieval planner enables graph expansion only for intents where it helps (explanation, comparison, synthesis). Factual lookups skip expansion to avoid noise.

**Heuristic rerank fallback.** If the cross-encoder is unavailable, a deterministic formula (`0.40 × RRF + 0.20 × quality + 0.15 × BM25 hit + 0.15 × dense hit + 0.10 × proximity`) preserves ranking quality without failing hard.

---

## Project Structure

```
src/rag/
├── main.py                  # Public API: create_ckb, ingest, query
├── config.py                # Config loaders (CKBConfig, RAGConfig)
├── ingest/                  # Phase 1 pipeline
│   ├── orchestrator.py      # Ingest coordinator
│   ├── fetcher.py           # Fetch + rescue ladder
│   ├── api_fetcher.py       # Wikipedia / arXiv API routes (bypasses Cloudflare)
│   ├── chunker.py           # Token-aware chunking with overlap
│   ├── graph_builder.py     # Edge extraction + graph construction
│   ├── quality.py           # Viability + tier assignment
│   └── versioning.py        # Content hash + re-ingest detection
├── query/                   # Phase 2 pipeline
│   ├── pipeline.py          # Query coordinator → TurnResult
│   ├── understanding.py     # Intent + entity extraction
│   ├── planner.py           # Retrieval profile + graph policy
│   ├── retriever.py         # BM25 + dense + RRF fusion
│   ├── graph_expander.py    # Graph context expansion (adjacent/parent/references + entity edges)
│   ├── reranker.py          # Cross-encoder + heuristic fallback
│   ├── packager.py          # Context window budgeting + citation injection
│   ├── not_found.py         # Evidence sufficiency gate
│   ├── generator.py         # Ollama generation (streaming-capable)
│   └── verifier.py          # Citation density + overlap verification
├── db/                      # SQLite layer (9 ops modules)
├── index/                   # Qdrant + BM25 store abstractions
└── models/                  # Pydantic schemas (TurnResult, Evidence, ...)
config/
├── ckb_config.yaml          # Ingest, embedding, graph, chunking settings
└── rag_config.yaml          # Retrieval profiles, reranker, generation, graph expansion
tests/
├── test_system_live.py      # Live E2E test (real Ollama, small multi-tier query set)
└── test_cp*.py              # Per-checkpoint unit + integration tests
```

---

## Quick Start

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com) installed and running, CUDA-capable GPU recommended (tested on RTX 4070 8 GB).

```bash
# 1. Install
pip install --no-deps -e .
pip install "sentence-transformers>=2.7.0,<3.0.0" "transformers>=4.46.0,<5.0.0"
pip install pytest pytest-cov

# 2. Verify CUDA
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# 3. Pull models (~9 GB total)
ollama pull snowflake-arctic-embed2:568m   # benchmark CKBs only
ollama pull qwen2.5:7b-instruct

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Smoke test (no Ollama required)
pytest tests/test_cp01.py -v

# 6. Live end-to-end test (requires Ollama, network; small multi-tier query set)
pytest tests/test_system_live.py -v -s
```

### Minimal usage

```python
from rag.main import create_ckb, ingest, query
from rag.config import load_ckb_config, load_rag_config
from rag.query.session import create_session

ckb_config = load_ckb_config()
rag_config = load_rag_config()

# Build a knowledge base
create_ckb("my_kb", "My Knowledge Base", ckb_config)
result = ingest("my_kb", ["https://example.com/paper.pdf"], ckb_config)
print(f"Ingested {result.total_chunks} chunks from {result.sources_ok} sources")

# Query it
session = create_session(
    ["my_kb"], "short",
    {**ckb_config.runtime, "ckb_base_dir": str(ckb_config.ckb_base_dir)},
    rag_config,
)
turn = query("What methodology does this paper use?", session, ckb_config, rag_config)
print(turn.verified.final_text)
print(f"Status: {turn.verified.status}  Citation density: {turn.verified.citation_density:.2f}")
```

---

## Configuration

All behaviour is controlled via YAML. Key knobs:

```yaml
# ckb_config.yaml
advanced_settings:
  chunking:
    defaults:
      CHUNK_TARGET_TOKENS: 512    # Chunk size (tokens)
      CHUNK_OVERLAP_TOKENS: 64    # Overlap between adjacent chunks

# rag_config.yaml
retrieval_and_fusion:
  hybrid_components:
    bm25:
      top_k_candidates: 50
    dense:
      top_k_candidates: 80

graph_expansion:
  common:
    enabled_for_intents: [explanation, comparison, synthesis]
    max_hops: 1
    max_neighbors_per_chunk: 3
```

---

## License

MIT

---

*Built with [Claude Code](https://claude.com/claude-code) using an approval-based, spec-first development workflow.*
