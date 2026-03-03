# Local RAG with Citation-First Answers

A two-phase retrieval-augmented generation (RAG) system that runs entirely on your local machine. Built for users who need **verifiable, citation-backed answers** from their own document collections without sending data to cloud APIs.

## Why This Project?

Most RAG systems treat citations as an afterthought, leading to hallucinated claims and "trust me" answers. This system flips that — **every sentence is grounded in source chunks with exact citations**, and answers that can't be supported are marked as "not found" rather than fabricated.

Perfect for:
- **Research**: Build a personal knowledge base from papers, articles, and reports with full citation tracking
- **Legal/Compliance**: Query contracts and regulations with verifiable answers
- **Privacy-sensitive work**: Run entirely offline with no data leaving your machine

## Key Features

### 🔒 **Fully Local & Offline**
- All models run via Ollama (no OpenAI, no Anthropic, no cloud dependencies)
- Data stays on your machine: SQLite + Qdrant local + filesystem storage
- Works on consumer hardware (tested on RTX 4070, 12GB VRAM)

### ✅ **Citation-First Architecture**
- Every claim must trace back to a source chunk (D1.C1 citation format)
- Post-generation verification catches hallucinations
- "Not found" responses when evidence is insufficient (no fabrication)

### 🛠 **Salvage-First Ingestion**
- Multi-step rescue ladders for HTML (5 steps) and PDF (4 steps)
- Three quality tiers: OK / DEGRADED / FAILED (indexes degraded content unless truly unusable)
- Handles messy real-world documents: SPAs, scanned PDFs, paywalled content

### 🧠 **Hybrid Retrieval + Always-On Reranking**
- BM25 (keyword) + dense (semantic) retrieval with RRF fusion
- Cross-encoder reranking for precision (with heuristic fallback)
- Graph expansion for context (adjacent chunks, parent sections, explicit citations)

### 🔄 **Deterministic & Reproducible**
- Same input → same chunk IDs, same citations, same answers
- Versioned content handling (re-ingest detection via content hash)
- Full audit trail: session traces, per-source metrics, ingest reports

## Architecture

**Phase 1 (Offline)**: Build a Central Knowledge Base (CKB)
```
URLs → Fetch → Parse → Chunk → Quality Eval → Index (Qdrant + BM25) → Graph → Manifest
```

**Phase 2 (Online)**: Query with Citations
```
Query → Understanding → Retrieval → Rerank → Context Packaging → Generation → Verification → Answer
```

All configuration via YAML (`config/ckb_config.yaml`, `config/rag_config.yaml`) — no hard-coded magic numbers.

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Embedding** | `snowflake-arctic-embed:l` (1024-dim) | Dense retrieval |
| **Generation** | `qwen2.5:14b-instruct` (14B params) | Answer generation with citations |
| **Reranking** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Evidence reranking |
| **Vector DB** | Qdrant (local mode) | Dense index with payload filtering |
| **Keyword Search** | BM25 (rank_bm25) | Lexical retrieval |
| **Metadata** | SQLite (WAL mode) | 9 tables for sources, docs, chunks, edges, metrics |
| **NLP** | spaCy (`en_core_web_sm`) | NER, edge extraction |
| **Parsing** | Unstructured, trafilatura, PyMuPDF, pdfplumber | HTML + PDF ingestion |

## Quick Start

**Prerequisites**: Python 3.11+, Ollama installed, CUDA-enabled PyTorch (optional but recommended)

```bash
# 1. Install package (preserves CUDA PyTorch - see docs/decisions.md ADR-0002)
pip install --no-deps -e .
pip install "sentence-transformers>=2.7.0,<3.0.0" "transformers>=4.46.0,<5.0.0"
pip install pytest pytest-cov black ruff

# 2. Verify PyTorch installation
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# 3. Pull required models (~10 GB total)
ollama pull snowflake-arctic-embed:l  # ~1.2 GB
ollama pull qwen2.5:14b-instruct      # ~7.5 GB

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Run tests to verify setup
pytest tests/test_cp01.py -v
```

## Project Status

**Current**: CP-02 complete (scaffolding, config, schema, IDs, fetch, canonicalization, caching)

**Completed Checkpoints**:
- ✅ **CP-01**: Project scaffolding, config loader, SQLite schema, ID generation
- ✅ **CP-02**: Basic fetch + URL canonicalization + content hash + filesystem caching

**Roadmap**: See `docs/plan.md` for the full 21-checkpoint implementation plan. Key milestones:
- **CP-07**: Vertical slice (single URL → cited answer end-to-end)
- **CP-14**: Full Phase 1 pipeline
- **CP-21**: Full system integration

## Documentation

- [`docs/plan.md`](docs/plan.md) — 21-checkpoint implementation plan
- [`docs/architecture.md`](docs/architecture.md) — System design, data flow, VRAM budget
- [`docs/PHASE1_CKB_BUILD_SPEC.md`](docs/PHASE1_CKB_BUILD_SPEC.md) — Detailed Phase 1 specification
- [`docs/PHASE2_RAG_BUILD_SPEC.md`](docs/PHASE2_RAG_BUILD_SPEC.md) — Detailed Phase 2 specification
- [`docs/decisions.md`](docs/decisions.md) — Architecture Decision Records
- [`docs/eval.md`](docs/eval.md) — Evaluation metrics and test harness

## License

MIT

## Acknowledgments

Built with [Claude Code](https://claude.com/claude-code) using an approval-based workflow with extensive spec vetting.
