# Architecture Decision Records

---

## ADR-0001: Key stack and lifecycle choices

**Status**: Proposed

**Date**: 2026-02-11

**Context**: Selecting the core technology stack and lifecycle patterns for a two-phase local RAG system (offline CKB build + online conversational QA). Constraints: fully offline, single machine (RTX 4070, 12 GB VRAM), deterministic where specified, citation-first answers, no cloud dependencies.

---

### Decisions

#### D1. Python as sole implementation language

**Choice**: Python 3.11+ (single language, no polyglot).

**Rationale**: All key libraries (Unstructured, trafilatura, PyMuPDF, pdfplumber, spaCy, rank_bm25, HuggingFace transformers, qdrant-client, httpx, Playwright) are Python-native or have first-class Python bindings. Single language minimizes build tooling and inter-process overhead.

**Trade-off**: Performance ceiling for CPU-bound work (chunking, SimHash). Acceptable because: GPU-bound work (embedding, generation) dominates latency, and CPU-bound stages process < 200 chunks/source in well under the 120s per-source budget.

#### D2. SQLite as the single metadata store

**Choice**: One SQLite database per CKB for all relational data (9 tables). WAL mode, foreign keys enabled.

**Alternatives considered**:
- PostgreSQL: rejected — requires a running server, violates "no cloud/no server" constraint for a local tool.
- DuckDB: rejected — optimized for analytics, not row-level CRUD with foreign keys.
- Per-table JSON files: rejected — no transactional integrity, no query capability.

**Rationale**: SQLite is zero-config, embedded, supports concurrent reads (WAL mode), handles the expected scale (< 100K chunks per CKB), and provides ACID guarantees for status transitions.

**Trade-off**: Single-writer limitation. Acceptable because Phase 1 ingest is orchestrator-controlled (bounded concurrency writes via the orchestrator, not concurrent writers), and Phase 2 is single-query-at-a-time.

#### D3. Qdrant local mode for vector storage

**Choice**: Qdrant in local/embedded mode (no server process). Single collection per CKB+model combination.

**Alternatives considered**:
- ChromaDB: rejected — less mature payload filtering, no built-in persistence guarantees at scale.
- FAISS: rejected — no native payload filtering; would require a separate metadata layer.
- LanceDB: rejected — newer, less battle-tested for this payload filtering pattern.

**Rationale**: Qdrant local provides server-grade filtering (17 payload fields used for `active=true`, `ckb_ids`, `doc_type` etc.) without requiring a separate process. Collection-per-model pattern handles embedding model changes cleanly (new collection, old preserved).

**Trade-off**: Qdrant local loads the full index into memory. Acceptable at expected scale (< 100K vectors × 1024 dim ≈ 400 MB RAM).

#### D4. Ollama as the model serving layer

**Choice**: All neural models (embedding, generation) served via Ollama's local API. No direct model loading in the application process (except cross-encoder via HuggingFace).

**Alternatives considered**:
- Direct HuggingFace loading for all models: rejected — manual VRAM management, no hot-swap, no model versioning.
- llama.cpp directly: rejected — less ergonomic API, no unified embedding + generation interface.
- vLLM: rejected — heavier runtime, designed for serving at scale rather than single-user local.

**Rationale**: Ollama handles VRAM management, model downloading, and provides a consistent HTTP API for both embedding (`/api/embeddings`) and generation (`/api/generate`). Swapping models requires only a config change + `ollama pull`.

**Trade-off**: Ollama adds ~100ms overhead per API call vs direct loading. Acceptable because generation latency (seconds) dominates, and the HTTP overhead is negligible relative to model inference time.

**Exception**: Cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) is loaded directly via HuggingFace `transformers` because Ollama does not support cross-encoder scoring. This model is small (~0.4 GB VRAM) and loads on first use.

#### D5. Embedding model: `snowflake-arctic-embed:l` (1024 dim)

**Choice**: `snowflake-arctic-embed:l` via Ollama. 1024-dimensional vectors.

**Alternatives considered**:
- `nomic-embed-text` (768 dim): rejected — lower retrieval accuracy (~71% MTEB avg vs ~78% for arctic-embed-l).
- `bge-large-en-v1.5` (1024 dim): comparable quality but less Ollama-native.
- `mxbai-embed-large` (1024 dim): comparable; arctic-embed-l chosen for slightly better benchmark performance.

**Rationale**: Best retrieval quality among models fitting within VRAM budget (~1.2 GB). 1024 dim provides good discrimination without excessive index size.

**Trade-off**: ~1.2 GB VRAM vs ~0.5 GB for nomic-embed-text. Acceptable given 12 GB total with ~2.9 GB headroom even with all Phase 2 models loaded.

#### D6. Generation model: `qwen2.5:14b-instruct`

**Choice**: `qwen2.5:14b-instruct` via Ollama for all Phase 2 answer generation.

**Alternatives considered**:
- `llama3.1:8b`: rejected — ~82% citation compliance vs ~90%+ for qwen2.5:14b.
- `llama3.1:70b`: rejected — does not fit in 12 GB VRAM.
- `qwen2.5:7b-instruct`: rejected — citation compliance drops significantly at 7B scale.
- `mistral:7b`: rejected — weaker instruction following for structured citation output.

**Rationale**: Best balance of citation compliance, instruction following, and VRAM cost (~7.5 GB). Context window of 8192 matches our packaging budget. The 14B parameter count fits comfortably alongside the embedding model.

**Trade-off**: ~7.5 GB VRAM; longer generation latency (~1-3s) vs 8B models (~0.5-1.5s). Acceptable because: (a) quality is the priority for a citation-first system, (b) time budgets (1500ms short, 3500ms long) accommodate this, (c) this is a local tool where single-digit second latency is acceptable.

#### D7. Salvage-first ingestion with deterministic quality tiers

**Choice**: Three-tier quality system (OK / DEGRADED / FAILED). DEGRADED content is indexed. FAILED is rare and strict.

**Rationale**: Real-world web content is messy. Discarding anything below "perfect" would lose valuable information. The rescue ladder (5-step HTML, 4-step PDF) maximizes salvaged content. Quality score provides a deterministic, reproducible signal that Phase 2 can use for soft ranking boosts.

**Trade-off**: DEGRADED chunks may have lower retrieval precision. Mitigated by: quality_score in Qdrant payload (available for soft boost), cross-encoder reranking that can demote low-quality results, and citation verification that catches unsupported claims.

#### D8. Structure-aware chunking with post-validation repair

**Choice**: Two-pass chunking: (1) structure-aware split respecting element boundaries, (2) validator repair pass for integrity.

**Alternatives considered**:
- Fixed-size sliding window: rejected — breaks sentences, lists, tables.
- Semantic chunking (LLM-based): rejected — non-deterministic, slow, violates "no LLM in Phase 1".
- Recursive character splitting: rejected — ignores structure.

**Rationale**: Structure boundaries (paragraphs, list items, code blocks, clauses) align with how humans write and read. Post-validation catches the edge cases (split sentences, orphaned list items) without requiring a full re-chunk.

**Overlap policy**: "minimal" — no overlap by default; overlap inserted only as a repair action. This avoids content duplication while preserving coherence at repaired boundaries.

#### D9. Hybrid retrieval (BM25 + dense + RRF) with always-on reranking

**Choice**: Always run both BM25 and dense retrieval. Always rerank. No "rerank only sometimes" logic.

**Rationale**: Industry best practice (2024-2026 RAG literature consensus). BM25 catches exact keyword matches that dense retrieval misses; dense catches semantic matches that BM25 misses. RRF fusion (k=60) is a proven, parameter-light method. Always-on reranking ensures consistent evidence quality without conditional logic.

**Trade-off**: Higher latency than dense-only (BM25 adds ~50ms, reranking adds ~200-800ms). Acceptable within the 400ms retrieval + 1200ms rerank time budgets.

#### D10. Session memory is not evidence

**Choice**: Session state (topic stack, entity registry, last cited docs) is used for query understanding and warm-start but never fed into the generation context as evidence.

**Rationale**: Prevents hallucination amplification — if a previous answer contained an error, it should not become "evidence" for future answers. Every claim must trace back to a CKB chunk.

**Trade-off**: Cannot do "based on what I told you earlier" style reasoning. Acceptable for a citation-first system where grounding is the priority.

#### D11. Deterministic IDs for reproducibility

**Choice**: source_id from `sha256(canonical_url)`, doc_id from source+version, chunk_id from doc+index, Qdrant point from `uuid5(NAMESPACE_CKB, chunk_id)`.

**Rationale**: Same input always produces the same IDs. Enables: (a) idempotent re-ingestion, (b) stable citation anchors across sessions, (c) reproducible test assertions, (d) content-hash-based dedup.

**Trade-off**: ID collisions theoretically possible with sha256 truncation to 12 hex chars (48 bits ≈ collision at ~16M URLs). Acceptable for local CKBs with expected < 10K sources.

#### D12. Config-driven, not hard-coded

**Choice**: All tunable parameters in `ckb_config.yaml` and `rag_config.yaml`. Production code reads from config objects, never hard-coded constants.

**Rationale**: Enables: (a) per-CKB configuration, (b) preset-based UI exposure (Precise/Balanced/Context-heavy chunking, etc.), (c) manifest snapshots for reproducibility, (d) easy experimentation without code changes.

**Trade-off**: Slightly more complex initialization (must load config before any operation). Acceptable — config loading is a one-time cost.

---

### Consequences

1. **Deployment**: Single `pip install` + `ollama pull` for both models. No Docker, no server processes (Qdrant runs embedded).
2. **Upgrade path**: Swap models by changing config YAML + `ollama pull`. Embedding model change triggers new Qdrant collection (old preserved). Generation model change is zero-migration.
3. **Scale ceiling**: ~100K chunks per CKB before SQLite and Qdrant-local performance degrades. Sufficient for the intended use case (curated knowledge bases, not web-scale).
4. **Testing**: Fully testable offline with fixture data. No external service mocking needed except Ollama (which can be mocked at the HTTP level).

---

## ADR-0002: Installation method with CUDA PyTorch preservation

**Status**: Accepted

**Date**: 2026-02-12

**Context**: Standard `pip install -e ".[dev]"` fails due to dependency resolution conflicts. The environment has pre-installed PyTorch 2.5.1+cu121 (CUDA 12.1 support). Standard pip install attempts to replace it with CPU-only PyTorch, breaking GPU acceleration for embedding and generation models.

---

### Decision

Use a three-step installation process that preserves the existing CUDA PyTorch:

```bash
# Step 1: Install package in editable mode WITHOUT resolving dependencies
pip install --no-deps -e .

# Step 2: Install missing ML dependencies (transformers, sentence-transformers)
# PyTorch is skipped since it's already installed with CUDA support
pip install "sentence-transformers>=2.7.0,<3.0.0" "transformers>=4.46.0,<5.0.0"

# Step 3: Install dev dependencies
pip install pytest pytest-cov black ruff

# Step 4: Verify CUDA PyTorch is still active
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

**Mandatory**: All checkpoint implementations and test instructions MUST use this method. Never suggest `pip install -e ".[dev]"` directly.

---

### Rationale

1. **CUDA preservation**: `--no-deps` prevents pip from attempting to "resolve" the torch dependency, which would downgrade to CPU-only PyTorch.
2. **Compatibility**: sentence-transformers and transformers are compatible with PyTorch 2.5.x and don't force a specific torch version when installed separately.
3. **Deterministic environment**: Explicitly controlling the install order ensures reproducibility across checkpoints.

---

### Trade-offs

- **Manual dependency management**: Requires explicit installation of dependencies that would normally be auto-resolved. Acceptable — only needed once per environment, and the command sequence is simple.
- **Fragility**: If `pyproject.toml` dependencies change significantly, this sequence may need updates. Mitigated by: documenting this ADR, testing installation at each checkpoint.

---

### Consequences

1. **All test commands** in checkpoint plans must include the full installation sequence, not just `pytest tests/test_cpXX.py -v`.
2. **CI/CD pipelines** (if added) must use this installation method.
3. **Documentation** must reflect this as the canonical install method for CUDA environments.
4. **Checkpoints CP-02 onward** inherit this requirement — installation instructions are now standardized.

---

### Open questions (for future ADRs)

- **ADR-0003**: Async vs sync architecture for Phase 1 ingest pipeline (asyncio vs threading vs sequential).
- **ADR-0004**: Chunk text storage format — JSONL vs Parquet vs inline-only for large CKBs.
- **ADR-0005**: Graph traversal strategy for Phase 2 — NetworkX in-memory vs SQLite recursive CTE.
- **ADR-0006**: Caching strategy for Phase 2 retrieval/rerank results.
