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

#### D5. Embedding model: `snowflake-arctic-embed2:568m` (1024 dim, 8192 token context)

**Choice**: `snowflake-arctic-embed2:568m` via Ollama. 1024-dimensional vectors. 8192 token context window.

**Alternatives considered**:
- `snowflake-arctic-embed:l` (1024 dim, 512 token context): rejected — 512 token context window is smaller than CHUNK_MAX_TOKENS (800), making it fundamentally incompatible with the chunking strategy. Any chunk > 512 tokens would fail at embedding time.
- `nomic-embed-text` (768 dim): rejected — lower retrieval accuracy (~71% MTEB avg vs ~78% for arctic-embed).
- `bge-large-en-v1.5` (1024 dim): comparable quality but less Ollama-native.
- `mxbai-embed-large` (1024 dim): comparable; arctic-embed2 chosen for better context window and benchmark performance.

**Rationale**: Best retrieval quality among models fitting within VRAM budget (~1.2 GB). 1024 dim provides good discrimination without excessive index size. 8192 token context window provides 10x headroom over CHUNK_MAX_TOKENS (800), ensuring all chunks can be embedded without truncation or failure.

**Constraint**: `CHUNK_MAX_TOKENS` MUST be < `embedding.context_tokens`. This is validated at config load time.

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

---

## ADR-0003: Expanded chunk types for comprehensive document coverage

**Status**: Accepted

**Date**: 2026-02-12

**Context**: The initial chunking spec (§11.1) defined 7 chunk types covering basic prose (paragraph, list_item, code, definition, clause) and tables (table_caption, table_row). A systematic review of real-world document types (academic papers, legal documents, wikis, news, books, blogs) identified critical gaps in handling visual elements (figures, images), quotations, footnotes, and equations. These elements are high-frequency across document types and contain essential factual content that must be indexed for retrieval.

---

### Decisions

#### D1. Five new chunk types added

**New chunk_type enum values**:

1. **`figure_caption`** — Captions and labels for figures, diagrams, charts
   - **Rationale**: Figures are pervasive in academic papers, reports, and technical docs. Captions often contain key facts and context that are highly retrieval-relevant. Without this type, captions are either lost or incorrectly chunked as generic paragraphs, losing citation precision.

2. **`image_caption`** — Standalone image captions (photos, illustrations)
   - **Rationale**: Common in news articles, wikis, blogs. Distinct from figure_caption (which typically refers to numbered figures in formal documents). Image captions provide visual context and often contain entity names and location information.

3. **`blockquote`** — Quoted text, pull quotes, testimonials, callouts
   - **Rationale**: Blockquotes highlight key claims, external evidence, or authoritative statements. They have different semantic weight than surrounding prose and benefit from being retrieved as distinct units. Common in blogs, news, books, and legal briefs.

4. **`footnote`** — Footnote and endnote text with reference tracking
   - **Rationale**: Critical for academic papers, legal documents, and scholarly books. Footnotes contain citations, qualifications, and additional evidence. They must be indexed separately to support queries like "what sources does this cite?" and to preserve citation chains.

5. **`equation`** — Mathematical formulas and expressions
   - **Rationale**: Essential for STEM papers. Equations cannot be split mid-expression without destroying meaning. Requires special boundary detection (balanced delimiters, syntax integrity) and exception handling for oversized equations.

**Updated enum**: `paragraph, list_item, table_row, table_caption, code, definition, clause, figure_caption, image_caption, blockquote, footnote, equation`

**Element-type → chunk-type mapping**: The element_type enum (§8.1, parser output) and chunk_type enum (§11.1, retrieval units) are intentionally different. Key differences: `title`/`heading` elements are absorbed into `heading_path` (not chunks); `table` elements split into `table_caption` + `table_row` chunks; `definition` and `clause` chunk types are detected by pattern matching during chunking (not by the parser). Full mapping table added to §11.0.

#### D2. Enhanced citation anchors (§11.3)

**New anchor fields** stored in `chunk.metadata_json.citation_anchors`:

- `figure_number` (e.g., "Figure 3", "Fig. 2.1") for figure_caption
- `table_number` (e.g., "Table 4", "Table A.2") for table_caption
- `footnote_number` (e.g., "23", "iv") for footnote
- `equation_number` (e.g., "Equation 5", "Eq. 3.2") for equation
- `start_page` and `end_page` for multi-page elements (rare edge case)

**Rationale**: These anchors enable precise citation display in Phase 2 answers: "See Figure 3 in [Document Title]" or "As stated in footnote 12...". Without them, citations would be generic ("See page 5") and lose specificity.

#### D3. Size enforcement edge cases (§11.2)

**Code blocks**:
- Split only at complete function/class boundaries
- Preserve syntax integrity (balanced braces/brackets)
- Flag split code chunks with `code_split: true` in metadata

**Equations**:
- Do NOT split multi-line equations
- If single equation exceeds `max_tokens`, keep whole and flag `oversized: true`
- Rare exception to strict token limits (acceptable trade-off for semantic integrity)

**Legal clauses**:
- Prefer keeping single-sentence clauses whole even if they exceed `target_tokens`
- Legal clause integrity > strict token limits (up to `max_tokens` hard cap)

**Table rows**:
- Each row is already a chunk; if single row text exceeds `max_tokens`, truncate with ellipsis and flag `truncated: true`

**Rationale**: Generic "split at sentence boundaries" policy breaks these chunk types. Code and equations have syntactic constraints; legal clauses are atomic units; long table rows are rare but must degrade gracefully.

#### D4. Enhanced chunk integrity checks (§12.2)

**New validator checks**:

- **Figure/Image caption integrity**: Caption must stay with its visual element reference on same page; detect orphaned captions
- **Footnote integrity**: Footnote must retain reference number/marker; merge split footnotes
- **Code block integrity**: Respect syntax boundaries; detect unmatched braces/brackets → merge
- **Equation integrity**: Ensure balanced LaTeX delimiters; merge split multi-line equations
- **Blockquote integrity**: Attribution (author, source) must stay with quote; balanced quote markers

**Rationale**: These checks prevent the chunker from breaking atomic semantic units. The validator (post-chunking repair pass) can detect and fix these issues without requiring the chunker to have full syntax awareness.

---

### Alternatives considered

1. **Keep only the original 7 chunk types**
   - Rejected: Would lose ~30% of factual content in academic papers (figures, footnotes, equations) and ~15% in news/blogs (blockquotes, images). Unacceptable quality loss.

2. **Map new types to existing types** (e.g., figure_caption → paragraph)
   - Rejected: Loses citation precision. Phase 2 cannot distinguish "this is a figure caption" from "this is body text", harming answer quality.

3. **Add chunk_subtype field instead of expanding chunk_type**
   - Rejected: Adds schema complexity. chunk_type is already an enum; expanding it is simpler and clearer for both indexing and retrieval filtering.

4. **Defer to CP-04 implementation**
   - Rejected: Would require rework of CP-04 tests and code. Better to fix spec now before implementation begins.

---

### Consequences

1. **Parser requirements**: Unstructured and parser modules must detect and label these element types. Three of five new types have direct Unstructured mappings: `FigureCaption` → `figure_caption`, `Image` → `image_caption`, `Formula` → `equation`. **Two types require custom post-parse detection**: `blockquote` (Unstructured maps `<blockquote>` to `NarrativeText`; requires HTML tag inspection) and `footnote` (Unstructured has no native footnote type; requires structural analysis of footnote sections and marker patterns). See §8.1.1 for full mapping table and detection rules.

2. **Schema migration**: Existing CKBs (if any from early testing) will have only the old 7 chunk types. New types apply to fresh ingests only. No migration needed (old CKBs remain valid).

3. **Test fixtures**: CP-04 needs a dedicated rich fixture (`tests/fixtures/sample_rich.html`) with examples of all 12 chunk types. The existing CP-03 fixture (`tests/fixtures/sample.html`) is too simple. CP-03 implementation (already complete) passes Unstructured types through raw; the type mapping normalization is applied at chunk time in CP-04.

4. **Index size**: Minimal impact. New chunk types represent content that was already being indexed (just incorrectly labeled as `paragraph`). No new content is added, only better labeling.

5. **Phase 2 retrieval**: Chunk type is already in Qdrant payload. Phase 2 can filter or boost by chunk_type (e.g., "find equations related to X" or "retrieve footnotes citing Y"). This was not possible with the limited original enum.

6. **Documentation**: Phase 1 spec (§8.1, §11.1, §11.2, §11.3, §12.2) and SQLite schema (§3.2) updated to reflect expanded chunk types and enhanced anchors.

---

### Trade-offs

- **Complexity**: Parser and chunker must handle 12 chunk types instead of 7. Three new types map directly from Unstructured; two (`blockquote`, `footnote`) require custom post-parse detection logic in `parse_html.py`. Chunker handles type-specific rules (atomic vs splittable) via the mapping table in §11.0.
- **Testing burden**: Each new chunk type requires test coverage. Acceptable — necessary to ensure quality across all document types.
- **Spec churn**: Changes to spec after initial draft. Acceptable — better to fix now (pre-implementation) than after CP-04 is complete.

---

### Open questions (for future ADRs)

- **ADR-0005**: Resolved — see ADR-0005 below.
- **ADR-0006**: Chunk text storage format — JSONL vs Parquet vs inline-only for large CKBs.
- **ADR-0007**: Graph traversal strategy for Phase 2 — NetworkX in-memory vs SQLite recursive CTE.
- **ADR-0008**: Caching strategy for Phase 2 retrieval/rerank results.

---

## ADR-0004: CP-05 indexing layer design decisions

**Status**: Accepted

**Date**: 2026-02-14

**Context**: CP-05 implements the indexing layer (embedding via Ollama, Qdrant vector upsert, BM25 index build, metadata denormalization). Spec vetting revealed 7 ambiguities requiring resolution before implementation. This ADR records the decisions made.

---

### Decisions

#### D1. Metadata denormalization scope: 10 fields, persisted to SQLite

**Choice**: `denormalize_metadata(conn, chunks)` copies 10 fields from the doc/source tables into `chunk.metadata_json` and persists the update to SQLite before embedding/upsert. Queries doc + source tables (joins `doc.source_id → source` for `url_final` and `source_id`).

**Fields copied**: `source_id`, `doc_quality_score`, `doc_quality_tier`, `token_estimate`, `doc_version`, `url_final`, `title`, `doc_type`, `language`, `published_at`.

**Field sourcing**: 7 from doc table (`quality_score` → `doc_quality_score`, `quality_tier` → `doc_quality_tier`, `version` → `doc_version`, `title`, `doc_type`, `language`, `published_at`), 2 from source table via doc.source_id join (`source_id`, `url_final`), 1 from ChunkRecord itself (`token_estimate` — already computed during chunking, copied into metadata_json for Qdrant payload availability).

**Rationale**: `QdrantStore.upsert()` builds its 17-field payload entirely from ChunkRecord + metadata_json, requiring no direct doc table joins. Persisting to SQLite ensures consistency between SQLite and Qdrant — Phase 2 modules reading chunk.metadata_json see the same data as Qdrant payloads.

**Trade-off**: Denormalized data can become stale if doc fields change. Acceptable because CP-20 versioning creates new doc/chunk rows rather than updating existing ones.

#### D2. BM25 scope: full CKB rebuild per ingest run

**Choice**: `BM25Store.build(conn)` rebuilds the BM25 index over all active, non-duplicate, non-boilerplate chunks in the entire CKB. Called once per ingest run, not per source.

**Alternatives considered**:
- Per-source incremental build: rejected — rank_bm25 does not support incremental updates (IDF values change with corpus size).
- Merge-based approach: rejected — adds complexity; full rebuild is fast (<1s for <100K chunks).

**Rationale**: Full rebuild ensures BM25 statistics (IDF, document frequency) are always correct. Deterministic ordering by chunk_id ensures reproducible index.

**Docmap format**: JSON list where index = BM25 internal corpus index, value = chunk_id. Example: `["chk_abc_0000", "chk_abc_0001", ...]`.

**Tokenization**: Whitespace split + lowercase → stopword filter (127 tokens, P1Q-04) → suffix-stripping stemmer. Stemmer is pure-Python (no external deps), 8 suffix rules longest-first, minimum stem 4 chars. Both stopword filtering and stemming are config-controlled (`bm25.stopword_filter`, `bm25.stemming_enabled`). Stemmer maps "documentation/documents/documented" → "document", "embeddings/embedding/embedded" → "embed", "searches" → "search", etc., improving morphological recall without harming precision. **Note**: existing CKBs built without stemming are incompatible — a full BM25 rebuild is required after enabling stemming, which happens automatically on the next `run_ingest()` call.

#### D3. File path convention: CWD-relative with cache_root parameter

**Choice**: Both `BM25Store` and `QdrantStore` follow CP-02's `cache.py` convention: CWD-relative paths with a `cache_root` parameter defaulting to `"ckb"`.

- BM25: `ckb/{ckb_id}/indexes/bm25/bm25_index.bin` + `bm25_docmap.json`
- Qdrant local: `ckb/{ckb_id}/qdrant/`

**Rationale**: Consistency with CP-02 cache pattern. The `cache_root` parameter allows tests to use temp directories.

#### D4. Qdrant collection: create-if-not-exists, Cosine distance, in-memory

**Choice**: `QdrantStore.ensure_collection()` creates the collection if it doesn't exist. If it exists with matching vector config, no-op. If mismatched config, raise error.

**Parameters**: distance=Cosine, on_disk_payload=False.

**Collection name**: `chunks_{safe_model_id}_{dim}_v1` where `safe_model_id` sanitizes `/` and `:` to `_`. Version always `v1`; model-swap versioning deferred to CP-20.

**Rationale**: Cosine distance is standard for normalized embedding models. In-memory matches architecture §4.2. Create-if-not-exists is idempotent for re-runs and add-later ingests.

#### D5. Config disambiguation: runtime.* is canonical

**Choice**: `runtime.dedup.skip_embed_duplicates` and `runtime.boilerplate.exclude_from_index` are canonical config values. `fixed_constants.index_hygiene` is documentation only, not read by code.

**Rationale**: The `runtime` section is the established pattern for all operational parameters.

#### D6. Error handling: per-source hard failure, pipeline continues

**Choice**: Failures raise specific exceptions (`EmbedError`, `QdrantUpsertError`, `BM25BuildError`). The CP-06 orchestrator catches these and marks the source with the failure reason (`embed_error`, `qdrant_error`). The ingest run continues with remaining sources.

**Rationale**: Matches architecture §7.1 failure taxonomy. A single source failing to embed should not block the entire ingest run.

#### D7. embed_chunks return type: list of (chunk, vector) tuples

**Choice**: `embed_chunks(chunks, config) -> list[tuple[ChunkRecord, list[float]]]` — returns only chunks that were actually embedded. Skipped chunks (duplicate, boilerplate, empty text_norm) are excluded.

**Rationale**: The caller needs both the chunk and its vector for Qdrant payload construction. Excluding skipped chunks means the result can be passed directly to `QdrantStore.upsert()`.

---

### Consequences

1. **metadata_denorm.py** is the single point where doc-level data flows into chunk metadata. Any new payload field from the doc table must be added here.
2. **QdrantStore** is self-contained — only needs ChunkRecord + vectors, no doc table access.
3. **BM25Store.build()** requires a SQLite connection (queries all CKB chunks). Not a pure function over a chunk list.
4. **Exception classes** (`EmbedError`, `QdrantUpsertError`, `BM25BuildError`) are the contract between CP-05 and CP-06.
5. **Tests** must handle that duplicate/boilerplate flags are null/false until CP-11 — skip logic is a no-op in CP-05 tests but must be present in code.

---

## ADR-0005: Sequential processing for Phase 1 ingest pipeline

**Status**: Accepted

**Date**: 2026-02-17

**Context**: §5.2 specifies "bounded worker pool" with separate concurrency limits for fetch, parse, and embedding. The open question was whether to use asyncio, threading, or sequential processing.

---

### Decision

**Choice**: Sequential processing (synchronous for-loop over URLs). No asyncio, no threading.

**Rationale**:
1. **SQLite single-writer constraint** (ADR D2): SQLite WAL mode supports concurrent reads but only one writer. The pipeline writes to SQLite at every stage (status transitions, doc insert, chunk insert, metrics). True concurrency would require connection pooling, write serialization, or per-source databases — all adding complexity with minimal benefit at expected scale.
2. **Ollama is single-GPU**: Embedding concurrency is limited to 1 (`EMBED_CONCURRENCY=1`) because the GPU processes one batch at a time. Concurrent sources would queue at the embedding stage anyway.
3. **Per-source budget is generous**: 120s per source × 100 sources = 3.3 hours worst case. Expected use case is < 50 URLs per CKB, completing in minutes sequentially.
4. **Simplicity**: Sequential processing is easier to debug, trace, and test. No race conditions, no deadlocks, no connection pool management.

**Future upgrade path**: If profiling reveals that fetch I/O wait dominates (unlikely — parse and embed dominate), concurrency can be added at the fetch stage only using `concurrent.futures.ThreadPoolExecutor` with fetch_concurrency=3. Parse and embed stages would remain sequential. This is a backward-compatible change requiring no interface modifications.

---

### Trade-offs

- **Slower for I/O-bound workloads**: If many URLs have slow servers, sequential fetch adds wall-clock time. Mitigated by per-source timeout (20s) and retry limits (2).
- **Underutilizes CPU during fetch waits**: Acceptable — CPU-bound stages (parse, chunk) are fast (<1s per source), and GPU-bound stages (embed) cannot be parallelized.

---

### Consequences

1. `orchestrator.py` uses a simple `for url in urls:` loop. No worker pool, no async runtime.
2. §5.2 "bounded worker pool" is satisfied trivially: pool size = 1 for all stages.
3. All concurrency config values (`fetch: 3`, `parse: 2`, `embed: 1`) remain in `ckb_config.yaml` for future use but are not enforced by the current implementation.
4. Per-source timing in `metrics_source` reflects sequential execution (no overlap between sources).
