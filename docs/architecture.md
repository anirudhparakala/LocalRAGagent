# Architecture Document — Local RAG System

Spec refs: `PHASE1_CKB_BUILD_SPEC.md`, `PHASE2_RAG_BUILD_SPEC.md`
Config refs: `config/ckb_config.yaml`, `config/rag_config.yaml`

---

## 1. System overview

Two-phase offline RAG system running entirely locally on a single machine (RTX 4070, 12 GB VRAM).

- **Phase 1 (offline)**: Build a Central Knowledge Base (CKB) from URLs — fetch, parse, chunk, index, graph.
- **Phase 2 (online)**: Conversational citation-first QA over one or more CKBs — retrieve, rerank, generate, verify.

No cloud dependencies. All models served via Ollama. All storage is local (SQLite + Qdrant + filesystem).

---

## 2. Component map

```
src/rag/
├── config.py                    # YAML loader → CKBConfig + RAGConfig dataclasses
├── main.py                      # CLI entry: create_ckb(), ingest(), query()
├── db/
│   ├── connection.py            # SQLite connection factory (WAL, FK on)
│   ├── schema.py                # DDL for all 9 tables
│   ├── ops_source.py            # Source CRUD + status transitions
│   ├── ops_doc.py               # Doc CRUD + versioning
│   ├── ops_chunk.py             # Chunk bulk insert (inline/file-path)
│   ├── ops_edge.py              # Edge bulk insert + dedup constraint
│   ├── ops_ingest_run.py        # Ingest run lifecycle
│   ├── ops_metrics.py           # metrics_source writes
│   └── ops_session.py           # Session + turn_trace CRUD
├── models/
│   ├── ids.py                   # ID generators (ckb_id, source_id, doc_id, chunk_id, edge_id, qdrant uuid5)
│   ├── fetch.py                 # FetchResult
│   ├── elements.py              # DocumentElement
│   ├── chunk.py                 # ChunkRecord
│   ├── edge.py                  # EdgeRecord
│   ├── turn.py                  # TurnResult (aggregates all step outputs)
│   └── schemas.py               # All Phase 2 dataclasses (SessionState, QUR, RetrievalPlan,
│                                #   CandidateSet, RerankedEvidenceList, ContextBundle,
│                                #   GeneratedAnswer, AnswerOutlineMap, VerifiedAnswerResult)
├── ingest/
│   ├── orchestrator.py          # run_ingest(): creates run, iterates sources, bounded concurrency
│   ├── pipeline.py              # process_source(): single-source sequential pipeline
│   ├── fetcher.py               # basic_fetch(), rendered_fetch() (Playwright optional)
│   ├── api_fetcher.py           # API routing for Wikipedia + arXiv; bypasses rescue ladder
│   ├── canonicalize.py          # URL canonicalization + domain extraction
│   ├── cache.py                 # Raw byte caching to filesystem
│   ├── spa_detect.py            # SPA heuristics (TEXT_MIN, script density)
│   ├── rescue_html.py           # 5-step HTML rescue ladder
│   ├── rescue_pdf.py            # 4-step PDF rescue ladder
│   ├── parse_html.py            # Unstructured + trafilatura parsers
│   ├── parse_pdf.py             # Unstructured + PyMuPDF + pdfplumber + GROBID
│   ├── normalize.py             # NFKC, whitespace, text_raw + text_norm
│   ├── quality.py               # Viability test + 6-feature quality score
│   ├── doc_type.py              # Heuristic doc_type labeling
│   ├── chunker.py               # Structure-aware chunking (§11)
│   ├── chunk_validator.py       # Integrity checks + repairs (§12)
│   ├── token_estimate.py        # len(text_norm) // chars_per_token
│   ├── dedup.py                 # SimHash near-duplicate clustering
│   ├── boilerplate.py           # Per-domain boilerplate suppression
│   ├── ocr.py                   # Tesseract OCR fallback
│   ├── table_handler.py         # Dual table representation (JSON + row chunks)
│   ├── graph_builder.py         # Adjacency + parent + explicit edges
│   ├── versioning.py            # Re-ingest: version docs, deactivate old
│   ├── manifest.py              # Manifest JSON generation
│   ├── report.py                # Ingest report (UI contract)
│   ├── readiness.py             # CKB readiness check (§22)
│   └── edge_extractors/
│       ├── spacy_matcher.py     # "Section 3.2", "Appendix A" patterns
│       ├── pattern_matcher.py   # Definition patterns, DOI/arXiv regex
│       ├── grobid_extractor.py  # GROBID citation edges (optional)
│       └── lexnlp_extractor.py  # LexNLP legal citation edges (optional)
├── index/
│   ├── embedder.py              # Ollama batch embedding, skip dup/boilerplate
│   ├── qdrant_store.py          # Qdrant collection CRUD, upsert, search, delete
│   ├── bm25_store.py            # rank_bm25 build, query, persist/load
│   └── metadata_denorm.py       # Copy doc quality → chunk metadata_json
└── query/
    ├── session.py               # SessionState init, update, service availability checks
    ├── understanding.py         # Non-LLM query understanding (Step 2)
    ├── injection.py             # 5 regex prompt-injection patterns
    ├── planner.py               # RetrievalPlan builder (Step 3)
    ├── retriever.py             # BM25 + dense + warm-start + RRF fusion (Step 4)
    ├── reranker.py              # CrossEncoder + heuristic fallback (Step 5)
    ├── graph_expander.py        # Post-rerank graph expansion + mini-rerank
    ├── not_found.py             # 4-signal AND gate for "not found"
    ├── packager.py              # Context packaging + token budgets (Step 6)
    ├── generator.py             # Ollama generation + strict grounding (Step 7)
    ├── verifier.py              # Citation validity + coverage + anti-laundering (Step 8)
    ├── trace.py                 # TurnTrace persistence (Step 9)
    └── pipeline.py              # answer_query(): wires Steps 2–8
```

---

## 3. Data flow

### 3.1 Phase 1 — Ingest pipeline

```
User URLs
    │
    ▼
orchestrator.run_ingest(ckb_id, urls, config)
    │
    ├─► For each URL (bounded concurrency):
    │       │
    │       ▼
    │   pipeline.process_source()
    │       │
    │       ├─ fetcher.basic_fetch()         → FetchResult + cache raw bytes
    │       ├─ canonicalize.canonicalize_url()→ canonical_url, domain, source_id
    │       ├─ [content type router]         → HTML or PDF pipeline
    │       │
    │       ├─ HTML path:
    │       │   └─ rescue_html.html_rescue_ladder()
    │       │       ├─ Step 1: Unstructured    → viability check
    │       │       ├─ Step 2: trafilatura     → viability check
    │       │       ├─ Step 3: SPA detect → rendered_fetch (once)
    │       │       ├─ Step 4: rendered + Unstructured → viability check
    │       │       └─ Step 5: rendered + trafilatura  → viability check
    │       │
    │       ├─ PDF path:
    │       │   └─ rescue_pdf.pdf_rescue_ladder()
    │       │       ├─ Unstructured → PyMuPDF → pdfplumber
    │       │       └─ GROBID (if paper signals)
    │       │
    │       ├─ normalize.normalize_text()    → text_raw, text_norm, elements.json
    │       ├─ quality.evaluate_quality()    → quality_score, quality_tier
    │       ├─ [if FAILED and PDF] → ocr.ocr_fallback() → re-normalize → re-quality
    │       ├─ chunker.chunk_document()      → ChunkRecord list
    │       ├─ chunk_validator.validate()    → repaired chunks + report
    │       ├─ dedup.deduplicate_chunks()    → mark duplicate_of_chunk_id
    │       ├─ boilerplate.suppress()        → mark boilerplate_flag
    │       ├─ embedder.embed_chunks()       → vectors (skip dup/boilerplate)
    │       ├─ qdrant_store.upsert()         → Qdrant points with 17-field payload
    │       ├─ bm25_store.build()            → BM25 index + docmap
    │       ├─ graph_builder.build_graph()   → adjacency + parent + explicit edges
    │       └─ ops_metrics.write()           → metrics_source row
    │
    ├─► manifest.write_manifest()            → manifest JSON with resolved config
    ├─► report.generate_ingest_report()      → ingest report JSON
    └─► readiness.check_readiness()          → CKB build_status = "ready"
```

### 3.2 Phase 2 — Query pipeline

```
User query + SessionState
    │
    ▼
pipeline.answer_query(raw_text, session, config)
    │
    ├─ Step 2: understanding.understand_query()
    │       → standalone_query, intent, entities, grounding_mode
    │       → injection.detect_injection() → strict mode if matched
    │
    ├─ Step 3: planner.build_retrieval_plan()
    │       → RetrievalPlan (query forms, filters, budgets, graph policy)
    │
    ├─ Step 4: retriever.retrieve_candidates()
    │       ├─ bm25_store.query() → top N_bm25 (50)
    │       ├─ qdrant_store.search() → top N_dense (80)
    │       ├─ warm-start injection (if follow-up)
    │       ├─ union + dedup + exclusions + diversity caps
    │       ├─ RRF fusion (k=60)
    │       ├─ must_have_terms enforcement
    │       └─ → CandidateSet (up to union_cap=200)
    │
    ├─ Step 5: reranker.rerank()
    │       ├─ cross-encoder (primary) or heuristic (fallback)
    │       ├─ diversity shaping (post-rerank per-doc cap)
    │       ├─ [if graph enabled] graph_expander.expand_graph()
    │       │       → mini-rerank → merge into evidence list
    │       └─ → RerankedEvidenceList (top K=10 or 14)
    │
    ├─ not_found.evaluate_not_found()
    │       → 4-signal AND gate → "not found" or proceed
    │
    ├─ Step 6: packager.package_context()
    │       → ContextBundle (grounding instructions, evidence blocks,
    │         citation index D1.C1, token budget enforcement)
    │
    ├─ Step 7: generator.generate_answer()
    │       → Ollama qwen2.5:14b-instruct
    │       → GeneratedAnswer + AnswerOutlineMap
    │       → post-generation citation validity check
    │       → one regeneration attempt if invalid
    │
    ├─ Step 8: verifier.verify_answer()
    │       → citation ID validity, coverage, anti-laundering
    │       → VerifiedAnswerResult (pass/revised/downgraded)
    │
    └─ Step 9: session.update_session() + trace.persist_turn_trace()
            → updated topic_stack, entity_registry, last_cited_*
            → turn_trace row in SQLite
```

---

## 4. Storage architecture

### 4.1 SQLite (single DB per CKB)

| Table | Role | Key relationships |
|-------|------|-------------------|
| `ckb` | CKB metadata, build_status | Root entity |
| `ingest_run` | Per-run metadata + stats | FK → ckb |
| `source` | URL tracking, status, content_hash | FK → ckb, ingest_run |
| `doc` | Parsed doc metadata, quality, versioning | FK → source, ckb |
| `chunk` | Chunk text (inline or file-path), metadata | FK → doc, ckb |
| `edge` | Graph edges (adjacency, parent, explicit, suggested) | FK → chunk (from/to) |
| `metrics_source` | Per-source timing and counts | FK → source, ingest_run |
| `session` | Phase 2 session state | Standalone |
| `turn_trace` | Per-turn flight recorder | FK → session |

### 4.2 Qdrant (local, single collection per CKB+model)

- Collection name: `chunks_{model_id}_{dim}_v{n}`
- Point ID: `uuid5(NAMESPACE_CKB, chunk_id)` — deterministic
- Vector: 1024-dim from `snowflake-arctic-embed2:568m` (8192 token context window)
- Payload: 17 fields (chunk_id, ckb_id, doc_id, source_id, doc_version, chunk_index, active, url_final, title, doc_type, language, published_at, heading_path, chunk_type, page, quality_tier, quality_score)

### 4.3 Filesystem

```
ckb/{ckb_id}/
├── raw/{source_id}/              # Cached fetch bytes
│   ├── basic_response.bin
│   ├── rendered_response.bin     # Optional
│   └── headers.json
├── parsed/{doc_id}/              # Parsed artifacts
│   ├── elements.json
│   ├── text_raw.txt
│   ├── text_norm.txt
│   └── tables.json               # Optional
├── chunks/{doc_id}.jsonl          # Chunk export
├── indexes/bm25/                  # BM25 artifacts
│   ├── bm25_index.bin
│   └── bm25_docmap.json
└── manifest/
    └── manifest_{ingest_run_id}.json
```

### 4.4 BM25 (in-process)

- Library: `rank_bm25` (Okapi BM25, k1=1.5, b=0.75)
- Persisted as pickle + JSON docmap
- Rebuilt on each ingest run (covers all active chunks in CKB)
- Tokenization pipeline: lowercase → whitespace split → stopword filter (127 tokens) → suffix-stripping stemmer
- Stemmer: pure-Python, no external deps. 8 suffix rules (longest-first), minimum stem 4 chars. Maps "documentation/documents/documented" → "document", "embeddings/embedding/embedded" → "embed", etc. Config key: `bm25.stemming_enabled` (default: true)

---

## 5. External services

| Service | Used by | Required? | Fallback |
|---------|---------|-----------|----------|
| **Ollama** (embedding: `snowflake-arctic-embed2:568m`, 8192 ctx) | Phase 1 index build, Phase 2 dense retrieval | Yes (Phase 1 build, Phase 2 query) | None — hard failure |
| **Ollama** (generation: `qwen2.5:14b-instruct`) | Phase 2 answer generation | Yes (Phase 2 only) | None — hard failure |
| **Qdrant** (local mode) | Phase 1 vector store, Phase 2 dense retrieval | Yes | None — hard failure |
| **Playwright** | Phase 1 rendered fetch for SPAs | No | Skip rendered steps, log `playwright_available: false` |
| **GROBID** (localhost:8070) | Phase 1 scientific paper parsing + citation edges | No | Skip GROBID, log `grobid_available: false` |
| **LexNLP** | Phase 1 legal citation extraction | No | Skip legal edges, log `lexnlp_available: false` |
| **Tesseract** | Phase 1 OCR fallback for scanned PDFs | No | Skip OCR, mark FAILED if no text |
| **spaCy** (`en_core_web_sm`) | Phase 1 edge extraction, Phase 2 NER | Recommended | Degrade: no spaCy edges/NER |
| **cross-encoder** (`ms-marco-MiniLM-L-6-v2`) | Phase 2 reranking | No | Heuristic reranker fallback |

---

## 6. Key interfaces (cross-module contracts)

### 6.1 Phase 1 → Phase 2 handoff

Phase 2 reads Phase 1 artifacts. No runtime coupling.

| Artifact | Producer | Consumer | Contract |
|----------|----------|----------|----------|
| SQLite chunk table | `ops_chunk.py` | `packager.py`, `reranker.py`, `retriever.py` | `text_norm` for retrieval/reranking; `text_raw` for display |
| SQLite edge table | `graph_builder.py` | `graph_expander.py` | `(from_chunk_id, to_chunk_id, edge_type)` with `active=true` filter |
| Qdrant collection | `qdrant_store.py` | `retriever.py` | Search with payload filters (`ckb_ids`, `active=true`) |
| BM25 index | `bm25_store.py` | `retriever.py` | `query(text) -> list[(chunk_id, score)]` |
| Manifest | `manifest.py` | `session.py` | Embedding model_id + dim for Qdrant collection name |
| chunk.metadata_json | `metadata_denorm.py` | `reranker.py`, `packager.py` | `doc_quality_score`, `doc_quality_tier`, `token_estimate` |

### 6.2 Step-to-step data flow (Phase 2)

```
Step 2 → QueryUnderstandingResult → Step 3
Step 3 → RetrievalPlan            → Step 4, Step 5, Step 6
Step 4 → CandidateSet             → Step 5
Step 5 → RerankedEvidenceList     → Step 6, not_found check
Step 6 → ContextBundle            → Step 7, Step 8
Step 7 → GeneratedAnswer          → Step 8
Step 8 → VerifiedAnswerResult     → user + Step 9
Step 9 → updated SessionState     → Step 2 (next turn)
```

---

## 7. Failure points and mitigation

### 7.1 Phase 1 failure points

| Failure | Scope | Detection | Mitigation |
|---------|-------|-----------|------------|
| Fetch timeout / HTTP error | Per-source | httpx exception | Retry with backoff (2 retries); mark `fetch_timeout` or `fetch_http_error` |
| Unsafe URL scheme | Per-source | Pre-fetch check | Block immediately, `fetch_blocked_scheme` |
| Download too large | Per-source | Content-Length / streaming check | Abort fetch, `fetch_too_large` |
| Playwright crash/timeout | Per-source | Exception + timeout | Skip rendered path; accept basic fetch output as DEGRADED if viable |
| Parser exception | Per-source | Try/except around each parser | Continue rescue ladder; `parse_error` if all fail |
| Viability failure (after full ladder) | Per-source | quality.py check | Mark FAILED; `viability_failed` |
| OCR timeout/error | Per-source | Tesseract subprocess timeout | Skip OCR; accept non-viable as FAILED; `ocr_timeout` / `ocr_error` |
| Ollama embedding failure | Per-source | API exception | Mark `embed_error`; source fails at indexing stage |
| Qdrant upsert failure | Per-source | Client exception | Mark `qdrant_error`; source fails at indexing stage |
| Per-source total budget exceeded | Per-source | Timer check | Abort at current stage; `budget_exhausted` |
| GROBID unavailable | Per-CKB | Health check at ingest start | Skip GROBID steps globally; log `grobid_available: false` |
| LexNLP import failure | Per-CKB | Import check | Skip legal extraction; log `lexnlp_available: false` |

### 7.2 Phase 2 failure points

| Failure | Scope | Detection | Mitigation |
|---------|-------|-----------|------------|
| Qdrant unavailable | Session | Health check at session start | **Hard failure** — return error, no retrieval attempted |
| Ollama generation unavailable | Session | `/api/tags` check | **Hard failure** — return error |
| Ollama embedding failure | Per-query | API exception during dense retrieval | Return error for this query |
| BM25 index missing | Session | File existence check | **Soft** — dense-only retrieval; log `bm25_available: false` |
| Cross-encoder load failure | Session | Model load test | **Soft** — heuristic reranker; log `reranker_model: "heuristic_fallback"` |
| Generation produces invalid citations | Per-query | Step 8 citation validity check | One regeneration attempt; if still invalid → downgrade |
| Generation produces uncited claims | Per-query | Step 8 coverage check | Remove uncited units, append "insufficient evidence" |
| All not-found signals fire | Per-query | 4-signal AND gate | Return "Not found in selected sources" |
| Time budget exceeded (any step) | Per-query | Per-step timer | Degrade within step (reduce K, skip expansions); must still return answer |
| Prompt injection detected | Per-query | 5 regex patterns | Force `grounding_mode: "strict"`; do NOT block query |

---

## 8. Concurrency model

### Phase 1 (ingest)

- **Fetch**: up to `FETCH_CONCURRENCY` (3) parallel fetches via asyncio/threading
- **Rendered fetch**: `RENDER_CONCURRENCY` (1) — Playwright is single-browser
- **Parse**: `PARSE_CONCURRENCY` (2) parallel parse jobs
- **Embedding**: `EMBED_CONCURRENCY` (1) with `EMBED_BATCH_SIZE` (32) — GPU-bound
- Per-source total budget: 120s hard cap

### Phase 2 (query)

- Single-threaded per query (sequential steps 2→8)
- BM25 and dense retrieval can run in parallel within Step 4
- Time budgets per step (retrieval: 400ms, rerank: 1200ms, generation: 1500ms short)

---

## 9. VRAM budget (RTX 4070 Laptop, 8 GB)

| Model | VRAM (approx) | When loaded |
|-------|--------------|-------------|
| `snowflake-arctic-embed2:568m` (1024d, 8192 ctx) | ~1.2 GB | Phase 1 build + Phase 2 query (unloaded before generation) |
| `qwen2.5:14b-instruct` (Q4_K_M) | ~7.5 GB | Phase 2 generation only (after embed unload) |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | ~0.4 GB | Phase 2 reranking (CPU, no VRAM) |
| **Peak (sequenced)** | **~7.5 GB** | Phase 2 generation (embed unloaded) |
| **Headroom** | **~0.5 GB** | OS/driver overhead |

Phase 1 build only needs the embedding model (~1.2 GB). Phase 2 uses VRAM sequencing (spec_patch_latency L-3): the embed model unloads immediately after query embedding via `keep_alive: "0"`, freeing full 8GB for the generation model. Cross-encoder runs on CPU (tiny model, CPU-fast).
