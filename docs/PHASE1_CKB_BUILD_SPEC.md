# PHASE1_CKB_BUILD_SPEC.md

Offline, free-stack CKB building spec for a high-reliability, low-latency local RAG system (Phase 1 only).

This document includes all required Phase 1 features (no v1/v1.1 split). It explicitly excludes higher-complexity items listed in Section 20.

---

## 0. Scope

Phase 1 builds a Central Knowledge Base (CKB) from user-provided sources (URLs now; files later). It produces:

- Locally cached source artifacts

- Parsed, normalized text and typed elements

- Structure-aware chunks with stable citation anchors

- Deterministic metadata and quality tiers (OK, DEGRADED, FAILED)

- Vector index in Qdrant (local) and sparse BM25 index

- A within-CKB graph with guaranteed usefulness (adjacency/structure edges always exist; explicit edges when extractable; suggested edges optional)

- Near-duplicate suppression and per-domain boilerplate suppression

- Full ingest report with retries and structured metrics

Non-goals (Phase 1):

- No answering (Phase 2)

- No query decomposition (Phase 2)

- No LLM-generated metadata or summaries

---

## 1. High-level architecture

### 1.1 Pipeline overview (ASCII)

User URLs

|

v

[Ingest Run Orchestrator]

|

+--> For each Source (bounded concurrency)

|

v

[Fetch Router] -> basic fetch (httpx) -> cache raw

|          |

|          +-> if SPA/empty -> rendered fetch (Playwright) -> cache raw_rendered

v

[Parse Router]

|

+-> HTML: Unstructured -> fallback trafilatura

+-> PDF: paper route (GROBID) OR general route (Unstructured/PyMuPDF/pdfplumber)

+-> Legal pass: LexNLP (additive)

|

v

[Normalize Elements] -> DocumentElement JSON + cleaned text (raw + norm)

|

v

[Quality Eval] -> OK / DEGRADED / FAILED (FAILED is rare and strict)

|

v

[Chunker] -> structure-aware chunks + anchors + metadata

|

v

[Chunk Integrity Validator] -> merge/split repairs for broken chunks

|

v

[OCR Fallback] (Tesseract, only if near-empty text) -> re-normalize -> re-quality -> re-chunk -> re-validate

|

v

[Near-Duplicate Clustering] (SimHash) -> mark duplicates, optionally skip embedding duplicates

|

v

[Per-domain Boilerplate Suppression] -> detect repeated paragraphs, drop/downweight

|

v

[Index Builder]

|

+-> Embeddings (Ollama) -> Qdrant upsert with payload

+-> BM25 build/update

|

v

[Graph Builder]

|

+-> Always: adjacency + heading-parent edges (structure graph)

+-> Explicit edges: references/defines/cites (spacy + GROBID + LexNLP + patterns)

+-> Suggested edges: similarity+cues (optional, capped)

|

v

[Manifest + Metrics + Report]

### 1.2 Core design principles

- Salvage-first ingestion: index DEGRADED content unless truly unusable

- Deterministic metadata only in Phase 1

- Structure-aware chunking with post-validation to preserve atomic facts

- Dedup and boilerplate suppression to reduce index noise

- Versioning and canonicalization to avoid stale/duplicate contradictions

- Observability: per-source timing, quality signals, and failure taxonomy

- Bounded work: per-source time budgets, capped OCR and capped graph work

---

## 2. Libraries and components (free)

Fetching:

- httpx (basic fetch, retries, caching)

- Playwright (rendered fetch fallback)

Parsing and structure:

- Unstructured (partition into typed elements)

- trafilatura (fallback main-text extraction for HTML)

- PyMuPDF (general PDF extraction)

- pdfplumber (table/layout helper for PDFs)

- GROBID (scientific papers: sections and citations)

- LexNLP (legal citations and legal signals)

- spaCy (rule-based token matching for references and patterns)

Storage:

- SQLite (metadata, chunks, edges, ingest runs, manifests pointers, metrics)

- Qdrant local (vector store with payload filtering)

- BM25 implementation (in-process, persisted artifacts)

Embeddings:

- Ollama embeddings endpoint with a dedicated embedding model

Graph:

- Edges persisted in SQLite

- Optional: NetworkX in memory for traversal (not required for Phase 1)

---

## 3. Storage layout

### 3.1 Filesystem per CKB

ckb/{ckb_id}/

raw/

{source_id}/

basic_response.bin

rendered_response.bin (optional)

headers.json

parsed/

{doc_id}/

elements.json

text_raw.txt

text_norm.txt

tables.json (optional)

chunks/

{doc_id}.jsonl (or parquet)

indexes/

bm25/

bm25_index.bin

bm25_docmap.json

manifest/

manifest_{ingest_run_id}.json

### 3.2 SQLite schema (minimum viable)

Table: ckb

- ckb_id (PK)

- name

- created_at

- updated_at

- build_status (building, ready, partial, failed)

- config_version

Table: ingest_run

- ingest_run_id (PK)

- ckb_id (FK)

- created_at

- finished_at

- status (running, completed, completed_with_failures, failed)

- stats_json (aggregate metrics)

Table: source

- source_id (PK)

- ingest_run_id (FK)

- ckb_id (FK)

- url_original

- url_final

- canonical_url

- domain

- content_type

- fetch_method (basic, rendered, mixed)

- status (queued, fetching, parsing, quality_eval, chunking, indexing, graph, done, failed, duplicate)

- attempt_count

- retry_count

- error_reason

- fetched_at

- etag

- last_modified

- content_hash

- duplicate_of_source_id (nullable)

Table: doc

- doc_id (PK)

- source_id (FK)

- ckb_id (FK)

- version (int)

- active (bool)

- title

- author

- published_at (nullable)

- date_confidence (low, med, high)

- language

- doc_type (wiki, news, paper, book_report, legal, generic_web)

- parser_used

- ocr_used (bool)

- ocr_engine (nullable)

- ocr_pages_processed (int)

- quality_tier (ok, degraded, failed)

- quality_score (0..1)

- quality_signals_json

- outline_json

Table: chunk

- chunk_id (PK)

- doc_id (FK)

- ckb_id (FK)

- chunk_index (int)

- active (bool)

- heading_path_json

- chunk_type (paragraph, list_item, table_row, table_caption, code, definition, clause)

- page (nullable)

- element_index_start (nullable)

- element_index_end (nullable)

- start_offset (nullable)

- end_offset (nullable)

- text_raw_path (or inline)

- text_norm_path (or inline)

- duplicate_of_chunk_id (nullable) # near-duplicate clustering

- boilerplate_flag (bool)

- metadata_json (includes quality, anchors, table ids, cue tags, etc.)

Table: edge

- edge_id (PK)

- ckb_id (FK)

- from_chunk_id (FK)

- to_chunk_id (FK, nullable if external target)

- to_external_ref (nullable) # URL/DOI/statute ref if not mapped

- edge_type (

adjacent,

parent,

references,

defines,

cites,

same_topic,

supports,

contradicts,

conditions_for,

elaborates

)

- suggested (bool)

- active (bool)

- confidence (0..1)

- provenance (structure, spacy_matcher, grobid, lexnlp, similarity)

- evidence_json (matched span, labels)

- created_at

Table: metrics_source (recommended)

- source_id (FK)

- ingest_run_id (FK)

- fetch_time_ms

- parse_time_ms

- chunk_time_ms

- validate_time_ms

- ocr_time_ms

- dedup_time_ms

- boilerplate_time_ms

- embed_time_ms

- qdrant_time_ms

- bm25_time_ms

- graph_time_ms

- extracted_chars

- chunk_count

- quality_tier

- quality_score

- failure_reason

---

## 4. Canonicalization, dedup, and versioning

### 4.1 URL canonicalization

- Strip tracking parameters (utm_*, fbclid, gclid, etc.)

- Normalize scheme/host casing

- Resolve redirects to url_final

- If HTML contains rel=canonical, store canonical_url

- Store domain for reporting and failure grouping

### 4.2 Content dedup (within a CKB)

- Compute content_hash over raw bytes (basic or rendered, whichever used)

- If identical hash already exists:

- mark new source as duplicate

- set duplicate_of_source_id

- do not re-index or re-embed

### 4.3 Content updates (same URL, changed content)

- Detect change via etag/last_modified and content_hash

- Create new doc version:

- old doc.active = false

- old chunks.active = false

- old edges touching inactive chunks.active = false

- Qdrant:

- delete inactive points by filter (doc_id, version) OR keep but filter active=true later

- Always store embedding_model_id and dim in manifest; if model dim changes, rebuild into a new collection.

---

## 5. Ingest run orchestration

### 5.1 Multi-link ingest and add-later ingest

- User can submit N links at CKB creation.

- User can later submit additional links to the same CKB.

- Each submit creates a new ingest_run_id and processes only new/changed sources.

### 5.2 Concurrency

- Bounded worker pool

- Separate limits for:

- fetch concurrency

- parse concurrency

- embedding batch throughput

### 5.3 Status transitions

source.status transitions:

queued -> fetching -> parsing -> quality_eval -> chunking -> validating -> dedup -> boilerplate -> indexing -> graph -> done

or -> failed

or -> duplicate

All transitions must be persisted with timestamps for UI.

---

## 6. Build-time decision router

### 6.1 Content type detection cascade

HTTP Content-Type header (if URL)
Magic bytes sniff for PDF (%PDF)
Extension fallback
Routes:

- text/html -> HTML pipeline

- application/pdf -> PDF pipeline

### 6.2 SPA and "empty shell" detection (HTML)

Trigger rendered fetch if:

- extracted main text length is below TEXT_MIN

- content density is low

- script-heavy shell detected (heuristics)

### 6.3 Doc type labeling (heuristics, deterministic)

doc_type signals:

- wiki: domain/path patterns, known wiki markers

- news: JSON-LD article metadata, published dates, article tag structure

- paper: "Abstract" + "References" + DOI patterns

- legal: section symbol, clause numbering density, legal keywords

- book_report: PDF with long continuous sections, no paper markers

---

## 7. Rescue ladder and salvage-first policy

### 7.1 HTML rescue ladder (bounded)

basic fetch + Unstructured
basic fetch + trafilatura
rendered fetch (Playwright) + Unstructured
rendered fetch + trafilatura
Stop when minimal viability passes. If time budget hit but viability passes, accept best output as DEGRADED.

### 7.2 PDF rescue ladder (bounded)

Unstructured PDF partition
PyMuPDF text extraction
pdfplumber augmentation (tables)
If paper signals present, run GROBID (prefer earlier)
Same salvage policy: if viability passes, index even if DEGRADED.

### 7.3 FAILED is rare and strict

Mark FAILED only if:

- After all ladder steps (or strict budget exhaustion), extracted text is near-empty AND garbage-like.

---

## 8. Normalization and text representation

### 8.1 DocumentElement schema

Fields:

- element_type: title, heading, paragraph, list_item, table, table_row, code

- text

- heading_path (array of strings)

- page (PDF) OR element_index (HTML)

- bbox (optional for PDF)

- source_anchor (min info for citations)

Persist:

- parsed/{doc_id}/elements.json

### 8.2 Two text forms

- text_raw: preserves original formatting for citations display

- text_norm: normalized for BM25, embeddings, and matchers

Normalization:

- Unicode NFKC

- whitespace normalization

- remove repeated headers/footers when detected

- preserve numbering and punctuation

---

## 9. Quality evaluation

### 9.1 Minimal viability test

Viable if:

- text_norm length >= VIABLE_MIN_CHARS

- alphabetic ratio >= ALPHA_MIN_RATIO

- not dominated by repeated boilerplate

If not viable, continue rescue ladder. If still not viable after ladder, mark FAILED.

### 9.2 Quality tier and score

quality_tier:

- ok if quality_score >= OK_THRESHOLD

- degraded otherwise (but viable)

quality_score in [0,1]:

Compute deterministic features (example set):

- f_len: normalized text length

- f_alpha: alphabetic ratio

- f_boiler: 1 - boilerplate estimate

- f_repeat: 1 - repetition score (headers/footers)

- f_struct: structural richness (elements count distribution)

- f_parse_conf: parser confidence proxy (grobid > unstructured > trafilatura; rendered fetch can increase)

Example scoring:

quality_score = clamp01(

w_len*f_len +

w_alpha*f_alpha +

w_boiler*f_boiler +

w_repeat*f_repeat +

w_struct*f_struct +

w_parse*f_parse_conf

)

Store:

- quality_signals_json with all feature values and weights used.

---

## 10. OCR fallback policy (Tesseract)

### 10.1 Trigger

Run OCR only when:

- PDF route, after rescue ladder

- minimal viability fails (near-empty text)

- source is not blocked by budget caps

### 10.2 Budgeting

- Per-source OCR page cap OR time cap

- If OCR produces viable text, accept as DEGRADED by default unless signals are strong

Persist:

- doc.ocr_used, doc.ocr_engine="tesseract", doc.ocr_pages_processed

- OCR-derived quality signals in doc.quality_signals_json

---

## 11. Chunking spec (structure-aware)

### 11.1 Chunk units

- paragraph blocks

- list items

- table_caption (table title/notes)

- table_row (row-to-text)

- code blocks

- definition blocks

- clause blocks (numbered legal-like segments)

### 11.2 Size enforcement

- Enforce after structure boundaries

- If too long:

- split at sentence boundaries

- preserve clause numbering

- Keep minimal overlap only when needed for coherence; do not intentionally duplicate content.

### 11.3 Citation anchors

Each chunk must have enough anchors to cite:

- url_final + title

- heading_path

- page number (PDF) or element index range (HTML)

- offsets when feasible

- store a short citation snippet (e.g., first 200 chars of text_raw)

---

## 12. Chunk integrity validator (required)

### 12.1 Purpose

Detect and repair chunk boundaries that break atomic meaning and reduce retrieval quality.

### 12.2 Deterministic checks (examples)

- Sentence integrity:

- no chunk ends with an obviously incomplete sentence fragment

- unmatched parentheses/quotes/brackets indicates a split error

- List integrity:

- list header must be included with list items (merge with nearest header chunk)

- Definition integrity:

- term and definition sentence must be in same chunk

- Clause integrity:

- keep (a)(i)(A) chains together when possible

- Table integrity:

- table_row must include header mapping; if missing, attach from nearest table_caption

### 12.3 Repair actions

- Merge adjacent chunks within same section

- Split at cleaner sentence boundaries

- Re-label chunk_type if patterns indicate definition/clause/list

Store a validator report per doc (counts and actions) in doc.quality_signals_json or separate audit file.

---

## 13. Near-duplicate chunk clustering (required)

### 13.1 Purpose

Reduce index noise and repeated content that harms retrieval.

### 13.2 Method

Compute SimHash (or MinHash) on text_norm for each chunk.

- Cluster by small Hamming distance threshold.

- Select a canonical chunk per cluster (highest quality_score, longest meaningful content).

- Mark others as near-duplicates:

- chunk.duplicate_of_chunk_id = canonical_id

### 13.3 Embedding policy for duplicates

Option A (recommended):

- Skip embeddings for duplicate chunks and do not upsert them to Qdrant.

- Keep them in SQLite for provenance and display.

Option B:

- Embed all, but downweight duplicates later (adds build time).

Phase 1 default: Option A.

---

## 14. Per-domain boilerplate suppression (required)

### 14.1 Purpose

Remove navigation, cookie banners, repeated footers/headers that leak into content extraction.

### 14.2 Method

Within each domain in the CKB:

- Track normalized paragraphs across docs.

- If a paragraph appears in >= BOILER_MIN_DOCS docs (or exceeds frequency threshold), label as boilerplate.

- For chunks dominated by boilerplate paragraphs:

- set chunk.boilerplate_flag = true

- exclude from embedding and BM25 indexing by default (but keep for audit)

This is deterministic and does not require external reputation signals.

---

## 15. Table handling (required)

### 15.1 Dual representation

For each table:

- structured JSON (rows, cols, headers) if possible

- table_caption chunk: nearby title/notes/context

- table_row chunks: "Header1: v1 | Header2: v2 | ..."

### 15.2 Header normalization

- Collapse multi-row headers into a canonical header map when feasible.

- Store header_mapping_confidence.

Chunk metadata:

- table_id

- row_id

- row_key if a key column exists

- header_mapping_confidence

---

## 16. Index building (required)

### 16.1 Embeddings (Ollama)

- Batch chunks by size and count

- Embed text_norm (not raw)

- Skip chunks flagged as boilerplate or duplicates

- Store embedding_model_id and dim in manifest

### 16.2 Qdrant local (single collection, payload filtering)

Collection name pattern:

- chunks_{embedding_model_id}_{dim}_v{n}

Point:

- id = chunk_id

- vector = embedding

- payload includes:

- ckb_id

- doc_id

- source_id

- doc_version

- active (true)

- url_final

- title

- doc_type

- language

- published_at

- heading_path

- chunk_type

- page

- quality_tier

- quality_score

### 16.3 BM25

- Build BM25 over chunk text_norm

- Exclude boilerplate and duplicates by default

- Optionally boost title/headings by concatenating as prefixed tokens

Persist:

- bm25 index artifact

- mapping from bm25 internal ids to chunk_id

---

## 17. Graph building (required)

### 17.1 Structure graph (always built)

Guaranteed useful explicit cross-links exist.

Edges:

- adjacent: chunk_i <-> chunk_(i+1) within same section

- parent: heading chunk/node -> child chunks in that heading scope

Extend “graph build” to extract + store explicit edges:

HTML/wiki/markdown hyperlinks
legal section refs (Section/Article/§ patterns)
DOI/arXiv refs (pattern-based)
Set:

- suggested=false

- confidence=1.0

- provenance="structure"

### 17.2 Explicit edges (high precision)

Sources:

- spaCy Matcher: "Section 3.2", "Appendix A", "Figure 4", "Chapter IV"

- GROBID: in-text citations and bibliography linking

- LexNLP: legal citation extraction

- Definition patterns: "X means", "X shall mean"

Edge types:

- references

- defines

- cites

confidence:

- high (e.g., 0.9 to 1.0) when directly extracted

If target cannot be resolved to a chunk, store to_external_ref.

### 17.3 Suggested edges (optional but supported, capped)

Goal: narrative navigation inside the CKB (not truth).

Input set:

- only chunks with cue tags (requires, enables, depends on, however, except, notwithstanding)

Method:

- For each cue-tagged chunk, retrieve similar candidates within the CKB using hybrid similarity (implementation choice deferred to Phase 2, but Phase 1 stores prerequisites: cue tags, chunk ids, and similarity hooks).

- Create edges:

- same_topic

- supports

- contradicts

- conditions_for

- elaborates

Confidence model (deterministic):

- combine similarity score, cue compatibility, keyword overlap, optional shared entities

Store as suggested=true.

Caps:

- max edges per chunk

- max edges per doc

- global cap per ingest run

Lifecycle:

- edges only among active chunks

- on doc update, mark edges touching inactive chunks as inactive

---

## 18. Observability and metrics (required)

### 18.1 Per-source metrics

Persist:

- fetch_time_ms

- parse_time_ms

- chunk_time_ms

- validate_time_ms

- ocr_time_ms

- dedup_time_ms

- boilerplate_time_ms

- embed_time_ms

- qdrant_time_ms

- bm25_time_ms

- graph_time_ms

- extracted_chars

- chunk_count

- quality_tier, quality_score

- failure_reason (taxonomy)

### 18.2 Ingest-run aggregates

- total sources

- ok/degraded/failed/duplicate counts

- stage time totals

- top failure categories by count

- OCR usage count

- duplicates skipped count

- boilerplate chunks excluded count

---

## 19. Ingest report (UI contract)

### 19.1 Summary

- Sources submitted: N

- Done: X

- OK: A

- DEGRADED: B

- FAILED: C

- DUPLICATE: D

### 19.2 Per-source row fields

- url_original, url_final

- status

- fetch_method (basic, rendered)

- parser_used

- doc_type

- quality_tier and score

- chunk_count

- ocr_used (yes/no)

- duplicates_skipped_count

- boilerplate_excluded_count

- error_reason (if failed)

### 19.3 Actions

- Retry FAILED (extended budget)

- Retry DEGRADED with forced rendered fetch (HTML) or alternate parser (PDF)

- Remove source from CKB

- Export report JSON

---

## 20. Security and limits

- Deny unsafe URL schemes (file://, etc.)

- Max download size per source

- Timeouts and rate limiting

- OCR page/time caps

- Concurrency caps

---

## 21. Explicit exclusions (not in Phase 1)

These are intentionally excluded to limit complexity while preserving quality and constraints:

- Late-interaction indexing (ColBERT-style) in Phase 1

- Learned sparse retrievers (SPLADE-style) in Phase 1

- Aggressive semantic edge typing beyond capped suggested edges

- Any LLM-based metadata extraction or document summarization in Phase 1

- Heavy table structure reconstruction beyond caption + row-to-text + basic header normalization

---

## 22. Final outputs of Phase 1

A CKB is "ready" if:

- At least 1 viable doc indexed

- Chunk count >= MIN_CHUNKS

- Qdrant and BM25 artifacts exist

- Manifest written

- Metrics and ingest report persisted

---

## 23. Config constants (placeholders to define)

- TEXT_MIN, VIABLE_MIN_CHARS, ALPHA_MIN_RATIO

- OK_THRESHOLD

- per-source time budget (fetch, parse, OCR)

- concurrency limits

- max chunk size targets

- SimHash Hamming threshold

- BOILER_MIN_DOCS (or frequency threshold)

- max suggested edges per chunk/doc/run

- embedding_model_id, dim