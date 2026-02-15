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

- Playwright (rendered fetch fallback). Optional: if not installed, skip rendered fetch steps and log `playwright_available: false`.

Parsing and structure:

- Unstructured (partition into typed elements)

- trafilatura (fallback main-text extraction for HTML)

- PyMuPDF (general PDF extraction)

- pdfplumber (table/layout helper for PDFs)

- GROBID (scientific papers: sections and citations). Optional: if GROBID service is not reachable, skip GROBID steps and log `grobid_available: false`. Config: `optional_services.grobid.endpoint` (default `http://localhost:8070`).

- LexNLP (legal citations and legal signals). Optional: if LexNLP fails to import, skip legal citation extraction and log `lexnlp_available: false`.

- spaCy (rule-based token matching for references and patterns). Model: `en_core_web_sm` (configurable via `runtime.spacy.model`).

Storage:

- SQLite (metadata, chunks, edges, ingest runs, manifests pointers, metrics)

- Qdrant local (vector store with payload filtering)

- BM25 implementation (in-process, persisted artifacts). Library: `rank_bm25` (Okapi BM25, k1=1.5, b=0.75). Configurable via `runtime.bm25`.

Embeddings:

- Ollama embeddings endpoint with a dedicated embedding model. Default model: `snowflake-arctic-embed2:568m` (1024 dim, 8192 token context window). Configurable via `runtime.embedding.model_id`, `runtime.embedding.dim`, and `runtime.embedding.context_tokens`.
- **Constraint**: `CHUNK_MAX_TOKENS` MUST be strictly less than `embedding.context_tokens`. Config loader MUST validate this at startup and raise an error if violated.
- **Pre-embed guard**: If a chunk's `token_estimate` exceeds `embedding.context_tokens`, the embedder MUST skip that chunk, flag it with `embed_skipped: true` in `metadata_json`, and log a warning. The chunk is still stored in SQLite and BM25 but excluded from Qdrant.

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

- chunk_type (paragraph, list_item, table_row, table_caption, code, definition, clause, figure_caption, image_caption, blockquote, footnote, equation)

- page (nullable)

- element_index_start (nullable)

- element_index_end (nullable)

- start_offset (nullable)

- end_offset (nullable)

- text_raw (TEXT, nullable)          # inline text for chunks under inline_max_chars

- text_norm (TEXT, nullable)         # inline normalized text

- text_raw_path (TEXT, nullable)     # file path for large chunks (exclusive with text_raw)

- text_norm_path (TEXT, nullable)    # file path for large chunks (exclusive with text_norm)

- duplicate_of_chunk_id (nullable) # near-duplicate clustering

- boilerplate_flag (bool)

- metadata_json (includes quality, anchors, table ids, cue tags, oversized/truncated/code_split flags, etc.). Denormalized fields: `doc_quality_score` (float), `doc_quality_tier` (string), `token_estimate` (int). Citation anchors: `citation_anchors` object with `figure_number`, `table_number`, `footnote_number`, `equation_number`, `start_page`, `end_page` as applicable per chunk_type (§11.3). Updated when a new doc version is created (old chunks become inactive, new chunks get the new score).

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

### 3.3 ID generation schemes

All IDs are deterministic where possible to support reproducibility.

- **ckb_id**: `ckb_{sha256(name)[:12]}` (e.g., `ckb_a1b2c3d4e5f6`). Deterministic from CKB name. Immutable. Enables idempotent CKB creation and reproducible cross-session references.
- **ingest_run_id**: `run_{uuid4_hex8}`. Generated at ingest start. Non-deterministic (each run is unique).
- **source_id**: `src_{sha256(canonical_url)[:12]}`. Deterministic from canonical URL. If canonical_url is not yet known (pre-fetch), use `sha256(url_original)[:12]`. On redirect resolution, if canonical differs, create a new source_id and mark the old one as a redirect alias.
- **doc_id**: `doc_{source_id_suffix}_{version:03d}` (e.g., `doc_a1b2c3d4e5f6_001`). Deterministic from source + version. Version starts at 1.
- **chunk_id**: `chk_{doc_id_suffix}_{chunk_index:04d}` (e.g., `chk_a1b2c3d4e5f6_001_0001`). Deterministic from doc_id + chunk_index. chunk_index is 0-based, assigned after chunk integrity validation (post-repair ordering).
- **edge_id**: `edge_{sha256(from_chunk_id:to_chunk_id:edge_type)[:16]}` (e.g., `edge_a1b2c3d4e5f6a1b2`). Deterministic from edge endpoints + type. Prefix is `edge_` (not `edg_`). Enables stable edge references across re-ingests. Edges are also uniquely identified by `(from_chunk_id, to_chunk_id, edge_type)` tuple via UNIQUE constraint.
- **Qdrant point id**: `uuid5(NAMESPACE_CKB, chunk_id)` to produce a stable UUID from the chunk_id string. `NAMESPACE_CKB = UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")` — fixed code constant, never changes.

**Suffix convention**: `{x_id}_suffix` means the portion of the ID after the type prefix and underscore. Specifically:
- `source_id = src_a1b2c3d4e5f6` → `source_id_suffix = a1b2c3d4e5f6`
- `doc_id = doc_a1b2c3d4e5f6_001` → `doc_id_suffix = a1b2c3d4e5f6_001`

Examples with full chain:
- source_id: `src_a1b2c3d4e5f6`
- doc_id: `doc_a1b2c3d4e5f6_001` (source suffix + version)
- chunk_id: `chk_a1b2c3d4e5f6_001_0042` (doc suffix + chunk index)

### 3.4 Manifest schema

File: `ckb/{ckb_id}/manifest/manifest_{ingest_run_id}.json`

Required fields:

- `manifest_version` (string, e.g. `"1.0"`)
- `ckb_id`, `ingest_run_id`, `created_at` (ISO8601)
- `config_version` (string, e.g. `"phase1_v1"`)
- `resolved_config` (full ckb_config snapshot used for this run)
- `embedding.model_id`, `embedding.dim`
- `qdrant.collection_name` (e.g. `chunks_snowflake-arctic-embed2-568m_1024_v1`)
- `bm25.algorithm`, `bm25.index_path`, `bm25.docmap_path`
- `stats`: `total_sources`, `ok_count`, `degraded_count`, `failed_count`, `duplicate_count`, `total_chunks_indexed`, `total_chunks_skipped_dedup`, `total_chunks_skipped_boilerplate`

### 3.5 Chunk text storage

Chunk text is stored **inline** for chunks under `runtime.chunk_storage.inline_max_chars` (default 10,000 chars), using `text_raw` and `text_norm` TEXT columns in the chunk table. For larger chunks, use `text_raw_path` and `text_norm_path` file references. Reader logic: if `text_raw` is not null, use it; else read from `text_raw_path`.

---

## 4. Canonicalization, dedup, and versioning

### 4.1 URL canonicalization

- Strip tracking parameters (utm_*, fbclid, gclid, etc.)

- Normalize scheme/host casing

- Resolve redirects to url_final

- If HTML contains rel=canonical, store canonical_url

- Store domain for reporting and failure grouping

### 4.2 Content dedup (within a CKB)

Source identity semantics:

- `source_id` is unique per `(canonical_url, ckb_id)`. Not per ingest run.
- When a URL is re-submitted in a later ingest run: look up existing source by `canonical_url` within the same `ckb_id`. If found and `content_hash` matches, mark as duplicate (no new source row). If found and `content_hash` differs, reuse the same `source_id`, update its `ingest_run_id`, create a new doc version. If not found, create a new source row.
- `duplicate_of_source_id` refers to cross-URL dedup (different URLs, same content), not same-URL re-ingestion.

Content hash dedup:

- Compute content_hash over raw bytes (basic or rendered, whichever used)

- If identical hash already exists:

- mark new source as duplicate

- set duplicate_of_source_id

- do not re-index or re-embed

### 4.3 Content updates (same URL, changed content)

- Detect change via etag/last_modified and content_hash

- **Clarification**: If etag/last_modified changed but content_hash is identical: **no-op**. Log as "unchanged content" in metrics. Do not create a new version. content_hash is the authoritative change signal. HTTP headers are used only as an optimization to skip re-downloading when etag matches.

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

**Clarification**: SPA detection is **step 1 of the HTML rescue ladder** (§7.1), not a separate mechanism. The rendered fetch is triggered **once** when SPA heuristics fire or when basic fetch text is below TEXT_MIN. No double rendering occurs.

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

The rescue ladder proceeds as ordered steps. Stop when minimal viability passes. If time budget hit but viability passes, accept best output as DEGRADED.

1. basic fetch + Unstructured → check viability
2. basic fetch + trafilatura → check viability (only if step 1 failed viability)
3. If steps 1–2 produced text below TEXT_MIN OR SPA heuristics triggered (§6.2): rendered fetch (Playwright)
4. rendered fetch + Unstructured → check viability
5. rendered fetch + trafilatura → check viability (only if step 4 failed viability)

The rendered fetch is triggered **once**. No double rendering.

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

- element_type: title, heading, paragraph, list_item, table, table_row, code, figure_caption, image_caption, blockquote, footnote, equation

- text

- heading_path (array of strings)

- page (PDF) OR element_index (HTML)

- bbox (optional for PDF)

- source_anchor (min info for citations)

**Full JSON schema**:

```json
{
  "element_index": 0,
  "element_type": "paragraph",
  "text": "string, required",
  "heading_path": ["Section 1", "Subsection 1.1"],
  "page": null,
  "bbox": null,
  "source_anchor": {
    "url_final": "string",
    "title": "string or null",
    "heading_path": ["..."],
    "page": null,
    "element_index": 0,
    "start_offset": null,
    "end_offset": null,
    "figure_number": "string or null",
    "table_number": "string or null",
    "footnote_number": "string or null",
    "equation_number": "string or null",
    "start_page": null,
    "end_page": null
  }
}
```

**Extended source_anchor fields**: `figure_number`, `table_number`, `footnote_number`, `equation_number` are populated at parse time when the parser can extract them (e.g., from `<figcaption>` text, footnote markers, equation labels). `start_page`/`end_page` are populated for multi-page elements in PDFs. These fields flow into `chunk.metadata_json.citation_anchors` during chunking (§11.3).

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| element_index | int >= 0 | yes | Sequential within doc, 0-based |
| element_type | enum string | yes | title, heading, paragraph, list_item, table, table_row, code, figure_caption, image_caption, blockquote, footnote, equation |
| text | string | yes | Non-empty after normalization |
| heading_path | string[] | yes | Empty array if no heading context |
| page | int >= 1 or null | no | PDF only |
| bbox | [x0, y0, x1, y1] or null | no | PDF only, float coordinates |
| source_anchor | object | yes | Citation anchor (see sub-fields above) |

Persist:

- parsed/{doc_id}/elements.json

### 8.1.1 Parser element_type mapping

Parsers (Unstructured, trafilatura, PyMuPDF, GROBID) return their own type systems. Element types MUST be normalized to the spec's element_type enum before chunking. The parser (CP-03) passes raw types through; the chunker (CP-04) applies this mapping as its first step. Mapping table:

| Parser output type | Spec element_type | Detection method |
|---|---|---|
| Unstructured `Title` | `title` | Direct map |
| Unstructured `Header` | `heading` | Direct map |
| Unstructured `NarrativeText` | `paragraph` (default) | Direct map; see overrides below |
| Unstructured `ListItem` | `list_item` | Direct map |
| Unstructured `Table` | `table` | Direct map |
| Unstructured `TableChunk` | `table_row` | Direct map |
| Unstructured `CodeSnippet` | `code` | Direct map |
| Unstructured `FigureCaption` | `figure_caption` | Direct map |
| Unstructured `Image` | `image_caption` | Use `alt` text or OCR text as caption; skip if no text |
| Unstructured `Formula` | `equation` | Direct map |
| *(no native type)* | `blockquote` | HTML tag override (see below) |
| *(no native type)* | `footnote` | Structural override (see below) |

**Blockquote detection** (post-parse override): Unstructured maps `<blockquote>` content to `NarrativeText`. After initial parse, re-scan elements and reclassify as `blockquote` when:
- The source HTML tag is `<blockquote>`, `<q>`, or `<aside>` with pullquote/quote class
- Unstructured metadata `parent_id` or `tag` field (when available) indicates quote context
- Heuristic: text starts with opening quotation mark and is preceded/followed by attribution pattern ("— Author", "- Source")

**Footnote detection** (post-parse override): Unstructured maps footnote content to `NarrativeText`. After initial parse, reclassify as `footnote` when:
- The source HTML contains `<div class="footnotes">`, `<section role="doc-endnotes">`, or `<aside role="doc-footnote">`
- Element text starts with a superscript number/marker pattern (`^\[\d+\]` or `^\d+\.?\s`)
- Element is located in a footnote section (heuristic: after main content, before references, with sequential numeric markers)
- For PDFs: GROBID `<note>` elements or elements at page bottom with small font size (bbox heuristic)

**Figure_caption vs image_caption distinction**:
- `figure_caption`: Numbered caption with formal label. Detection: text matches pattern `^(Figure|Fig\.?|Diagram|Chart)\s+\d+` OR source HTML uses `<figure>` + `<figcaption>` tags
- `image_caption`: Informal or unnumbered caption for photos/illustrations. Detection: `<img>` with meaningful `alt` text (>10 chars) not inside `<figure>`, or caption text near `<img>` that does not match the numbered figure pattern

**Fallback**: If detection is ambiguous, default to the more general type (`paragraph` for blockquote/footnote ambiguity, `image_caption` for figure/image ambiguity). Conservative classification is preferred over misclassification.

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

Compute deterministic features:

- f_len: `min(text_norm_length / f_len_cap_chars, 1.0)` where f_len_cap_chars = 50000

- f_alpha: `min(alpha_ratio / 1.0, 1.0)` (already a ratio)

- f_boiler: `1.0 - boilerplate_paragraph_ratio`

- f_repeat: `1.0 - repeated_header_footer_ratio`

- f_struct: `min(distinct_element_types / f_struct_richness_cap, 1.0)` where f_struct_richness_cap = 20

- f_parse_conf: lookup from parser_confidence_map + rendered_bonus if rendered fetch used

Parser confidence map: grobid=0.95, unstructured=0.70, pymupdf=0.60, pdfplumber=0.55, trafilatura=0.50. rendered_bonus=0.10.

Scoring (weights sum to 1.0, all features normalized to [0, 1]):

quality_score = clamp01(

0.15*f_len +

0.20*f_alpha +

0.15*f_boiler +

0.15*f_repeat +

0.15*f_struct +

0.20*f_parse_conf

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

### 11.0 Element-type to chunk-type mapping

The chunker receives `DocumentElement` objects (§8.1) and produces chunks. The element_type and chunk_type enums are intentionally different: elements are parser output, chunks are retrieval units.

| element_type (§8.1) | chunk_type (§11.1) | Chunking behavior |
|---|---|---|
| `title` | *(not a chunk)* | Absorbed into `heading_path` for child elements |
| `heading` | *(not a chunk)* | Absorbed into `heading_path` for child elements |
| `paragraph` | `paragraph` | Standard chunking with sentence-boundary splitting |
| `list_item` | `list_item` | Grouped with list header; keep related items together |
| `table` | `table_caption` + `table_row` | Split into caption chunk + per-row chunks (§15) |
| `table_row` | `table_row` | One chunk per row with header mapping |
| `code` | `code` | Syntax-aware splitting at function/class boundaries |
| `figure_caption` | `figure_caption` | Atomic: do not split; attach figure_number anchor |
| `image_caption` | `image_caption` | Atomic: do not split |
| `blockquote` | `blockquote` | Keep quote + attribution together |
| `footnote` | `footnote` | Atomic: do not split; attach footnote_number anchor |
| `equation` | `equation` | Atomic: never split; allow oversized exception |
| *(pattern detection)* | `definition` | Detected by chunker: "X means", "X shall mean" patterns |
| *(pattern detection)* | `clause` | Detected by chunker: numbered legal clause patterns (a)(i)(A) |

**Definition detection** (pattern-based, chunker responsibility): The chunker scans `paragraph` elements for definition patterns and reclassifies matching chunks as `definition`. Detection patterns (applied to `text_norm`):
- `^\s*"([^"]+)"\s+(means|shall mean|is defined as|refers to)\b` — quoted term definition
- `^\s*([A-Z][A-Za-z\s]+)\s+(means|shall mean|is defined as|refers to)\b` — capitalized term definition
- `^\s*\(([a-z])\)\s+"([^"]+)"` — lettered definition lists (common in legal)

**Scope**: Definition detection applies to all `doc_type` values, not just `legal`. Definitions appear in technical docs ("API" means...), papers ("We define X as..."), and legal. The chunker checks every `paragraph` element; a match reclassifies the entire paragraph as a `definition` chunk.

**Clause detection** (pattern-based, chunker responsibility): The chunker scans `paragraph` elements for numbered legal clause patterns and reclassifies matching chunks as `clause`. Detection patterns (applied to `text_norm`):
- `^\s*\(\d+\)` — numbered clause: (1), (2), ...
- `^\s*\([a-z]\)` — lettered sub-clause: (a), (b), ...
- `^\s*\([ivxlc]+\)` — roman numeral sub-clause: (i), (ii), ...
- `^\s*\([A-Z]\)` — uppercase lettered sub-clause: (A), (B), ...
- `^\s*\d+\.\d+(\.\d+)*\s` — decimal numbering: 1.1, 1.1.1, ...
- `^\s*(Section|Article|Clause)\s+\d+` — named clause header

**Scope**: Clause detection applies only when `doc_type` is `legal`. For non-legal documents, numbered items that match clause patterns are kept as `paragraph` or `list_item` to avoid misclassification. Exception: if `doc_type` is `other` and ≥3 consecutive paragraphs match clause patterns, reclassify as `clause` (likely a legal-style document that wasn't detected by `doc_type` heuristics).

**Atomic chunks**: `figure_caption`, `image_caption`, `footnote`, and `equation` are treated as atomic units — they are never split across chunks. If an atomic element exceeds `max_tokens`, keep it whole and flag `oversized: true` in metadata. This is an acceptable exception because these elements are typically short.

### 11.0.1 Heading path tracking algorithm

The chunker maintains a `heading_path` stack that provides hierarchical context for every chunk. Algorithm:

1. Initialize `heading_path = []` (empty stack).
2. For each element in document order:
   - If `element_type` is `title`: set `heading_path = [element.text]` (reset stack, title is root).
   - If `element_type` is `heading`: infer heading level from the parser (e.g., `<h1>`=1, `<h2>`=2, ..., `<h6>`=6; `title` is treated as level 0). Pop the stack until `len(heading_path) < heading_level`, then push `element.text`. Example: seeing an `<h2>` when stack is `["Chapter 1", "Section 1.1", "Sub 1.1.1"]` pops to `["Chapter 1"]` then pushes to `["Chapter 1", "New Section"]`.
   - For all other element types: the current `heading_path` (snapshot as a list copy) is attached to the element and subsequently to all chunks produced from it.
3. `title` and `heading` elements are NOT emitted as chunks — they exist only to build `heading_path` context (see §11.0 mapping table).

**Heading level detection**: The parser metadata SHOULD include a `heading_level` field (1–6 for HTML headings). If not available, the chunker MUST infer level heuristically: `title` → level 0, first `heading` encountered → level 1, subsequent headings compared by font size or indentation if available, otherwise treated as same level (flat hierarchy). Conservative: when level is ambiguous, treat as same level as previous heading (push, don't pop).

### 11.1 Chunk units

- paragraph blocks

- list items

- table_caption (table title/notes)

- table_row (row-to-text)

- code blocks

- definition blocks

- clause blocks (numbered legal-like segments)

- figure_caption blocks (figure/diagram captions and labels)

- image_caption blocks (standalone image captions)

- blockquote blocks (quoted text, pull quotes, testimonials)

- footnote blocks (footnote/endnote text with reference tracking)

- equation blocks (mathematical formulas, cannot be split mid-expression)

### 11.2 Size enforcement

- Enforce after structure boundaries

- If too long:

- split at sentence boundaries (default for paragraph, blockquote)

- preserve clause numbering

- **code blocks**: split only at complete function/class boundaries when possible; preserve syntax integrity; flag split code chunks with `code_split: true` in metadata

- **equation blocks**: do NOT split multi-line equations; if single equation exceeds max_tokens, keep whole and flag with `oversized: true` in metadata (rare, acceptable exception)

- **legal clauses**: prefer keeping single-sentence clauses whole even if they exceed target_tokens (up to max_tokens limit); legal clause integrity > strict token limits

- **table_row**: each row is already a chunk; if single row text exceeds max_tokens, truncate with ellipsis and flag `truncated: true`

- Keep minimal overlap only when needed for coherence; do not intentionally duplicate content.

**Overlap policy (`overlap_policy: "minimal"`)**: operates as a single-pass mechanism with post-hoc repair:

1. **First pass (Chunker §11)**: Chunk without overlap. Set `overlap_tokens: 0` for all boundaries.
2. **Validator pass (§12)**: Run chunk integrity checks. When a repair merges or re-splits chunks, the validator may insert overlap at the new boundary (up to `overlap_tokens` from config) **only** when:
   - A sentence was split across chunks and the repair cannot cleanly re-split at a better boundary.
   - A list header was separated from its items and merging would exceed `max_tokens`.
3. The validator does **not** trigger a full re-chunk. It performs local repairs (merge/split adjacent chunks) with optional overlap insertion at repaired boundaries.

The `overlap_policy: "minimal"` setting means: "do not add overlap by default; only add it as a repair action." This is the only supported mode in Phase 1.

### 11.3 Citation anchors

Each chunk must have enough anchors to cite:

- url_final + title

- heading_path

- page number (PDF) or element index range (HTML)

- **figure_number** (e.g., "Figure 3", "Fig. 2.1") for figure_caption chunks

- **table_number** (e.g., "Table 4", "Table A.2") for table_caption chunks

- **footnote_number** (e.g., "23", "iv") for footnote chunks

- **equation_number** (e.g., "Equation 5", "Eq. 3.2") for equation chunks if numbered

- **start_page** and **end_page** for elements spanning multiple pages (rare; store only when start_page ≠ end_page)

- offsets when feasible

- store a short citation snippet (e.g., first 200 chars of text_raw)

These extended anchors are stored in `chunk.metadata_json` under `citation_anchors` object. For chunk types without special numbering (paragraph, list_item, code, definition, clause, blockquote), only the standard anchors (url, title, heading_path, page, offsets) are needed.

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

- Figure/Image caption integrity:

- figure_caption or image_caption must stay with its figure reference if on same page

- caption must not be orphaned from its associated visual element

- Footnote integrity:

- footnote chunk must retain reference number/marker

- if footnote text is split across chunks (rare), merge into single footnote chunk

- Code block integrity:

- code chunks must respect syntax boundaries (complete functions, classes, or logical blocks)

- unmatched braces/brackets/parentheses indicates incomplete code block → merge with adjacent code chunk

- Equation integrity:

- equation chunks must not split multi-line expressions

- LaTeX delimiters ($$, \begin{equation}, etc.) must be balanced

- if equation is split, merge into single chunk (and flag as oversized if > max_tokens)

- Blockquote integrity:

- blockquote attribution (author, source) must stay with quote text

- opening/closing quote markers must be balanced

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

- During indexing, copy `doc.quality_score` and `doc.quality_tier` into `chunk.metadata_json` as `doc_quality_score` and `doc_quality_tier`. Also store `token_estimate`. This denormalization eliminates the chunk→doc join during Phase 2 reranking.

- token_estimate computation: `token_estimate = len(text_norm) // chars_per_token`, where `chars_per_token` is from `runtime.token_estimation.chars_per_token` (default 4). Uses `text_norm` length because text_norm is the field used for embedding, BM25, and reranking.

### 16.2 Qdrant local (single collection, payload filtering)

Collection name pattern:

- chunks_{embedding_model_id}_{dim}_v{n}

Point:

- id = uuid5(NAMESPACE_CKB, chunk_id)   # stable UUID derived from chunk_id

- vector = embedding

- payload includes:

- chunk_id

- ckb_id

- doc_id

- source_id

- doc_version

- chunk_index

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

Extend "graph build" to extract + store explicit edges:

HTML/wiki/markdown hyperlinks
legal section refs (Section/Article/§ patterns)
DOI/arXiv refs (pattern-based)
Set:

- suggested=false

- confidence=1.0

- provenance="structure"

- edge_type="references" (not adjacent/parent)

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

Provenance: `spacy_matcher`, `grobid`, or `lexnlp` (depending on source).

confidence:

- high (e.g., 0.9 to 1.0) when directly extracted

If target cannot be resolved to a chunk, store to_external_ref.

**Edge dedup rule**: Unique constraint on `(from_chunk_id, to_chunk_id, edge_type)`. If both structure (§17.1) and explicit extraction (§17.2) produce the same edge, keep the one with higher confidence. If equal, keep the structure-provenance edge.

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

**Failure taxonomy** — categories for `source.error_reason` and `metrics_source.failure_reason`:

| Category | Description |
|----------|-------------|
| `fetch_timeout` | Fetch exceeded timeout |
| `fetch_http_error` | Non-2xx HTTP status |
| `fetch_connection_error` | DNS/TCP/TLS failure |
| `fetch_too_large` | Response exceeds MAX_DOWNLOAD_MB |
| `fetch_blocked_scheme` | Unsafe URL scheme (file://, etc.) |
| `render_timeout` | Playwright rendering exceeded timeout |
| `render_crash` | Playwright process error |
| `parse_timeout` | Parse exceeded budget |
| `parse_error` | Parser threw unrecoverable exception |
| `viability_failed` | Text below VIABLE_MIN_CHARS or ALPHA_MIN_RATIO after full rescue ladder |
| `ocr_timeout` | OCR exceeded budget |
| `ocr_error` | Tesseract process error |
| `embed_error` | Ollama embedding call failed |
| `qdrant_error` | Qdrant upsert failed |
| `budget_exhausted` | Per-source total budget exceeded |
| `unknown` | Uncategorized exception |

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

## 23. Config constants

All config constants referenced in this spec are defined in `ckb_config.yaml` under
`ckb_config_yaml_defaults.runtime`. Key references:

- TEXT_MIN → `runtime.spa_detection.text_min` (200)
- VIABLE_MIN_CHARS → `runtime.viability.viable_min_chars` (1000)
- ALPHA_MIN_RATIO → `runtime.viability.alpha_min_ratio` (0.50)
- OK_THRESHOLD → `runtime.quality.ok_threshold` (0.55)
- Per-source time budgets → `runtime.budgets.*`
- Concurrency limits → `runtime.concurrency.*`
- Max chunk size targets → `runtime.chunking.*`
- SimHash Hamming threshold → `runtime.dedup.hamming_threshold` (3)
- BOILER_MIN_DOCS → `runtime.boilerplate.min_docs_floor` (5)
- Max suggested edges → `runtime.graph.suggested_caps.*`
- embedding_model_id, dim → `runtime.embedding.*`
- MIN_CHUNKS → `runtime.readiness.min_chunks` (1)

See ckb_config.yaml for the full resolved config with all defaults.