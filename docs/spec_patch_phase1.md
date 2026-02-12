# spec_patch_phase1.md

Patch for PHASE1_CKB_BUILD_SPEC.md and ckb_config.yaml. Adds only missing definitions required to begin implementation. No existing sections are modified.

---

## PATCH 1: ID generation schemes (missing from spec entirely)

### P1.1 ckb_id

Format: `ckb_{uuid4_hex8}` (e.g., `ckb_a1b2c3d4`)

Generated at CKB creation time. Immutable.

### P1.2 ingest_run_id

Format: `run_{uuid4_hex8}`

Generated at ingest start.

### P1.3 source_id

Format: `src_{sha256(canonical_url)[:12]}`

Deterministic from canonical URL. If canonical_url is not yet known (pre-fetch), use `sha256(url_original)[:12]`. On redirect resolution, if canonical differs, create a new source_id and mark the old one as a redirect alias.

### P1.4 doc_id

Format: `doc_{source_id_suffix}_{version:03d}` (e.g., `doc_a1b2c3d4e5f6_001`)

Deterministic from source + version. Version starts at 1, increments on content change.

### P1.5 chunk_id

Format: `chk_{doc_id_suffix}_{chunk_index:04d}` (e.g., `chk_a1b2c3d4e5f6_001_0001`)

Deterministic from doc_id + chunk_index. chunk_index is 0-based, assigned after chunk integrity validation (post-repair ordering).

### P1.6 edge_id

Format: `edg_{uuid4_hex8}`

Non-deterministic; edges are identified by (from_chunk_id, to_chunk_id, edge_type) for dedup.

### P1.7 Qdrant point id

Qdrant requires UUID or unsigned int. Use: `uuid5(NAMESPACE_CKB, chunk_id)` to produce a stable UUID from the chunk_id string.

---

## PATCH 2: DocumentElement JSON schema (spec $8.1 lists fields narratively)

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
    "end_offset": null
  }
}
```

Field types and constraints:

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| element_index | int >= 0 | yes | Sequential within doc, 0-based |
| element_type | enum string | yes | title, heading, paragraph, list_item, table, table_row, code |
| text | string | yes | Non-empty after normalization |
| heading_path | string[] | yes | Empty array if no heading context |
| page | int >= 1 or null | no | PDF only |
| bbox | [x0, y0, x1, y1] or null | no | PDF only, float coordinates |
| source_anchor | object | yes | Citation anchor (see sub-fields above) |

---

## PATCH 3: Quality score weights and OK_THRESHOLD (spec $9.2 has placeholders)

Add to `ckb_config.yaml` under `ckb_config_yaml_defaults.runtime`:

```yaml
quality:
  ok_threshold: 0.55
  weights:
    w_len: 0.15
    w_alpha: 0.20
    w_boiler: 0.15
    w_repeat: 0.15
    w_struct: 0.15
    w_parse: 0.20
  feature_normalization:
    f_len_cap_chars: 50000
    f_alpha_floor: 0.30
    f_struct_richness_cap: 20
  parser_confidence_map:
    grobid: 0.95
    unstructured: 0.70
    trafilatura: 0.50
    pymupdf: 0.60
    pdfplumber: 0.55
    rendered_bonus: 0.10
```

Weights sum to 1.0. All features are normalized to [0, 1] before weighting.

Feature normalization rules:
- `f_len`: `min(text_norm_length / f_len_cap_chars, 1.0)`
- `f_alpha`: `min(alpha_ratio / 1.0, 1.0)` (already a ratio)
- `f_boiler`: `1.0 - boilerplate_paragraph_ratio`
- `f_repeat`: `1.0 - repeated_header_footer_ratio`
- `f_struct`: `min(distinct_element_types / f_struct_richness_cap, 1.0)`
- `f_parse`: lookup from `parser_confidence_map` + `rendered_bonus` if rendered fetch used

---

## PATCH 4: Missing config constants (spec $23 placeholders)

Add to `ckb_config.yaml` under `ckb_config_yaml_defaults.runtime`:

```yaml
spa_detection:
  text_min: 200

readiness:
  min_chunks: 1

embedding:
  model_id: "nomic-embed-text"
  dim: 768

bm25:
  algorithm: "okapi_bm25"
  library: "rank_bm25"
  k1: 1.5
  b: 0.75

spacy:
  model: "en_core_web_sm"
```

### Constant definitions

| Constant | Value | Location | Purpose |
|----------|-------|----------|---------|
| TEXT_MIN | 200 chars | spa_detection.text_min | SPA/empty-shell trigger ($6.2) |
| VIABLE_MIN_CHARS | 1000 chars | viability.viable_min_chars | Already in config |
| ALPHA_MIN_RATIO | 0.50 | viability.alpha_min_ratio | Already in config |
| OK_THRESHOLD | 0.55 | quality.ok_threshold | Quality tier boundary ($9.2) |
| MIN_CHUNKS | 1 | readiness.min_chunks | CKB ready gate ($22) |

---

## PATCH 5: Manifest schema (spec $3.1 path only, no content spec)

File: `ckb/{ckb_id}/manifest/manifest_{ingest_run_id}.json`

```json
{
  "manifest_version": "1.0",
  "ckb_id": "string",
  "ingest_run_id": "string",
  "created_at": "ISO8601",
  "config_version": "phase1_v1",
  "resolved_config": { "...full ckb_config snapshot..." },
  "embedding": {
    "model_id": "nomic-embed-text",
    "dim": 768
  },
  "qdrant": {
    "collection_name": "chunks_nomic-embed-text_768_v1"
  },
  "bm25": {
    "algorithm": "okapi_bm25",
    "index_path": "indexes/bm25/bm25_index.bin",
    "docmap_path": "indexes/bm25/bm25_docmap.json"
  },
  "stats": {
    "total_sources": 0,
    "ok_count": 0,
    "degraded_count": 0,
    "failed_count": 0,
    "duplicate_count": 0,
    "total_chunks_indexed": 0,
    "total_chunks_skipped_dedup": 0,
    "total_chunks_skipped_boilerplate": 0
  }
}
```

---

## PATCH 6: Failure taxonomy (spec $18.1 references "taxonomy" but none defined)

Categories for `source.error_reason` and `metrics_source.failure_reason`:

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

---

## PATCH 7: Source identity semantics (consistency issue C1)

Clarification for spec $3.2 / $5.1:

- `source_id` is unique per (canonical_url, ckb_id). Not per ingest run.
- When a URL is re-submitted in a later ingest run:
  - Look up existing source by canonical_url within the same ckb_id.
  - If found and content_hash matches: mark as duplicate in the new ingest run (no new source row).
  - If found and content_hash differs: reuse the same source_id, update its ingest_run_id to the new run, create a new doc version.
  - If not found: create a new source row.
- `duplicate_of_source_id` refers to cross-URL dedup (different URLs, same content), not same-URL re-ingestion.

---

## PATCH 8: Rescue ladder vs SPA detection overlap (consistency issue C3)

Clarification for spec $6.2 and $7.1:

- SPA detection ($6.2) is **step 1 of the HTML rescue ladder**, not a separate mechanism.
- The rescue ladder ($7.1) proceeds as:
  1. basic fetch + Unstructured -> check viability
  2. basic fetch + trafilatura -> check viability (only if step 1 failed viability)
  3. If steps 1-2 produced text below TEXT_MIN OR SPA heuristics triggered: rendered fetch (Playwright)
  4. rendered fetch + Unstructured -> check viability
  5. rendered fetch + trafilatura -> check viability (only if step 4 failed viability)
- The rendered fetch is triggered **once**. No double rendering.

---

## PATCH 9: Content update vs dedup edge case (consistency issue C2)

Clarification for spec $4.2 and $4.3:

- If etag/last_modified changed but content_hash is identical: **no-op**. Log as "unchanged content" in metrics. Do not create a new version.
- content_hash is the authoritative change signal. HTTP headers are used only as an optimization to skip re-downloading when etag matches.

---

## PATCH 10: Graph edge dedup between structure and explicit (consistency issue C8)

Clarification for spec $17.1 and $17.2:

- Structure edges ($17.1): adjacent, parent. These use `edge_type=adjacent` or `edge_type=parent`.
- Hyperlinks/DOI/section refs extracted in $17.1 use `edge_type=references` (not adjacent/parent). Provenance = `structure`.
- Explicit edges ($17.2) from spaCy/GROBID/LexNLP also use `edge_type=references/defines/cites`. Provenance = `spacy_matcher/grobid/lexnlp`.
- Dedup rule: unique constraint on `(from_chunk_id, to_chunk_id, edge_type)`. If both structure and spaCy extract the same reference, keep the one with higher confidence. If equal, keep the structure-provenance edge.

---

## PATCH 11: Optional library availability (risks R1, R2, R8)

### GROBID

- GROBID is **optional**. If the GROBID service is not reachable at ingest time, skip the GROBID step entirely.
- Log `grobid_available: false` in metrics. Paper-type docs proceed through the standard PDF rescue ladder without GROBID.
- Config addition: `grobid.endpoint: "http://localhost:8070"` and `grobid.enabled: true` (can be set to false).

### Playwright

- If Playwright is not installed or browsers are not available, skip rendered fetch steps.
- Log `playwright_available: false`. SPA pages will be indexed as DEGRADED from basic fetch alone (if viable).

### LexNLP

- If LexNLP fails to import, skip legal citation extraction.
- Log `lexnlp_available: false`. Legal docs still proceed; they just lack legal-specific edges.

Add to `ckb_config.yaml` under `ckb_config_yaml_defaults.runtime`:

```yaml
optional_services:
  grobid:
    enabled: true
    endpoint: "http://localhost:8070"
    timeout_s: 30
  playwright:
    enabled: true
  lexnlp:
    enabled: true
```

---

## PATCH 12: Chunk text storage decision (spec $3.2 says "text_raw_path (or inline)")

Decision: **inline for chunks under 10,000 chars; file path for larger chunks.**

- Add columns `text_raw` (TEXT, nullable) and `text_norm` (TEXT, nullable) to the chunk table.
- `text_raw_path` and `text_norm_path` remain for oversized chunks (rare).
- Reader logic: if `text_raw` is not null, use it; else read from `text_raw_path`.

---

## Summary of config additions to ckb_config.yaml

All patches above require these new keys under `ckb_config_yaml_defaults.runtime`:

```yaml
spa_detection:
  text_min: 200

quality:
  ok_threshold: 0.55
  weights:
    w_len: 0.15
    w_alpha: 0.20
    w_boiler: 0.15
    w_repeat: 0.15
    w_struct: 0.15
    w_parse: 0.20
  feature_normalization:
    f_len_cap_chars: 50000
    f_alpha_floor: 0.30
    f_struct_richness_cap: 20
  parser_confidence_map:
    grobid: 0.95
    unstructured: 0.70
    trafilatura: 0.50
    pymupdf: 0.60
    pdfplumber: 0.55
    rendered_bonus: 0.10

readiness:
  min_chunks: 1

embedding:
  model_id: "nomic-embed-text"
  dim: 768

bm25:
  algorithm: "okapi_bm25"
  library: "rank_bm25"
  k1: 1.5
  b: 0.75

spacy:
  model: "en_core_web_sm"

optional_services:
  grobid:
    enabled: true
    endpoint: "http://localhost:8070"
    timeout_s: 30
  playwright:
    enabled: true
  lexnlp:
    enabled: true

chunk_storage:
  inline_max_chars: 10000
```
