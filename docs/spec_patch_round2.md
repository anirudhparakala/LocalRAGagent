# spec_patch_round2.md

Patch for PHASE1_CKB_BUILD_SPEC.md, PHASE2_RAG_BUILD_SPEC.md, and ckb_config.yaml. Resolves remaining gaps found in second-round spec vetting after spec_patch_phase1.md and spec_patch_phase2.md were applied. No existing sections are modified.

---

## PATCH R2-1: Qdrant point ID resolution (G1, G2, C2 — §3.3 vs §16.2 conflict)

### Problem

§3.3 says Qdrant point id = `uuid5(NAMESPACE_CKB, chunk_id)`.
§16.2 says `id = chunk_id` (string).
These are incompatible. Qdrant requires UUID or unsigned int for point IDs; raw chunk_id strings are not valid.

### Resolution

Use `uuid5(NAMESPACE_CKB, chunk_id)` as defined in §3.3. This is the canonical format.

Define: `NAMESPACE_CKB = UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")` (fixed constant, never changes).

Update §16.2 to replace `id = chunk_id` with:

```
Point:
  id = uuid5(NAMESPACE_CKB, chunk_id)   # stable UUID derived from chunk_id
```

The chunk_id string is still stored in the Qdrant payload for reverse lookup.

---

## PATCH R2-2: ID suffix definitions (G3 — §3.3 uses undefined "suffix" terms)

### Problem

§3.3 defines `doc_{source_id_suffix}_{version:03d}` and `chk_{doc_id_suffix}_{chunk_index:04d}` but never defines what "suffix" means.

### Resolution

Add to §3.3 after the ID list:

**Suffix convention**: `{x_id}_suffix` means the portion of the ID after the type prefix and underscore. Specifically:
- `source_id = src_a1b2c3d4e5f6` → `source_id_suffix = a1b2c3d4e5f6`
- `doc_id = doc_a1b2c3d4e5f6_001` → `doc_id_suffix = a1b2c3d4e5f6_001`

Examples with full chain:
- source_id: `src_a1b2c3d4e5f6`
- doc_id: `doc_a1b2c3d4e5f6_001` (source suffix + version)
- chunk_id: `chk_a1b2c3d4e5f6_001_0042` (doc suffix + chunk index)

---

## PATCH R2-3: Overlap policy clarification (G4, C3 — chunking overlap_policy undefined interaction)

### Problem

ckb_config.yaml says `overlap_policy: "minimal"` with comment "use overlap only when validator signals boundary loss". But the spec doesn't define how the validator signals back to the chunker. Is this a two-pass mechanism?

### Resolution

Clarification for §11.2 and §12:

The overlap policy operates as a **single-pass mechanism with post-hoc repair**:

1. **First pass (Chunker §11)**: Chunk without overlap. Set `overlap_tokens: 0` for all boundaries.
2. **Validator pass (§12)**: Run chunk integrity checks. When a repair merges or re-splits chunks, the validator may insert overlap at the new boundary (up to `overlap_tokens` from config) **only** when:
   - A sentence was split across chunks and the repair cannot cleanly re-split at a better boundary.
   - A list header was separated from its items and merging would exceed `max_tokens`.
3. The validator does **not** trigger a full re-chunk. It performs local repairs (merge/split adjacent chunks) with optional overlap insertion at repaired boundaries.

The `overlap_policy: "minimal"` setting means: "do not add overlap by default; only add it as a repair action." This is the only supported mode in Phase 1.

---

## PATCH R2-4: quality_score denormalization into chunk metadata (G6, C6, R3)

### Problem

`quality_score` is per-doc (§9.2, doc table), but the Phase 2 heuristic reranker formula uses it per-chunk. This requires a chunk→doc join during reranking (75-100 candidates). Additionally, quality_score is already in the Qdrant payload (§16.2) but not in chunk.metadata_json.

### Resolution

Add to §16.1 (Embeddings) and §3.2 (chunk table):

During Phase 1 indexing, copy `doc.quality_score` and `doc.quality_tier` into `chunk.metadata_json` as `doc_quality_score` and `doc_quality_tier`. This denormalization:
- Eliminates the chunk→doc join during Phase 2 reranking.
- Is already consistent with the Qdrant payload (which already carries quality_score).
- Is updated when a new doc version is created (old chunks become inactive, new chunks get the new score).

Add to chunk.metadata_json schema:

```json
{
  "doc_quality_score": 0.72,
  "doc_quality_tier": "ok",
  "token_estimate": 128
}
```

The `token_estimate` field (from PATCH 11 in spec_patch_phase2.md) is also stored here.

---

## PATCH R2-5: Phase 2 service availability and error handling (G7, R4)

### Problem

Phase 1 defines graceful degradation for optional services (GROBID, Playwright, LexNLP). Phase 2 has no equivalent — if Ollama is down, Qdrant is unreachable, or the cross-encoder fails, behavior is undefined.

### Resolution

Add to PHASE2_RAG_BUILD_SPEC.md as a new section after "Global invariants":

### Service availability checks (Phase 2)

At session start (Step 1) and lazily at first use, check availability of required services:

| Service | Check | Fallback |
|---------|-------|----------|
| Qdrant | Health endpoint or first query | Return error: "Vector index unavailable. Cannot proceed." |
| BM25 index | File existence + load test | Degrade to dense-only retrieval. Log `bm25_available: false`. Set `retriever_config.bm25_enabled: false` in plan. |
| Ollama (generation) | Model availability check via `/api/tags` | Return error: "Generation model unavailable. Cannot proceed." |
| Ollama (embeddings) | Only needed if dense retrieval is used | If Qdrant is up but embeddings fail, return error for this query. |
| Cross-encoder reranker | Model load test | Fall back to heuristic reranker. Log `reranker_model: "heuristic_fallback"` in RerankTrace. |

**Hard failures** (no fallback): Qdrant unavailable, Ollama generation model unavailable. These return an error message to the user without attempting retrieval or generation.

**Soft failures** (fallback available): BM25 index missing (dense-only), cross-encoder unavailable (heuristic reranker). These degrade gracefully and log the degradation.

---

## PATCH R2-6: §23 cleanup (G5, C1 — stale placeholder section)

### Problem

§23 "Config constants (placeholders to define)" lists TEXT_MIN, VIABLE_MIN_CHARS, etc. as placeholders, but all values are now defined in ckb_config.yaml and referenced concretely throughout the spec. The section is misleading.

### Resolution

Replace §23 content with:

```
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

See ckb_config.yaml for the full resolved config with all defaults.
```

---

## Summary of changes by file

### PHASE1_CKB_BUILD_SPEC.md
- §3.3: Add suffix convention definition (R2-2)
- §11.2/§12: Add overlap policy clarification (R2-3)
- §16.2: Fix Qdrant point ID to use uuid5 (R2-1)
- §3.2 / chunk table: Add metadata_json denormalized fields (R2-4)
- §23: Replace placeholders with config references (R2-6)

### PHASE2_RAG_BUILD_SPEC.md
- Add service availability section after "Global invariants" (R2-5)

### ckb_config.yaml
- No changes needed (NAMESPACE_CKB is a code constant, not config)

### rag_config.yaml
- No changes needed
