# spec_patch_round3.md

Patch for PHASE1_CKB_BUILD_SPEC.md and PHASE2_RAG_BUILD_SPEC.md. Resolves remaining interface-level mismatches found in third-round spec vetting after spec_patch_round2.md was applied. No config file changes.

---

## PATCH R3-1: Canonical Qdrant payload field list (C1, G1, G7 — §16.2 vs Phase 2 shared artifacts)

### Problem

Phase 1 §16.2 lists 15 payload fields. Phase 2 "Shared artifacts" (line 20) lists 14 different fields. They disagree:
- **Missing from Phase 1 that Phase 2 expects**: `chunk_id`, `chunk_index`, `boilerplate_flag`, `duplicate_of`.
- **In Phase 1 but absent from Phase 2's list**: `source_id`, `doc_version`, `url_final`, `title`, `chunk_type`.

### Analysis

- `chunk_id`: MUST be added to Phase 1 payload. After the uuid5 point ID change (R2-1), chunk_id is no longer the point ID and must be in the payload for reverse lookup.
- `chunk_index`: MUST be added to Phase 1 payload. Phase 2 Step 4 warm-start uses chunk_index proximity for candidate selection.
- `boilerplate_flag` and `duplicate_of`: Should NOT be in the Qdrant payload. Phase 1 §13.3 (Option A) skips embedding duplicate chunks and §14.2 excludes boilerplate chunks from embedding and BM25 indexing. These chunks are never upserted to Qdrant, so these fields would always be false/null. Remove from Phase 2's expected list.
- `source_id`, `doc_version`, `url_final`, `title`, `chunk_type`: Useful for Phase 2 (citation display, version filtering, tracing). Keep in both lists.

### Resolution

**Update Phase 1 §16.2** payload list to the canonical set (add `chunk_id` and `chunk_index`):

```
- payload includes:
  - chunk_id
  - ckb_id
  - doc_id
  - source_id
  - doc_version
  - chunk_index
  - active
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
```

**Update Phase 2 "Shared artifacts"** Qdrant payload line to match:

Replace:
```
  - `ckb_id, doc_id, chunk_id, doc_type, language, published_at, quality_tier, quality_score, active, boilerplate_flag, duplicate_of, heading_path, page, chunk_index`
```

With:
```
  - `chunk_id, ckb_id, doc_id, source_id, doc_version, chunk_index, active, url_final, title, doc_type, language, published_at, heading_path, chunk_type, page, quality_tier, quality_score`
```

**Note on exclusions**: Phase 2 Step 4 exclusions (`exclude_boilerplate`, `exclude_duplicates`) are already satisfied at index time — these chunks never enter Qdrant or BM25. The exclusion config serves as a documentation-level safety assertion, not a runtime filter.

---

## PATCH R3-2: Define rerank_text (C3, G2 — Phase 2 references undefined field)

### Problem

Phase 2 Step 5 says "fetch `rerank_text`" and shared artifacts line 17 says "chunk text, rerank_text, chunk metadata". Phase 1 never defines or stores a `rerank_text` field — only `text_raw` and `text_norm`.

### Analysis

The cross-encoder reranker needs a text input to score against the query. `text_norm` (Unicode NFKC, whitespace-normalized, headers/footers removed) is the appropriate input — it's clean text without display formatting artifacts. Creating a separate stored field adds complexity with no benefit.

### Resolution

`rerank_text` is **not a stored field**. It is `text_norm` read at query time by Phase 2 Step 5.

**Update Phase 2 shared artifacts** line 17. Replace:

```
- Chunk store (SQLite or equivalent): chunk text, rerank_text, chunk metadata, doc metadata, token estimates.
```

With:

```
- Chunk store (SQLite or equivalent): chunk text (text_raw for display, text_norm for retrieval and reranking), chunk metadata, doc metadata, token estimates.
```

**Update Phase 2 Step 5** inputs (line 380). Replace:

```
- Chunk store (fetch `rerank_text`)
```

With:

```
- Chunk store (fetch `text_norm` as reranker input)
```

No Phase 1 changes needed.

---

## PATCH R3-3: Chunk table DDL clarification (C4, G5 — §3.2 vs §3.5 column ambiguity)

### Problem

§3.2 lists `text_raw_path (or inline)` and `text_norm_path (or inline)` — 2 columns with ambiguous annotation. §3.5 says "using `text_raw` and `text_norm` TEXT columns" for inline storage and `text_raw_path`/`text_norm_path` for file references. This implies 4 columns but §3.2 only shows 2.

### Resolution

Update §3.2 chunk table to list 4 explicit columns. Replace:

```
- text_raw_path (or inline)
- text_norm_path (or inline)
```

With:

```
- text_raw (TEXT, nullable)          # inline text for chunks under inline_max_chars
- text_norm (TEXT, nullable)         # inline normalized text
- text_raw_path (TEXT, nullable)     # file path for large chunks (exclusive with text_raw)
- text_norm_path (TEXT, nullable)    # file path for large chunks (exclusive with text_norm)
```

Invariant: for each chunk, exactly one of (`text_raw`, `text_raw_path`) is non-null, and exactly one of (`text_norm`, `text_norm_path`) is non-null. Reader logic (§3.5) is unchanged: if `text_raw` is not null, use it; else read from `text_raw_path`.

---

## PATCH R3-4: NAMESPACE_CKB UUID value in spec (C2, G4 — value only in patch doc)

### Problem

§3.3 says `uuid5(NAMESPACE_CKB, chunk_id)` but the actual UUID constant value is only defined in `spec_patch_round2.md`, not in the spec itself. An implementor must read the patch doc to find it.

### Resolution

Add to §3.3 immediately after the Qdrant point id line:

```
  NAMESPACE_CKB = UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890"). Fixed code constant, never changes.
```

---

## PATCH R3-5: token_estimate computation in Phase 1 (G3, R5 — formula unspecified)

### Problem

R2-4 added `token_estimate` to chunk.metadata_json and §16.1 says to store it during indexing, but Phase 1 never specifies the computation formula or which text field to measure.

### Resolution

Add to §16.1 after the denormalization paragraph:

```
token_estimate computation: `token_estimate = len(text_norm) // chars_per_token`, where `chars_per_token` is from `runtime.token_estimation.chars_per_token` (default 4). Uses `text_norm` length because text_norm is the field used for embedding, BM25, and reranking — the token estimate should reflect the same text that consumers will process.
```

---

## PATCH R3-6: MIN_CHUNKS in §23 config references (C5, G6)

### Problem

§22 references `MIN_CHUNKS` for CKB readiness. ckb_config.yaml has `runtime.readiness.min_chunks: 1`. But §23 config constants section doesn't list it.

### Resolution

Add to §23 after the `embedding_model_id, dim` line:

```
- MIN_CHUNKS → `runtime.readiness.min_chunks` (1)
```

---

## PATCH R3-7: Warm-start empty guard (R7 — division by zero)

### Problem

Step 4 warm-start says "retrieve the top `n_warm / len(boost_doc_ids)` chunks per doc". On the first turn (or when no previous citations exist), `boost_doc_ids` is empty, causing division by zero.

### Resolution

Add to the beginning of the Step 4 warm-start paragraph:

```
If `boost_doc_ids` is empty (first turn or no previous citations), skip warm-start entirely — set `warm_candidates_added: 0` in trace and proceed to union.
```

---

## Summary of changes by file

### PHASE1_CKB_BUILD_SPEC.md
- §3.2: Expand chunk table text columns from 2 to 4 explicit nullable columns (R3-3)
- §3.3: Add NAMESPACE_CKB UUID value (R3-4)
- §16.1: Add token_estimate computation formula (R3-5)
- §16.2: Add `chunk_id` and `chunk_index` to Qdrant payload list (R3-1)
- §23: Add MIN_CHUNKS config reference (R3-6)

### PHASE2_RAG_BUILD_SPEC.md
- Shared artifacts line 17: Replace "rerank_text" with "text_norm for reranking" (R3-2)
- Shared artifacts line 20: Update Qdrant payload to canonical list, remove boilerplate_flag/duplicate_of (R3-1)
- Step 4: Add warm-start empty guard (R3-7)
- Step 5: Replace "fetch rerank_text" with "fetch text_norm" (R3-2)

### Config files
- No changes needed.

### Cascading impact check

| Patch | Could break | Checked |
|-------|------------|---------|
| R3-1 (payload) | Phase 2 exclusion logic assumes boilerplate_flag in Qdrant | Safe: exclusion is satisfied at index time (§13.3, §14.2). Exclusion config is documentation-level. |
| R3-1 (payload) | Phase 2 warm-start uses chunk_index from payload | Safe: chunk_index is now in payload. |
| R3-2 (rerank_text) | Step 5 reranker expects a different text field | Safe: text_norm is the clean normalized text, appropriate for cross-encoder input. |
| R3-3 (DDL) | §3.5 reader logic | Safe: §3.5 reader logic unchanged, just clarifying what was implicit. |
| R3-4 (namespace) | uuid5 generation | Safe: additive — just documenting the constant value. |
| R3-5 (token_estimate) | Phase 2 Step 6 token estimation | Safe: both use same formula (len/4 on text_norm). Phase 2 Step 6 says "compute on the fly" as fallback, consistent. |
| R3-6 (MIN_CHUNKS) | §22 readiness check | Safe: additive reference to existing config key. |
| R3-7 (warm guard) | Step 4 trace schema | Safe: warm_candidates_added=0 is already a valid trace value. |
