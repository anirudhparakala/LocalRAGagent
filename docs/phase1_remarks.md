# Phase 1 Remarks — Post-CP-14 Audit

Audit performed at CP-14 state after all spec patches applied
(CB-01, CB-02, CP-FR1, CP-FR2, CQ-01–CQ-04, P1Q-01–P1Q-04, PQ-01–PQ-03).

---

## Overall Verdict

Phase 1 is production-ready. All correctness bugs resolved. The pipeline handles
real, diverse documents reliably within the stated constraints (local, offline,
single machine). Safe to proceed to CP-15 (Phase 2 query pipeline).

---

## What Was Fixed (All Verified in Code)

| Patch | Fix | File |
|-------|-----|------|
| CB-01-A | `Footer` no longer mapped to `footnote` chunk type | `chunker.py` |
| CB-01-B | `deepcopy` in `_do_merge` (was shallow copy) | `chunker.py` |
| CB-01-C | `None` guard for `elem.text` before `.strip()` | `normalize.py` |
| CB-01-D | `non_empty_lines` denominator in viability boilerplate check | `quality.py` |
| CB-01-E | SPA Rule (b): `script_count > 10 and text_length < text_min * 3` (was dead code) | `spa_detect.py` |
| CB-01-F | `unicodedata` import moved to module level | `chunker.py` |
| CB-01-G | `try/finally conn.close()` in `run_ingest()` | `orchestrator.py` |
| CB-02-A | Live elapsed time via `ladder_start + _elapsed()` closure in `html_rescue_ladder` | `rescue_html.py` |
| CB-02-A | Same live elapsed time fix applied to `pdf_rescue_ladder` | `rescue_pdf.py` |
| CB-02-B | Boilerplate dominance check added to `rescue_html._check_viability` | `rescue_html.py` |
| CP-FR1 | Browser-like `_BROWSER_HEADERS` on all `basic_fetch` calls | `fetcher.py` |
| CP-FR1 | Per-domain rate limiting with `same_domain_delay_s` | `orchestrator.py` |
| CP-FR2 | `api_fetcher.py`: Wikipedia REST API + arXiv Atom API routing | `api_fetcher.py` |
| CP-FR2 | Pipeline bypasses rescue ladder for API-fetched sources | `pipeline.py` |
| CP-FR2 | `api_viable_min_chars: 200` for short arXiv abstracts | `quality.py` |
| CQ-01 | Accumulator flushed before title/heading path update (heading attribution bug) | `chunker.py` |
| CQ-01 | Mid-stream paragraph flush when `char_count >= min_chars` and next para would exceed `target_chars` | `chunker.py` |
| CQ-02 | `_merge_small_chunks`: greedy merge of undersized `list_item` and `table_row` chunks | `chunker.py` |
| CQ-03 | HTML table extraction via BeautifulSoup → `"Header: val | Header: val"` format | `chunker.py` |
| CQ-04 | `_ABBREV_SET` + `_MID_ABBREV_RE` + `_split_sentences_safe()` — no false splits at "Dr.", "Fig.", "e.g." | `chunker.py` |
| P1Q-01 | Language detection via `langdetect` with `DetectorFactory.seed = 0` | `pipeline.py` |
| P1Q-02 | Context prefix injection: `"This passage is from 'X', section 'Y': "` prepended to `embed_text` | `context_prefix.py`, `embedder.py` |
| P1Q-03 | `f_boiler`: zlib compression ratio (better than duplicate-line ratio) | `quality.py` |
| P1Q-03 | `f_repeat`: type-token ratio vocabulary richness (better than trigram uniqueness) | `quality.py` |
| P1Q-04 | BM25: English stopword filter (127 tokens) + suffix-stripping stemmer | `bm25_store.py` |
| PQ-01 | PDF rescue ladder reordered: PyMuPDF → pdfplumber → Unstructured (Unstructured has budget guard) | `rescue_pdf.py` |
| PQ-02 | OCR at 300 DPI (was 72 DPI); PSM 1→3 fallback; multi-column OCR split | `ocr.py` |
| PQ-03 | PDF hyphenation join: `([a-z])-\n([a-z])` → join without hyphen | `normalize.py` |
| PQ-03 | Parser confidence: `pymupdf: 0.70`, `unstructured_pdf: 0.65`, `api: 1.0` | `ckb_config.yaml` |

---

## Pipeline Stage Ordering (Verified Correct)

```
Stage 9:    deduplicate_chunks      → sets duplicate_of_chunk_id in-memory
            bulk_insert_chunks      → persists to SQLite (dedup field already set)
Stage 10:   suppress_boilerplate    → sets boilerplate_flag in-memory + SQLite
Stage 10.5: inject_context_prefixes → skips boilerplate/dup chunks (reads in-memory flags) ✓
Stage 11:   embed_chunks            → uses embed_text if set, else text_norm ✓
```

---

## Known Remaining Gaps (Minor — Not Blocking)

### 1. Stemmer documentation vs actual behavior
`architecture.md` claims the stemmer maps `"embeddings" → "embed"`. It does not.
Single-pass suffix stripping: `"embeddings"` strips `"ings"` → `"embedd"` (6 chars).
`"embed"` is only reached from `"embeds"` → strip `"s"` → `"embed"`.
**Impact**: BM25 won't cross-match `"embeddings"` ↔ `"embedded"` across the index.
Acceptable in practice; real queries rarely depend on this exact case.
**When to fix**: If BM25 recall on technical queries is measurably poor — add a second
pass or a Porter/Snowball stemmer.

### 2. No URL deduplication before pipeline start
If the same URL appears twice in the input list, it is processed twice.
`insert_source` has no uniqueness guard on `canonical_url`.
Chunk-level SimHash dedup provides partial protection but doubles compute time.
**Fix when needed**: Check `SELECT source_id FROM source WHERE canonical_url = ? AND ckb_id = ?`
before `insert_source` and skip already-processed URLs.

### 3. `wikipedia_enabled` / `arxiv_enabled` sub-flags are unused
`api_fetcher.get_api_route()` does not read these config sub-flags.
The top-level `api_fetcher.enabled` flag is the only gate.
**Impact**: Both routes are always active when `enabled: true`. No practical problem
unless someone wants Wikipedia-only or arXiv-only routing.

### 4. Playwright rendered fetch always returns `status_code=200`
`rendered_fetch()` hardcodes `status_code=200` because Playwright doesn't expose HTTP
status. A 404 rendered page looks like a 200 to the pipeline.
**Mitigation**: Stage 4 quality/viability check catches content-empty 404 pages.
No silent bad data enters the index; worst case is a wasted render attempt.

### 5. Per-batch Ollama embedding failure fails entire source
If one batch of 32 chunks fails (Ollama timeout), the entire source fails as `embed_error`.
Chunks embedded before the failing batch are discarded.
**Fix when needed**: Retry the failed batch once, or embed one-by-one on retry.

---

## Quality Assessment

| Dimension | Grade | Rationale |
|-----------|-------|-----------|
| Fetch reliability | A | Browser headers, rate limiting, retries, SPA detection, API routing |
| HTML parsing | A- | 5-step rescue with live budget timing |
| PDF parsing | B+ | Column-aware, correct ladder order, OCR DPI fix |
| Normalization | A | NFKC + hyphenation join + None guard |
| Quality scoring | A- | zlib + TTR signals; viability consistent across modules |
| Chunking | A- | All 4 CQ bugs fixed; 12 types handled correctly |
| Embedding | A | Batched + context prefix + skip logic correct |
| BM25 indexing | B+ | Stopwords + stemmer; single-pass stemmer limitation documented |
| Orchestration | A | try/finally, rate-limit, domain tracking all correct |
| **Phase 1 overall** | **A-** | Production-ready |

---

## What the Pipeline Handles Well

- HTML articles, news, blogs, wikis — 5-step rescue covers most failure modes
- Wikipedia/arXiv — API routing bypasses parsing entirely, highest confidence score
- Text-layer PDFs with multiple columns — column-aware PyMuPDF
- Scanned PDFs — OCR at 300 DPI with PSM fallback and multi-column split
- Legal documents — clause detection, legal integrity preservation
- Mixed-type documents — 12 chunk types (paragraph, list_item, table_row, table_caption,
  code, figure_caption, image_caption, blockquote, footnote, equation, definition, clause)
- SPA sites — Playwright rendered fetch (if installed)
- Structured knowledge bases — API path for Wikipedia/arXiv

## What Will Still Struggle

- Password-protected/encrypted PDFs — graceful fail, correct behavior
- Very complex nested HTML — some content loss expected, acceptable
- Non-English content in BM25 — only English stopwords defined; dense retrieval
  is language-agnostic so hybrid recall is still reasonable
- Documents >50MB — fetch limit is intentional per spec
- Very obfuscated SPAs requiring multiple render cycles — single Playwright attempt

---

## Future Quality Polish (After Phase 2 Complete)

These are the gaps worth revisiting after the full pipeline is done, in priority order:

1. **Two-pass stemmer** — If BM25 recall on morphological variants is measured as poor,
   replace the custom stemmer with NLTK's PorterStemmer (one import, no model required).

2. **URL deduplication before pipeline** — One SELECT before insert_source. Low effort,
   high value for users who re-run ingests with overlapping URL lists.

3. **Per-batch embed retry** — Wrap each Ollama batch in its own try/except with one retry.
   Reduces transient GPU OOM failures to non-events.

4. **Multi-column detection for HTML** — Some news sites use CSS multi-column layouts.
   The current HTML parser extracts them correctly (Unstructured handles CSS), but
   explicit detection could improve heading_path tracking in multi-column HTML.

5. **`wikipedia_enabled` / `arxiv_enabled` sub-flag enforcement** — Two-line fix in
   `get_api_route()` if granular control is needed.

6. **HyDE for Phase 2 dense retrieval** — Generate a hypothetical answer, embed it,
   use as query vector. Standard practice since 2022. Measurably improves recall on
   factoid queries. Planned as a Phase 2 enhancement.

7. **Multi-query retrieval** — Generate N paraphrased queries, union results, RRF again.
   Orthogonal to HyDE; both can be layered.

---

*Audit date: 2026-03-02. Covers CP-01 through CP-14 plus all spec patches.*
*All code references verified against live source files.*
