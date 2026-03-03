# Spec Patch — Phase 1 Quality Improvements (P1Q-01 through P1Q-04)

Addresses SOTA gaps identified by system audit at CP-14 state.
Do NOT name these CP-15 through CP-21 — those checkpoints already exist in plan.md.
All four checkpoints target Phase 1 ingest only. Phase 2 (HyDE, multi-query) is explicitly out of scope.
All four checkpoints are independent of each other and of CP-15–CP-21.

---

## SPEC VETTING

### 1. Requirements inventory

**P1Q-01** (Language detection — replace hardcoded `"en"`):
- MUST: Detect language from `text_norm` at Stage 6 of `pipeline.py` before `insert_doc()` call
- MUST: Replace `language="en"` at line 416 (`insert_doc` call in Stage 6) with detected language code
- MUST: Fall back to `"en"` on detection failure, empty text, or if `langdetect` is not installed (`ImportError`)
- MUST: Use `langdetect.DetectorFactory.seed = 0` once at module import level for determinism
- MUST: Wrap the detection call in a `try/except` that catches `langdetect.lang_detect_exception.LangDetectException` and returns `"en"`
- MUST: Add `langdetect>=1.0.9` to `pyproject.toml` `[project.dependencies]`
- MUST NOT: Run language detection on the "OCR still-failing" path (line 310) — no viable text exists there; keep `language="en"` on that path
- SHOULD: Log detected language at DEBUG level
- MAY: Skip detection if `text_norm` length < 50 characters (too short for reliable detection) and return `"en"` directly
- Files touched: `src/rag/ingest/pipeline.py`, `pyproject.toml`

**P1Q-02** (Structural context prefix injection for embedding):
- MUST: Add `embed_text: Optional[str] = None` field to `ChunkRecord` dataclass in `src/rag/models/chunk.py` with a default of `None`. This field is ephemeral — it is set in-memory at embed time and never written to SQLite.
- MUST: Create `src/rag/ingest/context_prefix.py` with a single public function `inject_context_prefixes(chunks: list[ChunkRecord], title: Optional[str], doc_type: str, config: dict) -> None` that mutates each chunk's `embed_text` in-place and returns `None`
- MUST: Prefix format — for each chunk, set `chunk.embed_text = prefix + chunk.text_norm` where:
  - `section = chunk.heading_path[-1] if chunk.heading_path else ""`
  - `doc_label = title if title else doc_type`
  - `prefix = f"This passage is from '{doc_label}'"` if `section == ""`
  - `prefix = f"This passage is from '{doc_label}', section '{section}'"` if `section != ""`
  - Append `": "` to prefix before concatenating with `text_norm`
  - Full: `chunk.embed_text = prefix + ": " + chunk.text_norm`
- MUST: Skip chunks where `chunk.boilerplate_flag is True` or `chunk.duplicate_of_chunk_id is not None` (they will be skipped at embed time anyway; setting `embed_text` on them is wasted work — leave `embed_text = None` on these)
- MUST: Gate on config: `config.get("context_prefix", {}).get("enabled", True)`. If disabled, skip the entire function body (leave all `embed_text = None`)
- MUST: Modify `src/rag/index/embedder.py` so the `prompt` sent to Ollama uses `chunk.embed_text if chunk.embed_text is not None else chunk.text_norm`
- MUST: Insert the `inject_context_prefixes` call in `pipeline.py` between Stage 10 (denormalize metadata) and Stage 11 (embed): immediately after `repaired_chunks = denormalize_metadata(conn, repaired_chunks)`, before `embed_chunks(repaired_chunks, config.runtime)`
- MUST: The call signature in pipeline.py: `inject_context_prefixes(repaired_chunks, title, doc_type, config.runtime)`
- MUST NOT: Write `embed_text` to SQLite — it is not a schema field and must not appear in any `INSERT` or `UPDATE` statement
- MUST NOT: Use an LLM call — prefix is constructed from existing structured metadata only
- MUST NOT: Modify `text_norm` — `text_norm` is what BM25 indexes and what the answer generator returns to the user
- MUST: Add config key `context_prefix.enabled: true` to `config/ckb_config.yaml` under a new `context_prefix` section
- No new Python package dependencies
- Files touched: `src/rag/models/chunk.py`, `src/rag/ingest/context_prefix.py` (new), `src/rag/ingest/pipeline.py`, `src/rag/index/embedder.py`, `config/ckb_config.yaml`

**P1Q-03** (Quality feature improvements — replace `f_boiler` and `f_repeat`):
- MUST: Replace `f_boiler` signal in `_extract_quality_features()` in `src/rag/ingest/quality.py`.
  - Current: duplicate non-empty line ratio
  - New: `zlib` compression ratio (lower ratio = more compressible = more repetitive = lower quality)
  - Implementation:
    ```python
    import zlib
    text_bytes = text_norm.encode('utf-8')
    if text_bytes:
        compressed = zlib.compress(text_bytes, level=6)
        compress_ratio = len(compressed) / len(text_bytes)
    else:
        compress_ratio = 1.0
    f_boiler_min = feature_norm.get("f_boiler_min_compress", 0.10)
    f_boiler_good = feature_norm.get("f_boiler_good_compress", 0.40)
    f_boiler = max(0.0, min(1.0, (compress_ratio - f_boiler_min) / (f_boiler_good - f_boiler_min)))
    ```
  - Calibration: typical English prose compresses to ~35-50% (`compress_ratio` 0.35-0.50 → `f_boiler` 1.0); highly repetitive junk compresses to ~10% or below (`f_boiler` 0.0)
- MUST: Replace `f_repeat` signal in `_extract_quality_features()` in `src/rag/ingest/quality.py`.
  - Current: unique trigram count / total trigrams
  - New: type-token ratio (vocabulary richness): unique word count / total word count
  - Implementation:
    ```python
    words = text_norm.lower().split()
    ttr = len(set(words)) / len(words) if words else 0.0
    f_ttr_cap = feature_norm.get("f_ttr_cap", 0.70)
    f_repeat = min(1.0, ttr / f_ttr_cap)
    ```
  - Calibration: typical English prose has TTR ~0.40-0.65; very diverse text ~0.70+ maps to 1.0; repetitive text ~0.10 maps to ~0.14
- MUST: Add `import zlib` to the top of `quality.py`. `zlib` is Python stdlib — no new package dependency.
- MUST: Remove any now-unused local variables from the old implementations (the trigram/line dedup logic)
- MUST: Add config keys to `config/ckb_config.yaml` under `quality.feature_normalization`:
  - `f_boiler_min_compress: 0.10`
  - `f_boiler_good_compress: 0.40`
  - `f_ttr_cap: 0.70`
- MUST NOT: Change the `f_boiler` or `f_repeat` weight keys (`w_boiler`, `w_repeat`) in the `weights` section — only the computation changes, not the weighting
- MUST NOT: Change function signatures of `evaluate_quality()` or `_extract_quality_features()`
- No new Python package dependencies (`zlib` is stdlib)
- Files touched: `src/rag/ingest/quality.py`, `config/ckb_config.yaml`

**P1Q-04** (BM25 stopword filtering):
- MUST: Add a module-level `_STOPWORDS: frozenset` constant to `src/rag/index/bm25_store.py` containing a standard English stopword set. Use exactly the following 127 tokens (NLTK English stopwords minus short content words):
  ```
  i, me, my, myself, we, our, ours, ourselves, you, your, yours, yourself,
  yourselves, he, him, his, himself, she, her, hers, herself, it, its, itself,
  they, them, their, theirs, themselves, what, which, who, whom, this, that,
  these, those, am, is, are, was, were, be, been, being, have, has, had,
  having, do, does, did, doing, a, an, the, and, but, if, or, because, as,
  until, while, of, at, by, for, with, about, against, between, into, through,
  during, before, after, above, below, to, from, up, down, in, out, on, off,
  over, under, again, further, then, once, here, there, when, where, why, how,
  all, both, each, few, more, most, other, some, such, no, nor, not, only, own,
  same, so, than, too, very, s, t, can, will, just, don, should, now, d, ll,
  m, o, re, ve, y, ain, aren, couldn, didn, doesn, hadn, hasn, haven, isn,
  ma, mightn, mustn, needn, shan, shouldn, wasn, weren, won, wouldn
  ```
- MUST: Modify `_tokenize(self, text: str) -> List[str]` in `BM25Store` to filter stopwords when enabled:
  ```python
  def _tokenize(self, text: str) -> List[str]:
      tokens = text.lower().split()
      if self.config.get("bm25", {}).get("stopword_filter", True):
          tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
      return tokens
  ```
- MUST: The same `_tokenize()` method is used for both `build()` and `query()`. Both paths must use identical tokenization — this is guaranteed by the shared method.
- MUST: Add config key `bm25.stopword_filter: true` to `config/ckb_config.yaml` under the existing `bm25` section
- MUST: BM25 rebuild is required after this change — existing persisted indexes use the old tokenization. CP-14 integration test will rebuild on next run.
- MUST NOT: Add stemming in this checkpoint — stemming requires NLTK or a separate stemmer and is deferred. Stopword filtering alone provides the primary benefit.
- No new Python package dependencies (hardcoded stopword set, no NLTK import)
- Files touched: `src/rag/index/bm25_store.py`, `config/ckb_config.yaml`

---

### 2. Consistency check

- **P1Q-01** changes only `pipeline.py` Stage 6 and `pyproject.toml`. `language` is a string column in the `doc` table already defined in the schema (CP-01). The column accepts any ISO 639-1 code. No interaction with any other checkpoint.
- **P1Q-02** adds a new optional field `embed_text` to `ChunkRecord` with default `None`. All existing code that constructs `ChunkRecord` passes no `embed_text` argument — the default makes this fully backwards-compatible. The embedder change (`embed_text if embed_text else text_norm`) is also safe: for all existing code paths where `embed_text` is `None`, behavior is identical to before. The `inject_context_prefixes` call in pipeline.py sits between Stage 10 and Stage 11 — it reads `heading_path`, `boilerplate_flag`, `duplicate_of_chunk_id`, and `text_norm` from already-populated fields; no ordering conflict.
- **P1Q-03** changes only the computation of two internal signals (`f_boiler`, `f_repeat`) inside `_extract_quality_features()`. The output dict keys (`"f_boiler"`, `"f_repeat"`) and the function signature are unchanged. The weights and threshold (`ok_threshold`) are unchanged. Quality tiers for the same document may shift slightly; this is expected and correct — the new signals are more discriminating.
- **P1Q-04** changes only `_tokenize()` in `BM25Store`. The BM25 index is rebuilt from scratch on each ingest run (ADR-0004 D2), so no migration of existing indexes is needed — the next `run_ingest()` call will produce a consistent index. The `query()` path in Phase 2 also calls `_tokenize()` — this is correct: both build and query must use identical tokenization, and the shared method guarantees this.
- No checkpoint in this patch modifies SQLite schema, Qdrant collection structure, chunk IDs, or public function signatures. All four are drop-in improvements.

---

### 3. Testability check

- **P1Q-01**: Unit test: create a `text_norm` string in French ("Le modèle est très efficace pour les tâches de traitement du langage naturel"), call the detection logic, assert detected language is `"fr"`. Test fallback: pass empty string, assert returns `"en"`. Test `langdetect` not installed: monkeypatch `pipeline.langdetect_detect` to raise `ImportError`, assert falls back to `"en"`.
- **P1Q-02**: Unit test `inject_context_prefixes` with a fixture list of 3 chunks: one with `heading_path=["Introduction"]`, one with `heading_path=[]`, one with `boilerplate_flag=True`. Assert: chunk 1 `embed_text` starts with `"This passage is from"` and contains `"Introduction"`; chunk 2 `embed_text` starts with `"This passage is from"` without section mention; chunk 3 `embed_text is None`. Test config disabled: `config["context_prefix"]["enabled"] = False`, assert all `embed_text` are `None`. Test embedder: monkeypatch to capture `prompt` argument, assert `prompt == chunk.embed_text` (not `text_norm`) when `embed_text` is set.
- **P1Q-03**: Unit test `_extract_quality_features` with known inputs. (a) Highly repetitive text ("cookie " * 500) — assert `f_boiler < 0.3`. (b) Normal English paragraph (~300 words) — assert `f_boiler > 0.5`. (c) Single-word repeated document — assert `f_repeat < 0.2`; (d) diverse vocabulary text — assert `f_repeat > 0.6`. All tests use in-memory `CKBConfig` with default config values. No Ollama or SQLite required.
- **P1Q-04**: Unit test `BM25Store._tokenize`: assert `"the"` is filtered, assert `"retrieval"` is not filtered, assert `"a"` is filtered, assert single-char tokens filtered. Test with `stopword_filter: false`: assert `"the"` is NOT filtered. Integration: build a `BM25Store` over a 3-chunk in-memory SQLite fixture, query with `"the retrieval augmented generation"`, assert the returned chunk IDs are from the fixture and the score is non-zero.

---

### 4. Completeness check

- All four checkpoints have clearly scoped file lists with no ambiguity about which lines to change.
- P1Q-01 has a new `pyproject.toml` dependency (`langdetect`).
- P1Q-02 has a new file (`context_prefix.py`) and three modified files.
- P1Q-03 and P1Q-04 modify existing files only, no new files.
- Config additions are specified for each checkpoint with exact keys and default values.
- All test acceptance criteria are specified.
- No acceptance criteria require a real Ollama or Qdrant instance (P1Q-01 through P1Q-04 are unit-testable in isolation).

---

### 5. Risks and ambiguities

**P1Q-01**:
- `langdetect` is non-deterministic by default. The `DetectorFactory.seed = 0` call at module import level makes it deterministic. This call must happen exactly once — placing it at module level (not inside the detection function) guarantees this.
- Short texts (<50 chars) are unreliably detected. The spec's MAY clause addresses this with an early return to `"en"`.
- `langdetect` adds ~5MB to the package and is pure Python. No GPU or native code.

**P1Q-02**:
- `embed_text` is ephemeral and must never be written to SQLite. The only risk is if a future developer adds it to a bulk insert. The field has no SQLite column counterpart — if accidentally included in an INSERT column list, SQLite will raise a column error, making the mistake immediately visible.
- The prefix adds ~8-12 tokens to each chunk's embedding prompt. `snowflake-arctic-embed2:568m` has an 8K token context window — for typical chunks of 100-400 tokens, the prefix is negligible.
- Prefix quality depends on `title` being available. For sources where `title` is `None` (malformed HTML, or sources where no `Title` element was found), the fallback is `doc_type` (e.g., "article", "paper"). This is always a non-empty string so the prefix is always meaningful.

**P1Q-03**:
- Compression ratio calibration (0.10 to 0.40) was derived from empirical observation of English text. For non-English text or technical content (code, tables), calibration may differ. Since `f_boiler` has a weight of only 0.15, miscalibration has bounded impact on the final score.
- `zlib.compress` at level 6 is fast (~1ms for 50KB of text) and deterministic. No performance concern.
- TTR (type-token ratio) is known to decrease with document length (longer documents naturally repeat more words). For our use case — chunks of 100-500 tokens — this effect is minimal and the 0.70 cap handles it correctly.

**P1Q-04**:
- The stopword set is hardcoded in the source file. If the project later switches to multilingual BM25, these English stopwords will need to be replaced. This is a known limitation, consistent with the current `language="en"` default.
- After this change, any existing BM25 indexes are stale (built with different tokenization). The next `run_ingest()` rebuilds the index automatically. No manual migration needed.
- The `len(t) > 1` guard in `_tokenize` is a secondary filter for single-character tokens not caught by the stopword set (e.g., punctuation-attached chars that survive the `split()`).

---

### 6. Verdict

**APPROVABLE AS-IS**

All four checkpoints are:
- Fully specified with no ambiguity in implementation
- Independently deployable (no cross-checkpoint dependencies)
- Testable without any external services
- Backwards-compatible with all existing interfaces and schema
- Appropriately scoped to Phase 1 only

Approve?
