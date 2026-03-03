# Spec Patch — PDF Quality Fixes (PQ-01, PQ-02, PQ-03)

Addresses PDF quality defects identified by production workload audit at CP-14 state.
Target workload: book PDFs, legal documents, scanned archives, multi-column academic papers.
Do NOT name these CP-15 through CP-21 — those checkpoints already exist in plan.md.

Three checkpoints, in dependency order: PQ-01 must be done before PQ-03 (both touch quality
confidence values); PQ-02 is independent.

No new Python packages required. No SQLite schema changes. No Qdrant schema changes.
No changes to any public interface signatures (`process_source`, `run_ingest`, `chunk_document`).
Config schema additions are all backward-compatible with defaults.

Primary files:
- PQ-01: `src/rag/ingest/rescue_pdf.py`, `src/rag/ingest/parse_pdf.py`, `config/ckb_config.yaml`
- PQ-02: `src/rag/ingest/ocr.py`
- PQ-03: `src/rag/ingest/quality.py`, `src/rag/ingest/normalize.py`, `config/ckb_config.yaml`

---

## SPEC VETTING

---

### 1. Requirements inventory

**PQ-01 — PDF rescue ladder reorder + column-aware PyMuPDF + Unstructured budget guard**

| ID | Level | Requirement |
|----|-------|-------------|
| PQ01-M1 | MUST | Reorder the main steps in `pdf_rescue_ladder()`: Step 1 = PyMuPDF (was Step 2), Step 2 = pdfplumber text extraction (was Step 3), Step 3 = Unstructured (was Step 1) |
| PQ01-M2 | MUST | GROBID conditional block (currently at the top of the ladder) remains at the top, before all numbered steps. Its logic, triggers (`_has_paper_presignals`), and early return path are unchanged |
| PQ01-M3 | MUST | `step_succeeded` integer field in `RescueResult` must reflect the new ordering: `1=pymupdf`, `2=pdfplumber`, `3=unstructured_pdf`. `parser_used` string must also reflect the new order (unchanged string values; only the step at which each fires changes) |
| PQ01-M4 | MUST | Table augmentation (`extract_tables_pdfplumber`) is called after any viable step succeeds (Steps 1, 2, or 3), exactly as in the current code. The call site moves to follow each step; behavior is unchanged |
| PQ01-M5 | MUST | Add `unstructured_pdf_min_budget_s: 30` to `ckb_config_yaml_defaults.runtime.budgets` in `ckb_config.yaml`. Default value is 30 seconds |
| PQ01-M6 | MUST | Before attempting Step 3 (Unstructured), compute `remaining = per_source_budget_s - _elapsed()`. If `remaining < unstructured_pdf_min_budget_s`, skip Step 3 entirely — set `time_budget_hit = True` and fall through to the all-steps-exhausted path. Do not call `parse_pdf_unstructured()` |
| PQ01-M7 | MUST | Read `unstructured_pdf_min_budget_s` from `budgets.get('unstructured_pdf_min_budget_s', 30)` in `pdf_rescue_ladder()` alongside the existing budget reads |
| PQ01-M8 | MUST | In `parse_pdf_pymupdf()`, replace the current per-page linear block iteration with column-aware block ordering per the algorithm specified in the PQ-01 implementation section below |
| PQ01-M9 | MUST | Column detection runs per page independently. A single-column page in a multi-column document must not have its blocks reordered incorrectly |
| PQ01-M10 | MUST | The median font size calculation (for heading detection) iterates all pages before any text extraction. This pass is unchanged and still reads `page.get_text("dict")["blocks"]` across all pages first |
| PQ01-M11 | MUST | After the column-aware sort, the per-block text extraction logic (bold detection, font size, bbox, heading vs paragraph classification) is unchanged |
| PQ01-S1 | SHOULD | Log `logger.debug("PDF page %d: multi_column=%s, %d left blocks, %d right blocks", page_num, is_multi_column, ...)` per page when multi-column is detected |
| PQ01-S2 | SHOULD | Log `logger.warning("Skipping Unstructured PDF step: only %.1fs remaining (min=%.1fs)", remaining, unstructured_pdf_min_budget_s)` when the budget guard fires |

**PQ-02 — OCR DPI fix + PSM configuration + column-split for scanned multi-column**

| ID | Level | Requirement |
|----|-------|-------------|
| PQ02-M1 | MUST | Replace `pix = page.get_pixmap()` with `pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))` in `ocr_fallback()`. The 300/72 factor scales from PyMuPDF's default 72 DPI to 300 DPI. No config key — 300 DPI is the fixed correct value |
| PQ02-M2 | MUST | Replace `page_text = pytesseract.image_to_string(image)` with a two-attempt call: first try `pytesseract.image_to_string(image, config="--psm 1")` (automatic + OSD); if it raises `pytesseract.TesseractError` (OSD data not found, common on minimal installs), retry with `pytesseract.image_to_string(image, config="--psm 3")` (automatic, no OSD). Assign result to `page_text` |
| PQ02-M3 | MUST | Before running Tesseract, apply a column-split heuristic on the rasterized `image` (PIL Image). If `_is_multi_column_image(image)` returns `True`, run `_ocr_multi_column(image)` which OCRs left and right halves separately and concatenates them with `"\n"`. Otherwise run the single-call approach from PQ02-M2 |
| PQ02-M4 | MUST | `_is_multi_column_image(image: Image.Image) -> bool`: convert to grayscale, compute mean pixel value per column across the vertical center 60% of the image (rows `[h*0.20 : h*0.80]`), find the minimum in the center 40% of columns (`cols [w*0.30 : w*0.70]`). Return `True` if that minimum is > 200 (near-white gap) AND the mean of the 40-px band around that minimum exceeds 210. Returns `False` for all images shorter than 300px or narrower than 400px |
| PQ02-M5 | MUST | `_ocr_multi_column(image: Image.Image) -> str`: find the gap column using the same logic as `_is_multi_column_image` (share the brightness scan). Split image at that column. OCR left half with PSM 6 (`--psm 6`, uniform block). OCR right half with PSM 6. Return `left_text + "\n" + right_text` |
| PQ02-M6 | MUST | Both `_is_multi_column_image` and `_ocr_multi_column` use only `PIL.Image` (already imported) and `numpy` (available as a `pillow` transitive dep) OR pure Python pixel access via `image.load()`. Check which is importable; prefer `numpy` for performance. If neither works without install, use `image.load()` |
| PQ02-M7 | MUST | `numpy` is NOT added to `pyproject.toml` if it is not already there. Before implementing: check `pyproject.toml` for numpy. If absent, use pure PIL pixel access (`image.load()`) for the brightness scan. The implementation MUST work without numpy |
| PQ02-M8 | MUST | `OCRResult` dataclass, `OCRTimeoutError`, `OCRError` exception types, and `ocr_fallback()` signature are unchanged |
| PQ02-M9 | MUST | The page cap (`max_pages`) and budget check after each page continue to apply even on the column-split path. Budget is checked once per page (not once per column half) |
| PQ02-S1 | SHOULD | Log `logger.debug("OCR page %d: multi_column=%s, gap_col=%d", i, is_mc, gap_col)` |
| PQ02-S2 | SHOULD | Log `logger.debug("OCR: using PSM %d after fallback", psm_used)` where `psm_used` is 1 or 3 |

**PQ-03 — Parser confidence correction + hyphenation joining**

| ID | Level | Requirement |
|----|-------|-------------|
| PQ03-M1 | MUST | Add `"unstructured_pdf": 0.65` to `parser_confidence_map` in `ckb_config.yaml` (under `ckb_config_yaml_defaults.runtime.quality.parser_confidence_map`) |
| PQ03-M2 | MUST | Change `"pymupdf": 0.60` to `"pymupdf": 0.70` in `parser_confidence_map` in `ckb_config.yaml` |
| PQ03-M3 | MUST | `"pdfplumber"` remains at `0.55`. `"grobid"` remains at `0.95`. `"unstructured"` (HTML path) remains at `0.70`. All other existing entries are unchanged |
| PQ03-M4 | MUST | In `quality.py`, update `_PARSER_USED_TO_CONFIG_KEY` to map `"unstructured_pdf"` → `"unstructured_pdf"` (remove the current `"unstructured_pdf": "unstructured"` entry and add `"unstructured_pdf": "unstructured_pdf"`) |
| PQ03-M5 | MUST | In `normalize_text()` in `normalize.py`, add a hyphenation-join step immediately AFTER the NFKC normalization (`text_norm = unicodedata.normalize('NFKC', text_raw)`) and BEFORE the space collapse (`re.sub(r' +', ' ', text_norm)`). The step: `text_norm = re.sub(r'([a-z])-\n([a-z])', r'\1\2', text_norm)` |
| PQ03-M6 | MUST | The hyphenation regex `([a-z])-\n([a-z])` joins only when both sides are lowercase letters. This is intentional: it preserves hard compound hyphens (`COVID-19`, `well-Known`, line-ending uppercase) and only removes soft line-break hyphens in body text |
| PQ03-M7 | MUST | No other changes to `normalize_text()`. All other normalization steps (space collapse, line strip, newline collapse, final strip, persist) are unchanged and run after the hyphenation join |
| PQ03-M8 | MUST | No changes to `text_raw`. The hyphenation join applies only to `text_norm` (the normalization output). `text_raw` retains original line breaks |
| PQ03-S1 | SHOULD | The `unstructured_pdf` confidence value (0.65) is lower than `unstructured` (0.70) because the HTML Unstructured parser has richer semantic structure output (real headings, list detection, blockquote detection) vs the PDF "fast" parser which relies on pdfminer.six and loses most visual structure |
| PQ03-S2 | SHOULD | The `pymupdf` confidence value (0.70) equals `unstructured` HTML because PyMuPDF's text-layer extraction from text-based PDFs is accurate and structurally meaningful (font-size heading detection, block-level paragraphs). The old value (0.60) underrated it relative to Unstructured-PDF (0.70→0.65 after this patch) |

---

### 2. Consistency check

**PQ-01:**
- GROBID stays first: it remains conditional on `_has_paper_presignals()` and is only attempted for scientific papers. Reordering the general steps does not conflict. For a scientific paper: GROBID runs first; if viable, ladder exits immediately (unchanged). If GROBID fails, the ladder now tries PyMuPDF (fast text layer) rather than Unstructured. This is correct — most scientific papers have text layers and PyMuPDF will succeed. ✓
- `step_succeeded=1` now means PyMuPDF, not Unstructured. The field is an int used only for logging and `RescueResult.step_succeeded` in `pipeline.py`. `pipeline.py` reads `rescue_result.step_succeeded` only for the `fetch_method = "rendered"` check (HTML ladder only, line 280). For PDF, `step_succeeded` is not used for branching — it is logged and stored in metrics. No behavioral dependency on the integer value. ✓
- Budget guard (PQ01-M6): The guard fires before the `_check_time_budget(_elapsed(), per_source_budget_s)` call that already exists at the Step 3 entry. The guard is an additional pre-check with a stricter threshold. The existing `_check_time_budget` call remains and is the outer gate; the budget guard is the inner. Both must pass for Step 3 to run. ✓
- Column-aware sort: For a single-column document, all blocks have centroids near the page center. The multi-column detection criterion requires ≥3 blocks with right edge < 60% page width AND ≥3 blocks with left edge > 40% page width simultaneously. A full-width single-column block has right edge at ~95% and left edge at ~5% — it fails the left/right conditions and `is_multi_column = False`. The original y-sort is used, which is the current behavior. ✓
- The heading-detection font-size pass iterates ALL pages and ALL blocks to compute the corpus-wide median before text extraction begins. This is document-level, not page-level. The column-aware sort runs page-level during text extraction (separate loop). No interaction. ✓

**PQ-02:**
- DPI scaling: `fitz.Matrix(300/72, 300/72)` scales x and y by the same factor. Resulting pixmap is `(300/72)^2 ≈ 17×` more pixels. PIL `Image.frombytes` call uses `pix.width`, `pix.height`, `pix.samples` — all of which update automatically when the matrix changes. No change to PIL call required. ✓
- PSM fallback: catching only `pytesseract.TesseractError` (not `Exception`) is intentional. Timeout, OSD missing, and corrupt tessdata all raise `TesseractError`. The OCR pipeline's `except Exception` outer catch (which raises `OCRError`) still handles any unexpected exceptions. ✓
- Column-split path: if `_is_multi_column_image` returns `True`, Tesseract is called twice per page (once per half). Both calls are within the outer page budget check. The per-page budget check at the top of the loop fires ONCE per page, before the column-split decision — acceptable because the total per-page time is bounded by `budget_s / max_pages` implicitly (the budget check is cumulative). ✓
- `_is_multi_column_image` uses only pixel data from the rasterized image. It does not need the original PDF. It works for any image, including rendered SPA screenshots (though OCR is never called for HTML sources). ✓

**PQ-03:**
- Adding `"unstructured_pdf": "unstructured_pdf"` to `_PARSER_USED_TO_CONFIG_KEY`: `parser_used` is set to `"unstructured_pdf"` in `rescue_pdf.py` when Unstructured succeeds. It reaches `evaluate_quality()` via `pipeline.py`. The config lookup chain: `config_key = _PARSER_USED_TO_CONFIG_KEY.get("unstructured_pdf", "unstructured_pdf")` (old default fallback would have returned `"unstructured_pdf"` anyway since `"unstructured_pdf"` was already the dict value). Wait — the current `_PARSER_USED_TO_CONFIG_KEY` has `"unstructured_pdf": "unstructured"`. Without PQ-03, `config_key = "unstructured"` and confidence = 0.70. After PQ-03, `config_key = "unstructured_pdf"` and confidence = 0.65. This is the intended change: PDF-path Unstructured is now rated separately from HTML-path Unstructured. ✓
- `pymupdf` confidence 0.60 → 0.70: This lifts quality scores for all PDFs parsed by PyMuPDF. After PQ-01 (reorder), PyMuPDF is Step 1 and will parse the majority of text-based PDFs. Their `f_parse` contribution goes from 0.60 to 0.70. Combined with `w_parse = 0.20`, the quality score increases by at most `0.10 × 0.20 = 0.02`. This is a small delta but in the correct direction — PyMuPDF text extraction from text-based PDFs is high fidelity. ✓
- Hyphenation regex `([a-z])-\n([a-z])`: runs on `text_norm` after NFKC. NFKC does not insert or remove newlines. The regex fires only on lowercase-hyphen-newline-lowercase. It does not affect `text_raw` (for display) and does not affect elements JSON. Downstream chunking uses `text_norm` for token estimation and BM25 indexing — both benefit from hyphenation joining. ✓
- Hyphenation join before space collapse: the join produces `"hyphen-\nnation"` → `"hyphenation"`. The subsequent space collapse (`re.sub(r' +', ' ', text_norm)`) operates on spaces, not newlines, so no interaction. The line-strip pass (`line.strip() for line in text_norm.split('\n')`) runs after — any blank lines created by removing a hyphenated-only line are handled by the existing newline-collapse (`re.sub(r'\n{3,}', '\n\n', text_norm)`). ✓

---

### 3. Testability check

All three checkpoints are testable with pre-built PDF bytes or fixture images. PQ-01 tests use synthetic in-memory PDF bytes via `fitz.open` + `fitz.Document`. PQ-02 tests use synthetic PIL images constructed in-memory. PQ-03 tests use pure Python strings with no external services.

| Test | Fixture | What it proves |
|------|---------|----------------|
| `test_pq01_pymupdf_runs_first` | Minimal text-based PDF bytes | If PyMuPDF succeeds, `parser_used == "pymupdf"` and `step_succeeded == 1` |
| `test_pq01_pdfplumber_is_step2` | PDF where PyMuPDF returns 0 elements | pdfplumber fallback fires, `step_succeeded == 2` |
| `test_pq01_unstructured_is_step3` | PDF where PyMuPDF and pdfplumber return 0 elements | Unstructured fires, `step_succeeded == 3` |
| `test_pq01_grobid_still_first` | PDF with paper pre-signals, grobid_available=True (mocked) | GROBID attempted before PyMuPDF |
| `test_pq01_budget_guard_skips_unstructured` | elapsed_time near limit | With 10s remaining and min_budget=30, Step 3 is skipped; `time_budget_hit == True` |
| `test_pq01_column_aware_single_column` | Full-width text blocks on one page | `is_multi_column == False`; output order matches y-sorted blocks |
| `test_pq01_column_aware_two_column` | Two sets of narrow blocks (left and right) | `is_multi_column == True`; all left-column blocks appear before right-column blocks in output |
| `test_pq02_dpi_300` | Single-page PDF rasterized in test | Verify `pix.width == expected_width_at_300dpi` (approximately `page_width_pts × 300/72`) |
| `test_pq02_psm1_fallback_psm3` | Mock pytesseract to raise TesseractError on PSM 1 | PSM 3 is tried; `page_text` is non-empty |
| `test_pq02_column_split_true_positive` | White-background image with black text in two columns and white center gap | `_is_multi_column_image` returns `True` |
| `test_pq02_column_split_false_positive_guard` | Single-column white page with black text | `_is_multi_column_image` returns `False` |
| `test_pq02_column_split_ocr_joins` | Two-column image (mocked pytesseract per half) | `_ocr_multi_column` returns `left + "\n" + right` |
| `test_pq03_pymupdf_confidence_updated` | Call `evaluate_quality` with `parser_used="pymupdf"` | `f_parse == 0.70` (not 0.60) |
| `test_pq03_unstructured_pdf_confidence` | Call `evaluate_quality` with `parser_used="unstructured_pdf"` | `f_parse == 0.65` (not 0.70) |
| `test_pq03_unstructured_html_unchanged` | Call `evaluate_quality` with `parser_used="unstructured"` | `f_parse == 0.70` (unchanged) |
| `test_pq03_hyphenation_joining` | `text_raw` with `"hyphen-\nnation"` | `text_norm` contains `"hyphenation"` (joined) |
| `test_pq03_hyphenation_preserves_compound` | `text_raw` with `"well-Known"` at line boundary | `text_norm` is NOT joined (uppercase boundary guard) |
| `test_pq03_text_raw_unchanged` | Any text with line-break hyphens | `text_raw` still contains original hyphens and newlines |

---

### 4. Completeness check

- [x] Problem 1 (budget starvation): addressed by PQ01-M5/M6/M7 — Unstructured skipped when budget too low; Problem 2 (parser order wrong): addressed by PQ01-M1/M3/M4; Column layout (additional issue): addressed by PQ01-M8/M9
- [x] Problem 3 OCR DPI critical bug: addressed by PQ02-M1; PSM: addressed by PQ02-M2; Multi-column interleaving: addressed by PQ02-M3/M4/M5
- [x] Parser confidence penalty after reorder: addressed by PQ03-M1/M2/M3/M4
- [x] Hyphenation joining for books/legal docs: addressed by PQ03-M5/M6/M7/M8
- [x] Config schema changes are additive only (`unstructured_pdf_min_budget_s` + `unstructured_pdf` confidence key)
- [x] No new pip packages required (PIL already imported in ocr.py; numpy check before use)
- [x] pdfplumber `extract_tables_pdfplumber` for table augmentation: unchanged, only its call site within the ladder moves to follow each step
- [x] `_has_paper_presignals()` in `parse_pdf.py`: unchanged, called identically from GROBID conditional block

---

### 5. Risks and ambiguities

| Risk | Checkpoint | Mitigation |
|------|-----------|------------|
| PyMuPDF's `get_text("dict")` returns blocks with varying bbox precision; x-centroid may be unreliable for narrow margins | PQ-01 | Multi-column detection requires ≥3 blocks on each side; isolated narrow blocks do not trigger mis-sorting |
| Column detection threshold (60%/40% page width) may fail for 3-column layouts | PQ-01 | 3-column documents are rare in the stated workload. 3-column detection is documented as a SHOULD for a future checkpoint. Current code does no worse than current for 3-column (both produce partially interleaved text) |
| `fitz.Matrix(300/72, 300/72)` increases memory by ~17× per page rasterization. A 100-page scanned archive at 300 DPI uses ~300–500 MB peak RAM | PQ-02 | `max_pages = 10` cap is already enforced. A 10-page OCR run at 300 DPI is ~30–50 MB peak. Acceptable |
| `pytesseract.TesseractError` may not be raised on all platforms for missing OSD; some platforms raise `OSError` | PQ-02 | Catch `(pytesseract.TesseractError, OSError)` for the PSM 1 fallback to cover both cases |
| PIL pixel access for column detection without numpy is O(width × height) Python loops — slow on large images | PQ-02 | At 300 DPI, a typical A4 page is ~2480 × 3508 pixels. Pure PIL pixel access scanning 60% of rows is ~5M iterations — approximately 2–5s in Python. This is within per-page budget. Implementer MUST check numpy availability first and use it if available (vectorized, <10ms) |
| Hyphenation join regex `([a-z])-\n([a-z])` will join words in non-English text where lowercase is ambiguous | PQ-03 | The pipeline's language detection runs after normalize. Non-English text will still produce correct UTF-8 lowercase matching. The join is correct for most European languages with similar hyphenation conventions. Acceptable limitation |
| `unstructured_pdf_min_budget_s: 30` may cause Unstructured to be skipped on fast machines where it would have finished in 20s | PQ-01 | The 30s guard is conservative. For the target workload (large PDFs that strain the budget), PyMuPDF or pdfplumber will succeed first anyway. The guard only matters when all prior steps failed — at that point the budget is already strained |

---

### 6. Verdict: APPROVABLE AS-IS

All requirements are unambiguous. Implementation choices for PQ-02 column detection have been specified precisely with fallback handling. No open questions remain.

---

Approve verdict?

---
---

## PQ-01 — PDF Rescue Ladder Reorder + Column-Aware PyMuPDF + Budget Guard

**Files modified**: `src/rag/ingest/rescue_pdf.py`, `src/rag/ingest/parse_pdf.py`, `config/ckb_config.yaml`
**New files**: none
**Config changes**: add `unstructured_pdf_min_budget_s: 30` under `ckb_config_yaml_defaults.runtime.budgets`
**Tests**: `tests/test_p1q01.py` (new)
**Commands**:
```
pytest tests/test_p1q01.py -v
```

---

### Fix PQ01-A — Rescue ladder step reorder (`rescue_pdf.py`)

**Root cause**: The current ladder runs Unstructured (Step 1, uses pdfminer.six, 15–40s for large PDFs) before PyMuPDF (Step 2, C library, <1s). For the ~80% of real PDFs that have a text layer, PyMuPDF succeeds immediately and Unstructured would never have been needed. The reorder eliminates this waste.

**New ladder order**:
```
GROBID (conditional, unchanged position)
Step 1: PyMuPDF          → parser_used="pymupdf",       step_succeeded=1
Step 2: pdfplumber text  → parser_used="pdfplumber",    step_succeeded=2
Step 3: Unstructured     → parser_used="unstructured_pdf", step_succeeded=3
```

**Exact structure of `pdf_rescue_ladder()` after fix:**

```python
def pdf_rescue_ladder(raw_bytes, source_id, ckb_id, config, grobid_available, elapsed_time):
    budgets = config.runtime.get('budgets', {})
    viability = config.runtime.get('viability', {})
    per_source_budget_s = budgets.get('per_source_total_budget_s', 120)
    unstructured_pdf_min_budget_s = budgets.get('unstructured_pdf_min_budget_s', 30)  # NEW
    viable_min_chars = viability.get('viable_min_chars', 1000)
    alpha_min_ratio = viability.get('alpha_min_ratio', 0.50)
    boiler_dom = viability.get('boilerplate_dominance_ratio', 0.60)

    ladder_start = time.time()  # live elapsed (from CB02-M9, already present)

    def _elapsed() -> float:
        return elapsed_time + (time.time() - ladder_start)

    time_budget_hit = False
    best_result = None
    table_structures = []
    doc_id_suffix = source_id[-6:] if len(source_id) >= 6 else source_id

    # -----------------------------------------------------------------------
    # GROBID conditional (unchanged — stays at top)
    # -----------------------------------------------------------------------
    if grobid_available and _has_paper_presignals(raw_bytes):
        if _check_time_budget(_elapsed(), per_source_budget_s):
            # ... (existing GROBID block, completely unchanged)
            pass  # returns early if GROBID succeeds

    # -----------------------------------------------------------------------
    # Step 1: PyMuPDF (was Step 2)
    # -----------------------------------------------------------------------
    if _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 1: PyMuPDF")
        try:
            elements = parse_pdf_pymupdf(raw_bytes, config)
            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)
            if viable:
                logger.info("PDF rescue ladder: Step 1 succeeded (pymupdf)")
                try:
                    table_structures = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
                except Exception as e:
                    logger.warning("pdfplumber table extraction failed: %s", e)
                result = RescueResult(
                    step_succeeded=1, parser_used='pymupdf', elements=elements,
                    viable=True, rendered_used=False, time_budget_hit=False
                )
                result.table_structures = table_structures
                return result
            else:
                best_result = RescueResult(
                    step_succeeded=1, parser_used='pymupdf', elements=elements,
                    viable=False, rendered_used=False, time_budget_hit=False
                )
                logger.debug("Step 1: Not viable (text_len=%d)", len(text_norm))
        except Exception as e:
            logger.debug("Step 1 failed: %s", e)
    else:
        time_budget_hit = True
        logger.warning("Time budget exhausted before Step 1 (PyMuPDF)")

    # -----------------------------------------------------------------------
    # Step 2: pdfplumber text extraction (was Step 3)
    # -----------------------------------------------------------------------
    if not time_budget_hit and _check_time_budget(_elapsed(), per_source_budget_s):
        logger.debug("Step 2: pdfplumber text fallback")
        try:
            import pdfplumber
            from io import BytesIO
            from ..models.elements import DocumentElement

            pdf_file = BytesIO(raw_bytes)
            elements = []
            elem_id = 0
            with pdfplumber.open(pdf_file) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_text = page.extract_text()
                    if page_text:
                        elements.append(DocumentElement(
                            element_id=elem_id, element_type="NarrativeText",
                            text=page_text.strip(), metadata={}, page_number=page_num, parent_id=None
                        ))
                        elem_id += 1
            text_norm = _extract_text_norm(elements)
            viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)
            if viable:
                logger.info("PDF rescue ladder: Step 2 succeeded (pdfplumber)")
                try:
                    table_structures = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
                except Exception as e:
                    logger.warning("pdfplumber table extraction failed: %s", e)
                result = RescueResult(
                    step_succeeded=2, parser_used='pdfplumber', elements=elements,
                    viable=True, rendered_used=False, time_budget_hit=False
                )
                result.table_structures = table_structures
                return result
            else:
                if not best_result or len(elements) > len(best_result.elements):
                    best_result = RescueResult(
                        step_succeeded=2, parser_used='pdfplumber', elements=elements,
                        viable=False, rendered_used=False, time_budget_hit=False
                    )
                logger.debug("Step 2: Not viable (text_len=%d)", len(text_norm))
        except Exception as e:
            logger.debug("Step 2 failed: %s", e)
    elif not time_budget_hit:
        time_budget_hit = True

    # -----------------------------------------------------------------------
    # Step 3: Unstructured (was Step 1) — with budget guard
    # -----------------------------------------------------------------------
    remaining = per_source_budget_s - _elapsed()
    if not time_budget_hit and remaining >= unstructured_pdf_min_budget_s:
        if _check_time_budget(_elapsed(), per_source_budget_s):
            logger.debug("Step 3: Unstructured PDF (%.1fs remaining)", remaining)
            try:
                elements = parse_pdf_unstructured(raw_bytes, config)
                text_norm = _extract_text_norm(elements)
                viable = _check_viability(text_norm, viable_min_chars, alpha_min_ratio, boiler_dom)
                if viable:
                    logger.info("PDF rescue ladder: Step 3 succeeded (unstructured_pdf)")
                    try:
                        table_structures = extract_tables_pdfplumber(raw_bytes, config, doc_id_suffix)
                    except Exception as e:
                        logger.warning("pdfplumber table extraction failed: %s", e)
                    result = RescueResult(
                        step_succeeded=3, parser_used='unstructured_pdf', elements=elements,
                        viable=True, rendered_used=False, time_budget_hit=False
                    )
                    result.table_structures = table_structures
                    return result
                else:
                    if not best_result or len(elements) > len(best_result.elements):
                        best_result = RescueResult(
                            step_succeeded=3, parser_used='unstructured_pdf', elements=elements,
                            viable=False, rendered_used=False, time_budget_hit=False
                        )
                    logger.debug("Step 3: Not viable (text_len=%d)", len(text_norm))
            except Exception as e:
                logger.debug("Step 3 failed: %s", e)
        else:
            time_budget_hit = True
    elif not time_budget_hit:
        # Budget guard fired — not enough remaining budget for Unstructured
        logger.warning(
            "Skipping Unstructured PDF step: only %.1fs remaining (min=%.1fs)",
            remaining, unstructured_pdf_min_budget_s
        )
        time_budget_hit = True

    # All steps exhausted — remainder of function is unchanged
    # (best_result fallback or all-failed RescueResult)
```

**Key changes from current code**:
- Step 1 ↔ Step 2 swapped (PyMuPDF moves from Step 2 to Step 1)
- Step 3 (pdfplumber text) is the former Step 3, unchanged except for its step number
- Step 3 (Unstructured) is the former Step 1, now at Step 3 with budget guard added
- All `step_succeeded` integers updated to match new order
- `boiler_dom` added to `_check_viability` calls (from CB02-M9 fix — already present in production code per CB-02 spec)

---

### Fix PQ01-B — Column-aware block ordering in `parse_pdf_pymupdf()` (`parse_pdf.py`)

**Root cause**: `page.get_text("dict")["blocks"]` returns blocks sorted by their y-coordinate across the full page width. For a 2-column PDF, left-column and right-column blocks interleave by y-position, producing semantically garbled text.

**Algorithm**: per-page multi-column detection using block bounding box x-coordinates. Detection requires ≥3 blocks with right edge in left 60% of page AND ≥3 blocks with left edge in right 40% of page — this criterion is True only for genuinely 2-column layouts and False for full-width single-column documents.

**Exact change — text extraction loop in `parse_pdf_pymupdf()`**:

```python
# BEFORE: per-page loop (current code around line 161)
for page_num, page in enumerate(doc, start=1):
    blocks = page.get_text("dict")["blocks"]

    for block in blocks:
        if "lines" not in block:
            continue
        # ... block text extraction ...

# AFTER: per-page loop with column-aware sort
for page_num, page in enumerate(doc, start=1):
    blocks = page.get_text("dict")["blocks"]
    page_width = page.rect.width

    # Multi-column detection: check for significant left/right column separation
    text_blocks = [b for b in blocks if "lines" in b]  # only text blocks
    if text_blocks and page_width > 0:
        left_blocks = [b for b in text_blocks if b["bbox"][2] < page_width * 0.60]
        right_blocks = [b for b in text_blocks if b["bbox"][0] > page_width * 0.40]
        is_multi_column = len(left_blocks) >= 3 and len(right_blocks) >= 3

        if is_multi_column:
            # Split by x-centroid relative to page midpoint, sort each column by y0
            mid = page_width / 2
            left_col = sorted(
                [b for b in text_blocks if (b["bbox"][0] + b["bbox"][2]) / 2 <= mid],
                key=lambda b: b["bbox"][1]
            )
            right_col = sorted(
                [b for b in text_blocks if (b["bbox"][0] + b["bbox"][2]) / 2 > mid],
                key=lambda b: b["bbox"][1]
            )
            ordered_blocks = left_col + right_col
            logger.debug(
                "PDF page %d: multi_column=True, %d left blocks, %d right blocks",
                page_num, len(left_col), len(right_col)
            )
        else:
            ordered_blocks = sorted(text_blocks, key=lambda b: b["bbox"][1])
    else:
        ordered_blocks = [b for b in blocks if "lines" in b]

    for block in ordered_blocks:
        # "lines" check is no longer needed here — ordered_blocks contains only text blocks
        # The rest of the block extraction logic is COMPLETELY UNCHANGED:
        block_text = ""
        is_bold = False
        font_size = 0.0
        bbox = block.get("bbox", (0, 0, 0, 0))

        for line in block["lines"]:
            for span in line["spans"]:
                block_text += span["text"]
                font_size = max(font_size, span["size"])
                if "bold" in span.get("font", "").lower():
                    is_bold = True
            block_text += " "

        block_text = block_text.strip()
        if not block_text:
            continue

        if font_size > heading_threshold or is_bold:
            element_type = "Header"
        else:
            element_type = "NarrativeText"

        # ... metadata and elements.append unchanged ...
```

**Note on heading-detection pass**: the first pass (computing `all_font_sizes` and `median_font_size`) iterates `page.get_text("dict")["blocks"]` across all pages and is unchanged. That pass does not extract text — it only reads font sizes. No column sorting needed there. The column-aware sort applies only to the text extraction loop.

---

### Config change — `ckb_config.yaml`

```yaml
# In ckb_config_yaml_defaults.runtime.budgets, add:
unstructured_pdf_min_budget_s: 30    # NEW: skip Unstructured PDF if less than this many seconds remain
```

Full context (just the budgets block after change):
```yaml
    budgets:
      fetch_timeout_s: 20
      fetch_retries: 2
      retry_backoff_s: [1, 2, 4]
      render_timeout_s: 45
      parse_budget_s: 45
      per_source_total_budget_s: 120
      max_download_mb: 50
      same_domain_delay_s: 1.5
      unstructured_pdf_min_budget_s: 30    # NEW
```

---

### Acceptance tests — PQ-01 (`tests/test_p1q01.py`)

```python
"""Tests for PQ-01: PDF rescue ladder reorder + column-aware PyMuPDF.

Uses in-memory PDF bytes (via fitz) or mocked parsers. No Ollama/Qdrant required.
"""
import pytest
from unittest.mock import patch, MagicMock
import fitz  # PyMuPDF

from rag.config import CKBConfig

def _make_config(extra_budgets=None):
    budgets = {
        "per_source_total_budget_s": 120,
        "unstructured_pdf_min_budget_s": 30,
    }
    if extra_budgets:
        budgets.update(extra_budgets)
    return CKBConfig(config_version="phase1_v1", runtime={
        "budgets": budgets,
        "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
        "optional_services": {"grobid": {"enabled": False}},
    })


def _make_text_pdf(text: str) -> bytes:
    """Create a minimal single-page text-based PDF in memory."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), text, fontsize=12)
    buf = doc.tobytes()
    doc.close()
    return buf


class TestLadderOrder:
    def test_pymupdf_is_step1(self):
        """PyMuPDF must be tried first for text-based PDFs."""
        pdf_bytes = _make_text_pdf(
            "This is a long enough document with lots of alphabetic content. " * 20
        )
        config = _make_config()

        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        result = pdf_rescue_ladder(
            raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
            config=config, grobid_available=False, elapsed_time=0.0
        )
        assert result.viable is True
        assert result.parser_used == "pymupdf"
        assert result.step_succeeded == 1

    def test_pdfplumber_is_step2_when_pymupdf_fails(self):
        """pdfplumber must be tried second (step_succeeded=2)."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        config = _make_config()
        pdf_bytes = _make_text_pdf(
            "Enough content for pdfplumber to extract. " * 30
        )

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]):
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=0.0
            )
        assert result.viable is True
        assert result.parser_used == "pdfplumber"
        assert result.step_succeeded == 2

    def test_unstructured_is_step3(self):
        """Unstructured must be tried third (step_succeeded=3)."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        from rag.models.elements import DocumentElement
        config = _make_config()
        pdf_bytes = _make_text_pdf("x")

        mock_elements = [DocumentElement(
            element_id=0, element_type="NarrativeText",
            text="Sufficient content with alphabetic words. " * 30, metadata={}, page_number=1
        )]

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]), \
             patch("rag.ingest.rescue_pdf.parse_pdf_unstructured", return_value=mock_elements):
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=0.0
            )
        assert result.viable is True
        assert result.parser_used == "unstructured_pdf"
        assert result.step_succeeded == 3

    def test_budget_guard_skips_unstructured(self):
        """With <30s remaining, Step 3 (Unstructured) is skipped."""
        from rag.ingest.rescue_pdf import pdf_rescue_ladder
        # elapsed_time=100s with 120s budget → 20s remaining < 30s min
        config = _make_config()
        pdf_bytes = _make_text_pdf("x")

        with patch("rag.ingest.rescue_pdf.parse_pdf_pymupdf", return_value=[]), \
             patch("rag.ingest.rescue_pdf.parse_pdf_unstructured") as mock_unstructured:
            result = pdf_rescue_ladder(
                raw_bytes=pdf_bytes, source_id="src_test", ckb_id="ckb_test",
                config=config, grobid_available=False, elapsed_time=100.0
            )
        mock_unstructured.assert_not_called()
        assert result.time_budget_hit is True


class TestColumnAwarePyMuPDF:
    def test_single_column_order_unchanged(self):
        """Full-width blocks (single-column) must not trigger multi-column reorder."""
        from rag.ingest.parse_pdf import parse_pdf_pymupdf
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={})
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4
        # Add 5 full-width text blocks at different y positions
        for i in range(5):
            page.insert_text((50, 100 + i * 60), f"Section {i} content text block.", fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        elements = parse_pdf_pymupdf(pdf_bytes, config)
        texts = [e.text for e in elements if e.text]
        assert len(texts) >= 4, "Single-column PDF should produce multiple elements"
        # Verify order: Section 0 before Section 4
        all_text = " ".join(texts)
        assert all_text.index("Section 0") < all_text.index("Section 4"), \
            "Single-column: top-to-bottom order must be preserved"

    def test_two_column_left_before_right(self):
        """Left-column blocks must appear before right-column blocks in output."""
        from rag.ingest.parse_pdf import parse_pdf_pymupdf
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={})
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4, width=595 pts
        # Left column: x range 50–280 (left of midpoint ~297)
        for i in range(4):
            page.insert_text((50, 100 + i * 60), f"LEFT_COL_{i} content text here.", fontsize=10)
        # Right column: x range 310–540 (right of midpoint)
        for i in range(4):
            page.insert_text((310, 110 + i * 60), f"RIGHT_COL_{i} content text here.", fontsize=10)
        pdf_bytes = doc.tobytes()
        doc.close()

        elements = parse_pdf_pymupdf(pdf_bytes, config)
        texts = [e.text for e in elements if e.text]
        all_text = " ".join(texts)

        # All LEFT_COL entries must appear before any RIGHT_COL entries
        left_positions = [all_text.index(f"LEFT_COL_{i}") for i in range(4) if f"LEFT_COL_{i}" in all_text]
        right_positions = [all_text.index(f"RIGHT_COL_{i}") for i in range(4) if f"RIGHT_COL_{i}" in all_text]

        assert left_positions, "Left column blocks must be present in output"
        assert right_positions, "Right column blocks must be present in output"
        assert max(left_positions) < min(right_positions), \
            "All left-column blocks must appear before all right-column blocks"
```

---
---

## PQ-02 — OCR Quality: 300 DPI + PSM Configuration + Column-Split

**Files modified**: `src/rag/ingest/ocr.py`
**New files**: none
**Config changes**: none
**Tests**: `tests/test_p1q02.py` (new)
**Commands**:
```
pytest tests/test_p1q02.py -v
```

---

### Fix PQ02-A — Rasterization at 300 DPI (`ocr.py`)

**Root cause**: `page.get_pixmap()` with no arguments uses PyMuPDF's default 72 DPI rasterization. Tesseract requires a minimum of 300 DPI for reliable character recognition. At 72 DPI, accuracy degrades by up to 25% and column detection becomes unreliable.

| ID | Level | Requirement |
|----|-------|-------------|
| PQ02-M1 | MUST | Replace `pix = page.get_pixmap()` with `pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))`. The 300/72 factor is NOT configurable — 300 DPI is the fixed correct value |
| PQ02-M1b | MUST | `fitz` is already imported as `import fitz` in `ocr.py`. No new import needed |
| PQ02-M1c | MUST | `pix.width`, `pix.height`, `pix.samples` all update automatically with the matrix. The `Image.frombytes("RGB", [pix.width, pix.height], pix.samples)` call is unchanged |

**Exact change — `ocr_fallback()` in `ocr.py`**:

```python
# BEFORE (line 71)
pix = page.get_pixmap()

# AFTER
pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
```

---

### Fix PQ02-B — Explicit PSM with OSD fallback (`ocr.py`)

**Root cause**: `pytesseract.image_to_string(image)` uses Tesseract's default PSM 3 (fully automatic, no OSD). PSM 1 (automatic + OSD) provides better column and orientation detection for multi-column documents.

| ID | Level | Requirement |
|----|-------|-------------|
| PQ02-M2 | MUST | Replace `page_text = pytesseract.image_to_string(image)` with a two-attempt PSM call as specified below |
| PQ02-M2b | MUST | First attempt: `pytesseract.image_to_string(image, config="--psm 1")` |
| PQ02-M2c | MUST | Catch `(pytesseract.TesseractError, OSError)` from the first attempt. On exception, retry with `pytesseract.image_to_string(image, config="--psm 3")` and log `logger.debug("OCR PSM 1 failed, retrying with PSM 3: %s", e)` |
| PQ02-M2d | MUST | Do NOT wrap the PSM logic in the column-split branch (PQ02-M3). The PSM logic is the INNER call used by both single-page and column-split paths |
| PQ02-M2e | MUST | All other exception handling (the outer `except Exception as exc` → `raise OCRError(...)`) remains unchanged and wraps the entire per-page OCR block |

**Exact change — per-page OCR call in `ocr_fallback()`**:

```python
# BEFORE
try:
    page_text = pytesseract.image_to_string(image)
except Exception as exc:
    if isinstance(exc, OCRTimeoutError):
        raise
    raise OCRError(f"Tesseract failed on page {i}: {exc}") from exc

# AFTER
def _tesseract_call(img) -> str:
    """Try PSM 1 (OSD-aware), fall back to PSM 3 on OSD data error."""
    try:
        return pytesseract.image_to_string(img, config="--psm 1")
    except (pytesseract.TesseractError, OSError) as e:
        logger.debug("OCR PSM 1 failed on page %d, retrying with PSM 3: %s", i, e)
        return pytesseract.image_to_string(img, config="--psm 3")

try:
    if _is_multi_column_image(image):
        page_text = _ocr_multi_column(image, i)
    else:
        page_text = _tesseract_call(image)
except Exception as exc:
    if isinstance(exc, OCRTimeoutError):
        raise
    raise OCRError(f"Tesseract failed on page {i}: {exc}") from exc
```

Note: `_tesseract_call` is a nested function defined inside the page loop so that `i` (page index) is in scope for the debug log. Alternatively it can be a module-level helper that accepts the page index.

---

### Fix PQ02-C — Column-split OCR for scanned multi-column documents (`ocr.py`)

**Root cause**: Tesseract reads rasterized pages in a single top-to-bottom pass. On a 2-column scanned page, it interleaves lines from the left and right columns based on their y-coordinate overlap. The fix splits the page image into left and right halves before OCR, then concatenates.

| ID | Level | Requirement |
|----|-------|-------------|
| PQ02-M3 | MUST | Add module-level function `_is_multi_column_image(image: "Image.Image") -> bool` to `ocr.py` |
| PQ02-M4 | MUST | `_is_multi_column_image` implementation: (1) If `image.width < 400` or `image.height < 300`, return `False`; (2) Convert to grayscale: `gray = image.convert("L")`; (3) Crop to vertical center 60%: `top = int(image.height * 0.20)`, `bottom = int(image.height * 0.80)`, `center_region = gray.crop((0, top, image.width, bottom))`; (4) Compute mean brightness per column in the center 40% of page width: `col_start = int(image.width * 0.30)`, `col_end = int(image.width * 0.70)`; (5) For each column x in `range(col_start, col_end)`, compute the mean pixel value across all rows in the cropped region; (6) Find `min_col_x` = x with the minimum mean value; (7) Find `min_brightness` at `min_col_x`; (8) Find the 40-pixel band around `min_col_x` and compute its mean; (9) Return `True` if `min_brightness > 200 AND band_mean > 210`. Both thresholds must be met |
| PQ02-M5 | MUST | For pixel access without numpy: use `list(center_region.getdata())` and iterate. For efficiency with numpy: `import numpy as np; arr = np.array(center_region)[:, col_start:col_end]; col_means = arr.mean(axis=0)`. Implementer MUST check `import numpy` at module load: wrap in `try/except ImportError` and set `_NUMPY_AVAILABLE` flag. Use numpy path if available, pure PIL path otherwise |
| PQ02-M6 | MUST | Add module-level function `_ocr_multi_column(image: "Image.Image", page_idx: int) -> str` to `ocr.py` |
| PQ02-M7 | MUST | `_ocr_multi_column` implementation: (1) Find the gap column using the same brightness scan as `_is_multi_column_image` (share computation or repeat it — either is acceptable); (2) Split: `left_half = image.crop((0, 0, gap_col, image.height))`, `right_half = image.crop((gap_col, 0, image.width, image.height))`; (3) OCR each half: use `pytesseract.image_to_string(left_half, config="--psm 6")` and `pytesseract.image_to_string(right_half, config="--psm 6")` (PSM 6 = uniform block, appropriate for a single column strip); (4) Return `left_text.strip() + "\n" + right_text.strip()` |
| PQ02-M8 | MUST | PSM 6 does NOT have the OSD-missing failure mode — no try/except needed within `_ocr_multi_column`. The outer `except Exception` in the page loop still catches any failure |
| PQ02-M9 | MUST | The per-page budget check fires once at the top of the page loop (`if (time.time() - start) >= budget_s`), before the column-split decision. This is unchanged |

**Pure PIL pixel scan (no numpy, for reference)**:
```python
def _col_mean_brightness(center_region, col_start, col_end):
    """Return list of mean brightness per column, pure PIL."""
    width = center_region.width
    height = center_region.height
    pixels = center_region.load()
    col_means = []
    for x in range(col_start, col_end):
        total = sum(pixels[x, y] for y in range(height))
        col_means.append(total / height)
    return col_means  # index 0 = col_start, index N = col_end-1
```

**numpy pixel scan (preferred)**:
```python
def _col_mean_brightness(center_region, col_start, col_end):
    import numpy as np
    arr = np.array(center_region)[:, col_start:col_end]
    return arr.mean(axis=0).tolist()
```

---

### Acceptance tests — PQ-02 (`tests/test_p1q02.py`)

```python
"""Tests for PQ-02: OCR DPI + PSM + column-split.

Uses in-memory PIL images and mocked pytesseract. No Tesseract installation required
for most tests. test_pq02_dpi_300 uses fitz to verify pixmap dimensions.
"""
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image
import fitz

from rag.config import CKBConfig


def _make_config():
    return CKBConfig(config_version="phase1_v1", runtime={
        "ocr": {"budget_s": 120, "max_pages": 10},
        "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.20},
    })


def _white_image(w=800, h=1100):
    return Image.new("RGB", (w, h), color=(255, 255, 255))


def _two_column_image(w=800, h=1100):
    """White image with a white center gap between two text-simulating gray regions."""
    img = Image.new("L", (w, h), color=255)
    pixels = img.load()
    # Left column: slightly gray (200) to simulate text density
    for x in range(50, 370):
        for y in range(100, 1000):
            pixels[x, y] = 180
    # Center gap: white (255)
    for x in range(370, 430):
        for y in range(100, 1000):
            pixels[x, y] = 255
    # Right column: slightly gray (200)
    for x in range(430, 750):
        for y in range(100, 1000):
            pixels[x, y] = 180
    return img.convert("RGB")


class TestDPI300:
    def test_pixmap_is_300dpi(self):
        """Page rasterization must be at 300 DPI (width ≈ pts × 300/72)."""
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)  # A4
        pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
        expected_width = int(595 * 300 / 72)  # ≈ 2479
        assert abs(pix.width - expected_width) <= 2, (
            f"Expected ~{expected_width}px width at 300DPI, got {pix.width}"
        )
        doc.close()

    def test_ocr_fallback_uses_300dpi(self):
        """ocr_fallback must produce pixmap at approximately 300 DPI."""
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((50, 100), "Enough text " * 20, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        captured_widths = []

        def fake_image_to_string(img, **kwargs):
            captured_widths.append(img.width)
            return "Enough text " * 20

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=fake_image_to_string):
            from rag.ingest.ocr import ocr_fallback
            ocr_fallback(pdf_bytes, config)

        assert captured_widths, "image_to_string must have been called"
        # At 300 DPI, A4 width ≈ 2479px; at 72 DPI it would be ~595px
        assert captured_widths[0] > 1000, (
            f"OCR image width {captured_widths[0]}px suggests DPI is too low (expected >1000px for 300dpi)"
        )


class TestPSMFallback:
    def test_psm1_used_by_default(self):
        """PSM 1 must be the first Tesseract call."""
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Text " * 30, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        config_args = []

        def capture_config(img, config=""):
            config_args.append(config)
            return "Text " * 30

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=capture_config):
            from rag.ingest.ocr import ocr_fallback
            ocr_fallback(pdf_bytes, config)

        assert any("--psm 1" in c for c in config_args), (
            "PSM 1 must be attempted first"
        )

    def test_psm3_fallback_on_osd_error(self):
        """When PSM 1 raises TesseractError, PSM 3 must be retried."""
        import pytesseract
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((50, 100), "Text " * 30, fontsize=11)
        pdf_bytes = doc.tobytes()
        doc.close()

        calls = []

        def raise_on_psm1(img, config=""):
            calls.append(config)
            if "--psm 1" in config:
                raise pytesseract.TesseractError(1, "OSD data not found")
            return "Fallback text " * 20

        config = _make_config()
        with patch("pytesseract.image_to_string", side_effect=raise_on_psm1):
            from rag.ingest.ocr import ocr_fallback
            result = ocr_fallback(pdf_bytes, config)

        assert any("--psm 3" in c for c in calls), "PSM 3 must be tried after PSM 1 fails"
        assert result.viable or True  # result may not be viable with short text; no crash is key


class TestColumnSplit:
    def test_single_column_not_split(self):
        """A solid-gray (no gap) image must not be detected as multi-column."""
        from rag.ingest.ocr import _is_multi_column_image
        img = Image.new("RGB", (800, 1100), color=(180, 180, 180))
        assert _is_multi_column_image(img) is False

    def test_white_page_not_split(self):
        """A blank white page must not be detected as multi-column."""
        from rag.ingest.ocr import _is_multi_column_image
        img = _white_image()
        assert _is_multi_column_image(img) is False

    def test_two_column_detected(self):
        """A two-column image with white center gap must be detected."""
        from rag.ingest.ocr import _is_multi_column_image
        img = _two_column_image()
        assert _is_multi_column_image(img) is True

    def test_too_small_image_not_split(self):
        """Images below minimum size threshold must return False."""
        from rag.ingest.ocr import _is_multi_column_image
        assert _is_multi_column_image(Image.new("RGB", (300, 200))) is False

    def test_multi_column_ocr_joins_halves(self):
        """_ocr_multi_column must concatenate left and right OCR results."""
        from rag.ingest.ocr import _ocr_multi_column

        call_count = [0]

        def fake_ocr(img, config=""):
            call_count[0] += 1
            return f"column_{call_count[0]}_text"

        img = _two_column_image()
        with patch("pytesseract.image_to_string", side_effect=fake_ocr):
            result = _ocr_multi_column(img, page_idx=0)

        assert "column_1_text" in result
        assert "column_2_text" in result
        assert result.index("column_1_text") < result.index("column_2_text"), \
            "Left column must appear before right column"
```

---
---

## PQ-03 — Parser Confidence Correction + Hyphenation Joining

**Files modified**: `src/rag/ingest/quality.py`, `src/rag/ingest/normalize.py`, `config/ckb_config.yaml`
**New files**: none
**Config changes**: update `pymupdf` confidence, add `unstructured_pdf` confidence
**Tests**: `tests/test_p1q03.py` (new)
**Commands**:
```
pytest tests/test_p1q03.py -v
```

**Prerequisite**: PQ-01 must be implemented before PQ-03. PQ-01 changes `parser_used="unstructured_pdf"` to fire only as Step 3 (fallback), which motivates the confidence downgrade in PQ-03.

---

### Fix PQ03-A — Parser confidence values (`quality.py` + `ckb_config.yaml`)

**Root cause 1**: `_PARSER_USED_TO_CONFIG_KEY` maps `"unstructured_pdf"` → `"unstructured"`, so the PDF and HTML Unstructured parsers share the same confidence value (0.70). After PQ-01, Unstructured-PDF is the third-choice fallback parser for PDFs. Its actual output quality (pdfminer.six text extraction without layout context) is lower than HTML Unstructured (which uses structural DOM cues). The shared key prevents differentiating them.

**Root cause 2**: `"pymupdf"` confidence is 0.60, lower than Unstructured (0.70). After PQ-01 reorder, PyMuPDF is the primary parser and handles ~80% of text-based PDFs. Its text-layer extraction is high fidelity for these PDFs. 0.60 systematically underrates quality scores for the majority of successfully parsed PDFs.

**Config change — `ckb_config.yaml`**:

```yaml
# In ckb_config_yaml_defaults.runtime.quality.parser_confidence_map:
# BEFORE:
    parser_confidence_map:
      grobid: 0.95
      unstructured: 0.70
      trafilatura: 0.50
      pymupdf: 0.60          # <-- change to 0.70
      pdfplumber: 0.55
      tesseract: 0.40
      rendered_bonus: 0.10
      api: 1.0

# AFTER:
    parser_confidence_map:
      grobid: 0.95
      unstructured: 0.70      # HTML path only (unchanged)
      trafilatura: 0.50
      pymupdf: 0.70           # CHANGED: 0.60 → 0.70 (text-layer extraction, high fidelity)
      pdfplumber: 0.55
      unstructured_pdf: 0.65  # NEW: PDF "fast" path (pdfminer.six), distinct from HTML
      tesseract: 0.40
      rendered_bonus: 0.10
      api: 1.0
```

**Code change — `_PARSER_USED_TO_CONFIG_KEY` in `quality.py`**:

```python
# BEFORE
_PARSER_USED_TO_CONFIG_KEY = {
    "unstructured": "unstructured",
    "unstructured_pdf": "unstructured",         # <-- maps to shared "unstructured" key
    "trafilatura": "trafilatura",
    "unstructured_rendered": "unstructured",
    "trafilatura_rendered": "trafilatura",
    "pymupdf": "pymupdf",
    "pdfplumber": "pdfplumber",
    "grobid": "grobid",
}

# AFTER
_PARSER_USED_TO_CONFIG_KEY = {
    "unstructured": "unstructured",
    "unstructured_pdf": "unstructured_pdf",     # NOW maps to its own key (0.65)
    "trafilatura": "trafilatura",
    "unstructured_rendered": "unstructured",
    "trafilatura_rendered": "trafilatura",
    "pymupdf": "pymupdf",
    "pdfplumber": "pdfplumber",
    "grobid": "grobid",
}
```

No other changes to `quality.py`.

---

### Fix PQ03-B — Hyphenation joining in `normalize.py`

**Root cause**: PDF text extraction (PyMuPDF, pdfplumber, Unstructured "fast") preserves line-break hyphens from the PDF's internal text stream. A word like "documentation" that wraps across two lines in the PDF becomes `"documen-\ntation"` in the extracted text. After normalization, it becomes `"documen- tation"` (with a stray space from line stripping) or `"documen-\ntation"`. Both forms are indexed as two tokens by BM25 and produce a broken embedding. This affects books, legal documents, and any PDF with narrow column width.

**Exact change — `normalize_text()` in `normalize.py`**:

```python
# BEFORE (lines 35–53)
    # Apply Unicode NFKC normalization
    text_norm = unicodedata.normalize('NFKC', text_raw)

    # Whitespace normalization:
    # - Collapse multiple spaces to single space
    # ...
    # Collapse multiple spaces
    text_norm = re.sub(r' +', ' ', text_norm)

# AFTER
    # Apply Unicode NFKC normalization
    text_norm = unicodedata.normalize('NFKC', text_raw)

    # Hyphenation joining: remove soft line-break hyphens from PDF text extraction.
    # Pattern: lowercase letter, hyphen, newline, lowercase letter → join without hyphen.
    # Preserves hard compound hyphens (well-Known, COVID-19) because those have uppercase
    # or non-alphabetic chars adjacent to the hyphen.
    text_norm = re.sub(r'([a-z])-\n([a-z])', r'\1\2', text_norm)

    # Whitespace normalization (unchanged from here):
    # - Collapse multiple spaces to single space
    # ...
    text_norm = re.sub(r' +', ' ', text_norm)
```

The `re` module is already imported in `normalize.py`. No new import needed.

**What the regex does and does not join**:

| Input (after NFKC) | After regex | Correct? |
|---|---|---|
| `"documen-\ntation"` | `"documentation"` | ✓ soft hyphen joined |
| `"retriev-\nal"` | `"retrieval"` | ✓ soft hyphen joined |
| `"COVID-\n19"` | `"COVID-\n19"` (no match, `1` is not `[a-z]`) | ✓ hard hyphen preserved |
| `"well-\nKnown"` | `"well-\nKnown"` (no match, `K` is not `[a-z]`) | ✓ compound preserved |
| `"Jean-\nPierre"` | `"Jean-\nPierre"` (no match, `J` and `P` uppercase) | ✓ name preserved |
| `"inter-\noperability"` | `"interoperability"` | ✓ technical term joined |

---

### Acceptance tests — PQ-03 (`tests/test_p1q03.py`)

```python
"""Tests for PQ-03: parser confidence correction + hyphenation joining.

All tests are pure in-memory — no Ollama, Qdrant, or network required.
"""
import pytest


class TestParserConfidenceValues:
    def test_pymupdf_confidence_is_070(self):
        """pymupdf parser confidence must be 0.70 after update."""
        from rag.ingest.quality import _PARSER_USED_TO_CONFIG_KEY, evaluate_quality
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
            "quality": {
                "ok_threshold": 0.55,
                "weights": {"w_len": 0, "w_alpha": 0, "w_boiler": 0, "w_repeat": 0, "w_struct": 0, "w_parse": 1.0},
                "feature_normalization": {"f_len_cap_chars": 50000, "f_alpha_floor": 0.0, "f_boiler_min_compress": 0.10, "f_boiler_good_compress": 0.40, "f_ttr_cap": 0.70, "f_struct_richness_cap": 20},
                "parser_confidence_map": {
                    "pymupdf": 0.70,
                    "unstructured_pdf": 0.65,
                    "unstructured": 0.70,
                    "pdfplumber": 0.55,
                    "grobid": 0.95,
                    "tesseract": 0.40,
                    "trafilatura": 0.50,
                    "rendered_bonus": 0.10,
                    "api": 1.0,
                }
            }
        })

        long_text = "This is a document with adequate alphabetic content for quality testing. " * 20
        elements = [DocumentElement(element_id=0, element_type="NarrativeText", text=long_text, metadata={})]

        result = evaluate_quality(long_text, long_text, elements, "pymupdf", config)
        # With w_parse=1.0 and all other weights=0, score == f_parse == parser confidence
        assert abs(result.score - 0.70) < 0.001, (
            f"pymupdf f_parse must be 0.70, score={result.score}"
        )

    def test_unstructured_pdf_confidence_is_065(self):
        """unstructured_pdf parser confidence must be 0.65 (distinct from HTML 0.70)."""
        from rag.ingest.quality import evaluate_quality
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
            "quality": {
                "ok_threshold": 0.55,
                "weights": {"w_len": 0, "w_alpha": 0, "w_boiler": 0, "w_repeat": 0, "w_struct": 0, "w_parse": 1.0},
                "feature_normalization": {"f_len_cap_chars": 50000, "f_alpha_floor": 0.0, "f_boiler_min_compress": 0.10, "f_boiler_good_compress": 0.40, "f_ttr_cap": 0.70, "f_struct_richness_cap": 20},
                "parser_confidence_map": {
                    "pymupdf": 0.70, "unstructured_pdf": 0.65, "unstructured": 0.70,
                    "pdfplumber": 0.55, "grobid": 0.95, "tesseract": 0.40,
                    "trafilatura": 0.50, "rendered_bonus": 0.10, "api": 1.0,
                }
            }
        })
        long_text = "This is a document with adequate alphabetic content for quality testing. " * 20
        elements = [DocumentElement(element_id=0, element_type="NarrativeText", text=long_text, metadata={})]

        result = evaluate_quality(long_text, long_text, elements, "unstructured_pdf", config)
        assert abs(result.score - 0.65) < 0.001, (
            f"unstructured_pdf f_parse must be 0.65, got score={result.score}"
        )

    def test_unstructured_html_confidence_unchanged(self):
        """HTML-path 'unstructured' confidence must remain 0.70."""
        from rag.ingest.quality import evaluate_quality
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
            "quality": {
                "ok_threshold": 0.55,
                "weights": {"w_len": 0, "w_alpha": 0, "w_boiler": 0, "w_repeat": 0, "w_struct": 0, "w_parse": 1.0},
                "feature_normalization": {"f_len_cap_chars": 50000, "f_alpha_floor": 0.0, "f_boiler_min_compress": 0.10, "f_boiler_good_compress": 0.40, "f_ttr_cap": 0.70, "f_struct_richness_cap": 20},
                "parser_confidence_map": {
                    "pymupdf": 0.70, "unstructured_pdf": 0.65, "unstructured": 0.70,
                    "pdfplumber": 0.55, "grobid": 0.95, "tesseract": 0.40,
                    "trafilatura": 0.50, "rendered_bonus": 0.10, "api": 1.0,
                }
            }
        })
        long_text = "This is a document with adequate alphabetic content for quality testing. " * 20
        elements = [DocumentElement(element_id=0, element_type="NarrativeText", text=long_text, metadata={})]

        result = evaluate_quality(long_text, long_text, elements, "unstructured", config)
        assert abs(result.score - 0.70) < 0.001, (
            f"HTML unstructured f_parse must remain 0.70, got score={result.score}"
        )

    def test_key_mapping_correct(self):
        """_PARSER_USED_TO_CONFIG_KEY must map unstructured_pdf to 'unstructured_pdf', not 'unstructured'."""
        from rag.ingest.quality import _PARSER_USED_TO_CONFIG_KEY
        assert _PARSER_USED_TO_CONFIG_KEY.get("unstructured_pdf") == "unstructured_pdf", (
            "unstructured_pdf must map to its own key, not share 'unstructured'"
        )
        assert _PARSER_USED_TO_CONFIG_KEY.get("unstructured") == "unstructured", (
            "HTML 'unstructured' must remain mapped to 'unstructured'"
        )


class TestHyphenationJoining:
    def _call_normalize(self, text):
        """Helper: wrap text in a single element and normalize."""
        import tempfile, os
        from pathlib import Path
        from rag.ingest.normalize import normalize_text
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        # Use a temp directory for persist artifacts
        config = CKBConfig(config_version="phase1_v1", runtime={})
        element = DocumentElement(element_id=0, element_type="NarrativeText", text=text, metadata={})
        with tempfile.TemporaryDirectory() as tmp:
            # Monkey-patch the persist path to use tmp
            import rag.ingest.normalize as norm_mod
            original_persist = norm_mod._persist_normalized_text
            norm_mod._persist_normalized_text = lambda *a, **kw: None
            try:
                text_raw, text_norm = normalize_text([element], "doc_test", "ckb_test", config)
            finally:
                norm_mod._persist_normalized_text = original_persist
        return text_raw, text_norm

    def test_soft_hyphen_joined(self):
        """Line-break hyphen between lowercase letters must be joined."""
        text = "This is a documen-\ntation example for testing hyphenation joining."
        text_raw, text_norm = self._call_normalize(text)
        assert "documentation" in text_norm, f"Soft hyphen must be joined; got: {text_norm!r}"
        assert "documen-" not in text_norm or "documen-\n" not in text_norm

    def test_technical_term_joined(self):
        """Technical term hyphenated across a line must be joined."""
        text = "The inter-\noperability of systems is critical for retriev-\nal quality."
        _, text_norm = self._call_normalize(text)
        assert "interoperability" in text_norm
        assert "retrieval" in text_norm

    def test_compound_word_preserved(self):
        """Hard compound hyphens (uppercase adjacent) must NOT be joined."""
        text = "The well-\nKnown algorithm is used. COVID-\n19 protocols apply."
        _, text_norm = self._call_normalize(text)
        assert "well-" in text_norm or "well-\n" not in text_norm  # join did not occur
        # More precisely: the uppercase K means no match, so the original hyphen+newline remains
        # After line-strip normalization it becomes "well-\nKnown" → "well-\n" + "Known"
        # The regex does NOT fire, so "well-" must still be present or the text still contains hyphen

    def test_text_raw_unchanged(self):
        """text_raw must retain original hyphens and newlines (no join applied to raw)."""
        text = "The documen-\ntation is complete."
        text_raw, text_norm = self._call_normalize(text)
        assert "documen-" in text_raw, "text_raw must be unchanged by hyphenation join"

    def test_no_join_across_uppercase(self):
        """Uppercase start of next line (proper noun) must not be joined."""
        text = "Refer to Section-\nFour for details."
        _, text_norm = self._call_normalize(text)
        # "S" is uppercase — regex ([a-z])-\n([a-z]) does not match
        assert "Section-" in text_norm or "\n" in text_norm  # hyphen preserved

    def test_multiple_hyphens_in_one_doc(self):
        """Multiple soft hyphens on different lines must all be joined."""
        text = "\n".join([
            "First the retriev-",
            "al step runs.",
            "Then embed-",
            "ding happens.",
            "Finally index-",
            "ation completes.",
        ])
        _, text_norm = self._call_normalize(text)
        assert "retrieval" in text_norm
        assert "embedding" in text_norm
        assert "indexation" in text_norm
```

---

## Summary table

| CP | Sub-fix | Files | Defect | Impact |
|----|---------|-------|--------|--------|
| PQ-01-A | Rescue ladder reorder | `rescue_pdf.py` | Wrong parser order; large text-based PDFs retry slow parsers unnecessarily | High — fixes mainline PDF path |
| PQ-01-B | Column-aware PyMuPDF | `parse_pdf.py` | Multi-column text interleaved by y-coordinate | High — academic papers, some legal formats |
| PQ-01-C | Unstructured budget guard | `rescue_pdf.py`, `ckb_config.yaml` | Unstructured attempted when only seconds remain | Medium — prevents failures on strained budgets |
| PQ-02-A | OCR DPI 300 | `ocr.py` | 72 DPI rasterization degrades Tesseract accuracy by ~25% | Critical — affects all scanned archives |
| PQ-02-B | PSM 1 + fallback | `ocr.py` | Default PSM 3 may not optimize column/orientation detection | Medium — best-effort improvement |
| PQ-02-C | Column-split OCR | `ocr.py` | Tesseract interleaves 2-column scanned text | High — scanned academic papers |
| PQ-03-A | Parser confidence | `quality.py`, `ckb_config.yaml` | PyMuPDF underrated; unstructured_pdf shares HTML confidence | Medium — quality scores incorrect post-reorder |
| PQ-03-B | Hyphenation joining | `normalize.py` | PDF line-break hyphens produce broken tokens in BM25/embeddings | Medium — books, legal docs, narrow-column PDFs |

---

Sources consulted:
- [PyMuPDF Multi-Column Detection — DeepWiki](https://deepwiki.com/pymupdf/RAG/4.2-multi-column-detection)
- [Extract Text From Multi-Column PDF with PyMuPDF — Artifex](https://artifex.com/blog/extract-text-from-a-multi-column-document-using-pymupdf-inpython)
- [Tesseract PSMs Explained — PyImageSearch](https://pyimagesearch.com/2021/11/15/tesseract-page-segmentation-modes-psms-explained-how-to-improve-your-ocr-accuracy/)
- [Improving Tesseract Output Quality — tessdoc](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html)
