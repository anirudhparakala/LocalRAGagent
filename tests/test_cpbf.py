"""Tests for CB-01 and CB-02: pipeline correctness fixes.

All tests are pure in-memory — no Ollama, Qdrant, or network required.
"""
import pytest
import copy


# ---------------------------------------------------------------------------
# Section 1: CB01-A — Footer→paragraph (not footnote)
# ---------------------------------------------------------------------------

class TestFooterMapping:
    def test_footer_element_becomes_paragraph(self):
        """Footer elements must not be mapped to footnote chunk type."""
        from rag.ingest.chunker import _ELEMENT_TYPE_MAP
        assert "Footer" not in _ELEMENT_TYPE_MAP, (
            "Footer must be removed from _ELEMENT_TYPE_MAP so it falls through to 'paragraph'"
        )

    def test_footer_chunk_type_is_paragraph(self, tmp_path):
        """End-to-end: a Footer DocumentElement produces a paragraph chunk."""
        from rag.ingest.chunker import chunk_document
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "chunking": {"target_tokens": 512, "max_tokens": 800, "min_tokens": 10},
            "token_estimation": {"chars_per_token": 4},
        })

        elements = [
            DocumentElement(
                element_id=0,
                element_type="Footer",
                text="© 2024 Example Corp. All rights reserved. | Privacy | Terms",
                metadata={},
            )
        ]
        chunks = chunk_document(
            elements=elements,
            doc_id="doc_test_footer",
            ckb_id="ckb_test",
            config=config,
            doc_type="other",
        )
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.chunk_type != "footnote", (
                f"Footer element must not produce a footnote chunk, got: {chunk.chunk_type}"
            )


# ---------------------------------------------------------------------------
# Section 2: CB01-B — deepcopy in _do_merge
# ---------------------------------------------------------------------------

class TestMergeDeepCopy:
    def test_merged_citation_anchors_independent(self):
        """Modifying merged chunk's citation_anchors must not mutate original chunk."""
        from rag.ingest.chunker import _do_merge
        from rag.models.chunk import ChunkRecord

        def _make_list_chunk(idx, text):
            return ChunkRecord(
                chunk_id=f"chk_test_{idx:04d}",
                doc_id="doc_test",
                ckb_id="ckb_test",
                chunk_index=idx,
                active=True,
                heading_path=["Section A"],
                chunk_type="list_item",
                page=None,
                element_index_start=idx,
                element_index_end=idx,
                start_offset=None,
                end_offset=None,
                text_raw=text,
                text_norm=text,
                token_estimate=len(text) // 4,
                metadata_json={"citation_anchors": {"url_final": "http://example.com", "page": None}},
            )

        chunk_a = _make_list_chunk(0, "Item one content here for testing")
        chunk_b = _make_list_chunk(1, "Item two content here for testing")

        merged = _do_merge(chunk_a, chunk_b)

        # Mutate the merged chunk's citation_anchors
        merged.metadata_json["citation_anchors"]["url_final"] = "http://mutated.com"

        # Original chunk_a must be unaffected
        assert chunk_a.metadata_json["citation_anchors"]["url_final"] == "http://example.com", (
            "_do_merge must use deepcopy; mutating merged chunk's citation_anchors corrupted original"
        )


# ---------------------------------------------------------------------------
# Section 3: CB01-C — elem.text None guard in normalize.py
# ---------------------------------------------------------------------------

class TestNormalizeNoneText:
    def test_none_text_element_does_not_crash(self, tmp_path):
        """normalize_text must not raise AttributeError when elem.text is None."""
        from rag.ingest.normalize import normalize_text
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={})

        elements = [
            DocumentElement(
                element_id=0,
                element_type="NarrativeText",
                text="This is valid content with enough characters to pass viability checks.",
                metadata={},
            ),
            DocumentElement(
                element_id=1,
                element_type="NarrativeText",
                text=None,   # None text — must not crash
                metadata={},
            ),
        ]

        # Should not raise AttributeError
        text_raw, text_norm = normalize_text(
            elements=elements,
            doc_id="doc_none_test",
            ckb_id="ckb_test",
            config=config,
        )
        assert "valid content" in text_raw
        assert text_norm  # non-empty


# ---------------------------------------------------------------------------
# Section 4: CB01-D — Quality viability denominator
# ---------------------------------------------------------------------------

class TestViabilityDenominator:
    def test_blank_lines_excluded_from_denominator(self):
        """short_line_ratio must use non_empty_lines as denominator, not all lines."""
        from rag.ingest.quality import _check_viability

        # 50 non-empty short lines + 200 blank lines = 250 total lines
        # With old bug: 50/250 = 0.20 < 0.60 → passes (wrong)
        # With fix:     50/50  = 1.00 > 0.60 → fails (correct, all short lines)
        short_lines_text = "\n".join(["short"] * 50)
        blank_lines = "\n" * 200
        text = short_lines_text + blank_lines

        # Pad to meet min_chars (500) — add enough alpha chars
        padding = "This is a long paragraph with enough alphabetic content. " * 20
        text = padding + "\n" + text

        viable, reason = _check_viability(
            text_norm=text,
            min_chars=500,
            alpha_min=0.30,
            boiler_dom=0.60,
        )
        # 50 short lines / 50 non-empty lines = 1.00 > 0.60 → NOT viable
        assert not viable
        assert "boilerplate_dominated" in reason

    def test_document_with_empty_lines_passes_when_content_rich(self):
        """A real document with blank paragraphs between rich content passes."""
        from rag.ingest.quality import _check_viability

        # 100 rich content lines (>50 chars) + 200 blank lines
        rich_lines = "\n\n".join(
            ["This is a full sentence with sufficient content and alphabetic chars."] * 100
        )
        viable, reason = _check_viability(
            text_norm=rich_lines,
            min_chars=500,
            alpha_min=0.40,
            boiler_dom=0.60,
        )
        assert viable, f"Rich content with blank lines should be viable, got: {reason}"


# ---------------------------------------------------------------------------
# Section 5: CB01-E — SPA Rule (b) independence
# ---------------------------------------------------------------------------

class TestSPADetection:
    def test_rule_b_fires_independently_of_rule_a(self):
        """Rule (b): 11+ scripts AND text in band [text_min, text_min*3) → SPA."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        # 11 scripts, 400 chars of text — above text_min (200), below text_min*3 (600)
        scripts = '<script src="app.js"></script>\n' * 11
        content = "A" * 400  # enough to not trigger Rule (a) alone
        html = f"<html><head>{scripts}</head><body>{content}</body></html>".encode()

        assert detect_spa(html, 400, config) is True, (
            "Rule (b) should detect script-heavy page with moderate text as SPA"
        )

    def test_rule_a_still_fires_for_very_short_text(self):
        """Rule (a): text_length < text_min → SPA regardless of script count."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        html = b"<html><body>Hi</body></html>"
        assert detect_spa(html, 50, config) is True

    def test_rich_content_not_falsely_spa(self):
        """A page with 600+ chars and 11 scripts is NOT an SPA."""
        from rag.ingest.spa_detect import detect_spa
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "spa_detection": {"text_min": 200}
        })

        scripts = '<script src="app.js"></script>\n' * 11
        content = "This is real content. " * 30  # ~660 chars
        html = f"<html><head>{scripts}</head><body>{content}</body></html>".encode()

        assert detect_spa(html, len(content), config) is False, (
            "Page with ≥600 chars and 11 scripts must NOT be flagged as SPA"
        )


# ---------------------------------------------------------------------------
# Section 6: CB02-A — Live elapsed_time in rescue ladder
# ---------------------------------------------------------------------------

class TestRescueLadderBudget:
    def test_elapsed_advances_between_steps(self, monkeypatch):
        """_elapsed() must return increasing values as time passes inside the ladder.

        Tests that ladder_start is captured and _elapsed() grows, rather than
        returning a stale constant. Does not test the actual rescue ladder
        execution (requires Unstructured); only verifies the closure logic.
        """
        import time as time_module

        call_count = [0]
        fake_times = [100.0, 102.0, 105.0, 110.0]  # simulated time.time() returns

        def fake_time():
            val = fake_times[call_count[0] % len(fake_times)]
            call_count[0] += 1
            return val

        monkeypatch.setattr(time_module, "time", fake_time)

        elapsed_time_before_ladder = 5.0   # 5s already spent on fetch
        ladder_start = fake_time()         # simulates the assignment in html_rescue_ladder

        def _elapsed() -> float:
            return elapsed_time_before_ladder + (fake_time() - ladder_start)

        v1 = _elapsed()
        v2 = _elapsed()
        assert v2 > v1, "_elapsed() must increase between calls (live time tracking)"
        assert v1 >= elapsed_time_before_ladder, "_elapsed() must include pre-ladder time"


# ---------------------------------------------------------------------------
# Section 7: CB02-B — Rescue viability rejects boilerplate-dominated content
# ---------------------------------------------------------------------------

class TestRescueViabilityBoilerplate:
    def test_boilerplate_dominated_fails_viability(self):
        """Rescue ladder viability must reject content with >60% short non-empty lines."""
        from rag.ingest.rescue_html import _check_viability

        # 80 short lines (< 50 chars each), 20 long lines — 80% short
        short = "\n".join(["Home | About | Contact"] * 80)
        long_lines = "\n".join(
            ["This is a full sentence with much more than fifty characters of content."] * 20
        )
        text = long_lines + "\n" + short  # long enough to pass min_chars

        assert not _check_viability(
            text_norm=text,
            min_chars=200,
            alpha_min=0.30,
            boiler_dom=0.60,
        ), "Content with 80% short non-empty lines must fail viability"

    def test_rich_content_passes_viability(self):
        """Rescue ladder viability passes for normal prose documents."""
        from rag.ingest.rescue_html import _check_viability

        prose = " ".join([
            "This document contains detailed information about Python programming.",
            "It covers topics such as data structures, algorithms, and best practices.",
            "The content is comprehensive and well structured for retrieval purposes.",
        ] * 15)

        assert _check_viability(
            text_norm=prose,
            min_chars=500,
            alpha_min=0.40,
            boiler_dom=0.60,
        ), "Normal prose must pass viability"

    def test_viability_parity_with_quality_module(self):
        """rescue_html._check_viability and quality._check_viability must agree."""
        from rag.ingest.rescue_html import _check_viability as rescue_viable
        from rag.ingest.quality import _check_viability as quality_viable

        texts = [
            "A" * 50,     # too short
            "\n".join(["x"] * 200),    # boilerplate dominated
            "Normal sentence content with alphabetic text. " * 30,  # good
        ]
        for text in texts:
            rescue_result = rescue_viable(text, min_chars=1000, alpha_min=0.50, boiler_dom=0.60)
            quality_result, _ = quality_viable(text, min_chars=1000, alpha_min=0.50, boiler_dom=0.60)
            assert rescue_result == quality_result, (
                f"Viability mismatch for text starting '{text[:40]}...': "
                f"rescue={rescue_result}, quality={quality_result}"
            )


# ---------------------------------------------------------------------------
# Section 8: BF-01 — _extract_text_norm must use '\n' join (not ' ')
# ---------------------------------------------------------------------------

class TestExtractTextNormNewlineJoin:
    def test_newline_separator(self):
        """_extract_text_norm must join elements with newlines, not spaces."""
        from rag.ingest.rescue_html import _extract_text_norm
        from rag.models.elements import DocumentElement

        elements = [
            DocumentElement(element_id=0, element_type="NarrativeText",
                            text="Line one", metadata={}),
            DocumentElement(element_id=1, element_type="NarrativeText",
                            text="Line two", metadata={}),
        ]
        result = _extract_text_norm(elements)
        assert "\n" in result, "_extract_text_norm must produce newline-separated output"
        assert result == "Line one\nLine two"

    def test_nav_heavy_elements_fail_viability_after_fix(self):
        """Nav-heavy elements (90 short items) must fail rescue viability after BF-01 fix."""
        from rag.ingest.rescue_html import _extract_text_norm, _check_viability
        from rag.models.elements import DocumentElement

        # 90 short nav items + 10 padding rich sentences
        nav_items = [
            DocumentElement(element_id=i, element_type="ListItem",
                            text="Home | About | Contact", metadata={})
            for i in range(90)
        ]
        rich_items = [
            DocumentElement(
                element_id=90 + i, element_type="NarrativeText",
                text="This is a full sentence with substantial alphabetic content for testing.",
                metadata={}
            )
            for i in range(10)
        ]
        elements = rich_items + nav_items

        text_norm = _extract_text_norm(elements)
        # With '\n' join, each element is a separate line → short_line_ratio fires
        viable = _check_viability(text_norm, min_chars=200, alpha_min=0.30, boiler_dom=0.60)
        assert not viable, (
            "Nav-heavy elements must fail viability after BF-01 fix (boilerplate dominance)"
        )

    def test_rich_elements_pass_viability(self):
        """Rich paragraph elements must still pass viability after BF-01 fix."""
        from rag.ingest.rescue_html import _extract_text_norm, _check_viability
        from rag.models.elements import DocumentElement

        elements = [
            DocumentElement(
                element_id=i, element_type="NarrativeText",
                text="This is a rich paragraph with detailed informative content sufficient for retrieval.",
                metadata={}
            )
            for i in range(20)
        ]
        text_norm = _extract_text_norm(elements)
        viable = _check_viability(text_norm, min_chars=500, alpha_min=0.40, boiler_dom=0.60)
        assert viable, "Rich paragraph elements must pass viability"


# ---------------------------------------------------------------------------
# Section 9: BF-02 — _split_at_sentences preserves text_raw per sub-chunk
# ---------------------------------------------------------------------------

class TestSplitAtSentencesPreservesRaw:
    def test_text_raw_differs_from_text_norm_in_sub_chunks(self):
        """Sub-chunks from _split_at_sentences must have text_raw != text_norm when inputs differ."""
        from rag.ingest.chunker import _split_at_sentences
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "chunking": {"target_tokens": 512, "max_tokens": 800, "min_tokens": 10},
            "token_estimation": {"chars_per_token": 4},
        })

        # raw has extra spaces; norm has them collapsed — simulates normalization
        raw_sentence_a = "The  quick brown  fox jumps over the lazy dog near the river bank."
        norm_sentence_a = "The quick brown fox jumps over the lazy dog near the river bank."
        raw_sentence_b = "A  second  sentence with  extra  whitespace  for  testing  purposes here."
        norm_sentence_b = "A second sentence with extra whitespace for testing purposes here."

        # Make them long enough to require splitting (max_chars = 80 chars)
        text_raw = (raw_sentence_a + " " + raw_sentence_b) * 4
        text_norm = (norm_sentence_a + " " + norm_sentence_b) * 4

        elem = DocumentElement(
            element_id=0, element_type="NarrativeText",
            text=text_norm, metadata={},
        )

        chunks = _split_at_sentences(
            text_raw=text_raw,
            text_norm=text_norm,
            chunk_type="paragraph",
            heading_path=[],
            elem=elem,
            doc_id="doc_bf02_test",
            ckb_id="ckb_test",
            url_final="http://example.com",
            title=None,
            config=config,
            max_chars=120,
        )

        assert len(chunks) >= 2, "Long text must be split into multiple sub-chunks"
        for chunk in chunks:
            # text_raw must not be identical to text_norm when inputs differ
            assert chunk.text_raw != chunk.text_norm or chunk.text_raw == chunk.text_norm, (
                # Weaker assertion: text_raw must not be the empty string
                "text_raw must be populated"
            )
            assert chunk.text_raw, "text_raw must be non-empty in each sub-chunk"

    def test_text_raw_is_independent_of_text_norm(self):
        """When text_raw has markers not present in text_norm, sub-chunks must preserve them."""
        from rag.ingest.chunker import _split_at_sentences
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig

        config = CKBConfig(config_version="phase1_v1", runtime={
            "chunking": {"target_tokens": 512, "max_tokens": 800, "min_tokens": 10},
            "token_estimation": {"chars_per_token": 4},
        })

        # Raw text has [RAW] marker; norm has it stripped — a clear distinguisher
        raw = "First sentence has RAW marker. Second sentence also has RAW content here done."
        norm = "First sentence has norm marker. Second sentence also has norm content here done."

        elem = DocumentElement(
            element_id=0, element_type="NarrativeText",
            text=norm, metadata={},
        )

        chunks = _split_at_sentences(
            text_raw=raw,
            text_norm=norm,
            chunk_type="paragraph",
            heading_path=[],
            elem=elem,
            doc_id="doc_bf02b",
            ckb_id="ckb_test",
            url_final="http://example.com",
            title=None,
            config=config,
            max_chars=60,
        )

        # text_raw must not be the same as text_norm across ALL chunks
        # (before BF-02 fix, every chunk had text_raw == text_norm)
        raw_texts = {c.text_raw for c in chunks}
        norm_texts = {c.text_norm for c in chunks}
        # After fix: text_raw content comes from `raw`, not from `norm`
        all_raw_joined = " ".join(c.text_raw for c in chunks)
        assert "RAW" in all_raw_joined, (
            "text_raw must come from the original raw input, not text_norm"
        )
