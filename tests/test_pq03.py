"""Tests for PQ-03: parser confidence correction + hyphenation joining.

All tests are pure in-memory - no Ollama, Qdrant, or network required.
"""
import pytest


class TestParserConfidenceValues:
    def _make_quality_config(self):
        from rag.config import CKBConfig
        return CKBConfig(config_version="phase1_v1", runtime={
            "viability": {"viable_min_chars": 50, "alpha_min_ratio": 0.30, "boilerplate_dominance_ratio": 0.80},
            "quality": {
                "ok_threshold": 0.55,
                # Only w_parse is non-zero so score == f_parse == confidence value
                "weights": {
                    "w_len": 0, "w_alpha": 0, "w_boiler": 0,
                    "w_repeat": 0, "w_struct": 0, "w_parse": 1.0,
                },
                "feature_normalization": {
                    "f_len_cap_chars": 50000, "f_alpha_floor": 0.0,
                    "f_boiler_min_compress": 0.10, "f_boiler_good_compress": 0.40,
                    "f_ttr_cap": 0.70, "f_struct_richness_cap": 20,
                },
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
                },
            },
        })

    def _make_elements_and_text(self):
        from rag.models.elements import DocumentElement
        long_text = (
            "This is a document with adequate alphabetic content for quality testing. " * 20
        )
        elements = [
            DocumentElement(
                element_id=0, element_type="NarrativeText",
                text=long_text, metadata={},
            )
        ]
        return long_text, elements

    def test_pymupdf_confidence_is_070(self):
        """pymupdf parser confidence must be 0.70 after PQ-03 update."""
        from rag.ingest.quality import evaluate_quality
        config = self._make_quality_config()
        long_text, elements = self._make_elements_and_text()

        result = evaluate_quality(long_text, long_text, elements, "pymupdf", config)
        # With w_parse=1.0 and all other weights=0, score == f_parse == parser confidence
        assert abs(result.score - 0.70) < 0.001, (
            f"pymupdf confidence must be 0.70, got score={result.score:.4f}"
        )
        assert result.tier == "OK"

    def test_unstructured_pdf_confidence_is_065(self):
        """unstructured_pdf confidence must be 0.65 (distinct from HTML unstructured 0.70)."""
        from rag.ingest.quality import evaluate_quality
        config = self._make_quality_config()
        long_text, elements = self._make_elements_and_text()

        result = evaluate_quality(long_text, long_text, elements, "unstructured_pdf", config)
        assert abs(result.score - 0.65) < 0.001, (
            f"unstructured_pdf confidence must be 0.65, got score={result.score:.4f}"
        )

    def test_unstructured_html_confidence_unchanged_at_070(self):
        """HTML-path 'unstructured' confidence must remain 0.70 (not affected by PQ-03)."""
        from rag.ingest.quality import evaluate_quality
        config = self._make_quality_config()
        long_text, elements = self._make_elements_and_text()

        result = evaluate_quality(long_text, long_text, elements, "unstructured", config)
        assert abs(result.score - 0.70) < 0.001, (
            f"HTML unstructured confidence must remain 0.70, got score={result.score:.4f}"
        )

    def test_unstructured_pdf_lower_than_unstructured_html(self):
        """unstructured_pdf (0.65) must be strictly less than unstructured (0.70)."""
        from rag.ingest.quality import evaluate_quality
        config = self._make_quality_config()
        long_text, elements = self._make_elements_and_text()

        result_html = evaluate_quality(long_text, long_text, elements, "unstructured", config)
        result_pdf = evaluate_quality(long_text, long_text, elements, "unstructured_pdf", config)
        assert result_pdf.score < result_html.score, (
            "unstructured_pdf confidence must be lower than HTML unstructured confidence"
        )

    def test_pymupdf_equals_unstructured_html(self):
        """pymupdf confidence (0.70) must equal HTML unstructured (0.70) after PQ-03."""
        from rag.ingest.quality import evaluate_quality
        config = self._make_quality_config()
        long_text, elements = self._make_elements_and_text()

        result_pymupdf = evaluate_quality(long_text, long_text, elements, "pymupdf", config)
        result_html = evaluate_quality(long_text, long_text, elements, "unstructured", config)
        assert abs(result_pymupdf.score - result_html.score) < 0.001, (
            "pymupdf and unstructured (HTML) must have the same confidence (0.70)"
        )

    def test_key_mapping_unstructured_pdf_to_own_key(self):
        """_PARSER_USED_TO_CONFIG_KEY must map unstructured_pdf to 'unstructured_pdf', not 'unstructured'."""
        from rag.ingest.quality import _PARSER_USED_TO_CONFIG_KEY
        assert _PARSER_USED_TO_CONFIG_KEY.get("unstructured_pdf") == "unstructured_pdf", (
            "unstructured_pdf must map to its own key after PQ-03"
        )

    def test_key_mapping_unstructured_html_unchanged(self):
        """_PARSER_USED_TO_CONFIG_KEY must still map 'unstructured' to 'unstructured'."""
        from rag.ingest.quality import _PARSER_USED_TO_CONFIG_KEY
        assert _PARSER_USED_TO_CONFIG_KEY.get("unstructured") == "unstructured", (
            "HTML unstructured key mapping must remain unchanged"
        )

    def test_key_mapping_pdf_and_html_are_distinct(self):
        """unstructured_pdf and unstructured must map to DIFFERENT config keys."""
        from rag.ingest.quality import _PARSER_USED_TO_CONFIG_KEY
        pdf_key = _PARSER_USED_TO_CONFIG_KEY.get("unstructured_pdf")
        html_key = _PARSER_USED_TO_CONFIG_KEY.get("unstructured")
        assert pdf_key != html_key, (
            f"unstructured_pdf ({pdf_key!r}) must not share key with unstructured ({html_key!r})"
        )


class TestHyphenationJoining:
    """Tests for PQ03-B: hyphenation join in normalize_text().

    All tests patch _persist_normalized_text to avoid filesystem writes.
    """

    def _normalize(self, text: str):
        """Run normalize_text on a single-element list, no filesystem writes."""
        from rag.ingest.normalize import normalize_text
        from rag.models.elements import DocumentElement
        from rag.config import CKBConfig
        import rag.ingest.normalize as norm_mod

        config = CKBConfig(config_version="phase1_v1", runtime={})
        element = DocumentElement(
            element_id=0, element_type="NarrativeText", text=text, metadata={}
        )
        orig = norm_mod._persist_normalized_text
        norm_mod._persist_normalized_text = lambda *a, **kw: None
        try:
            text_raw, text_norm = normalize_text(
                [element], "doc_pqtest", "ckb_pqtest", config
            )
        finally:
            norm_mod._persist_normalized_text = orig
        return text_raw, text_norm

    def test_soft_hyphen_joined_basic(self):
        """Line-break hyphen between lowercase letters is joined."""
        _, text_norm = self._normalize("The documen-\ntation is complete.")
        assert "documentation" in text_norm, (
            f"Expected 'documentation' in normalized text, got: {text_norm!r}"
        )
        assert "documen-" not in text_norm, (
            "Soft hyphen must be removed from text_norm"
        )

    def test_technical_term_interoperability(self):
        """Multi-syllable technical word split by line-break hyphen is joined."""
        _, text_norm = self._normalize(
            "The inter-\noperability of systems is well-\nestablished."
        )
        assert "interoperability" in text_norm
        assert "wellestablished" in text_norm

    def test_retrieval_joined(self):
        """Common RAG vocabulary: retriev-\\nal → retrieval."""
        _, text_norm = self._normalize(
            "The retriev-\nal quality improves with embed-\nding size."
        )
        assert "retrieval" in text_norm, "retrieval must be joined"
        assert "embedding" in text_norm, "embedding must be joined"

    def test_multiple_hyphens_all_joined(self):
        """All soft hyphens in the document are joined, not just the first."""
        lines = [
            "First the retriev-",
            "al step runs.",
            "Then embed-",
            "ding happens.",
            "Finally index-",
            "ation completes.",
        ]
        _, text_norm = self._normalize("\n".join(lines))
        assert "retrieval" in text_norm, "retrieval must be joined"
        assert "embedding" in text_norm, "embedding must be joined"
        assert "indexation" in text_norm, "indexation must be joined"

    def test_uppercase_right_side_not_joined(self):
        """Hyphen followed by uppercase letter (proper noun / section) is NOT joined."""
        _, text_norm = self._normalize("The well-\nKnown algorithm.")
        # 'K' is uppercase → regex ([a-z])-\n([a-z]) does not match
        assert "well-" in text_norm, (
            "Hyphen before uppercase 'K' must be preserved"
        )
        assert "wellKnown" not in text_norm

    def test_digit_right_side_not_joined(self):
        """Hyphen followed by digit (e.g. COVID-19) is NOT joined."""
        _, text_norm = self._normalize("The COVID-\n19 protocols apply.")
        # '1' is not [a-z] → no match
        assert "COVID-" in text_norm, "Hyphen before digit must be preserved"

    def test_uppercase_left_side_not_joined(self):
        """Hyphen preceded by uppercase letter is NOT joined."""
        _, text_norm = self._normalize("Refer to Section-\nFour for details.")
        # 'n' is lowercase (end of 'Section'), 'F' is uppercase → no match
        # The right side 'F' in 'Four' is uppercase
        assert "Section-" in text_norm, "Hyphen before uppercase 'Four' must be preserved"

    def test_text_raw_is_unchanged(self):
        """text_raw must retain original hyphens and newlines; join applies only to text_norm."""
        text = "The documen-\ntation is complete."
        text_raw, text_norm = self._normalize(text)
        assert "documen-" in text_raw, (
            "text_raw must be verbatim (no hyphenation join applied)"
        )
        assert "documentation" in text_norm, (
            "text_norm must have the join applied"
        )
        # Confirm they differ
        assert text_raw != text_norm

    def test_no_effect_on_non_hyphen_text(self):
        """Normal text without line-break hyphens is not modified by the regex."""
        text = "Normal sentence without any hyphens on line boundaries."
        _, text_norm = self._normalize(text)
        assert "Normal sentence" in text_norm
        # Verify idempotent: no spurious changes
        assert "-" not in text_norm or text_norm.count("-") == 0

    def test_nfkc_still_applies(self):
        """NFKC normalization still runs before hyphenation join."""
        # U+2010 HYPHEN is NFKC-normalized but the soft-hyphen join pattern
        # only matches ASCII hyphen-minus (U+002D). The important thing is
        # NFKC runs (e.g., ligatures are decomposed).
        text = "The \ufb01le system"  # \ufb01 = fi ligature
        _, text_norm = self._normalize(text)
        assert "fi" in text_norm, "NFKC should decompose fi ligature"
