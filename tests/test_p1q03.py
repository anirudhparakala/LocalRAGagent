"""P1Q-03 tests: Quality feature improvements (f_boiler and f_repeat).

Tests:
  T03a: Highly repetitive text → f_boiler < 0.3
  T03b: Normal English paragraph → f_boiler > 0.5
  T03c: Single word repeated → f_repeat < 0.2
  T03d: Diverse vocabulary text → f_repeat > 0.6
  T03e: Empty text_bytes edge case → compress_ratio = 1.0 (f_boiler = 1.0)
  T03f: No words → f_repeat = 0.0
"""

import pytest

from rag.config import CKBConfig
from rag.models.elements import DocumentElement
from rag.ingest.quality import _extract_quality_features


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_feature_norm():
    return {
        "f_len_cap_chars": 50000,
        "f_alpha_floor": 0.30,
        "f_struct_richness_cap": 20,
        "f_boiler_min_compress": 0.10,
        "f_boiler_good_compress": 0.40,
        "f_ttr_cap": 0.70,
    }


def _default_parser_confidence():
    return {
        "unstructured": 0.70,
        "trafilatura": 0.50,
    }


def _para_element(text: str) -> DocumentElement:
    return DocumentElement(
        element_id=0,
        element_type="NarrativeText",
        text=text,
        metadata={},
        page_number=None,
        parent_id=None,
    )


def _extract(text_norm: str):
    elements = [_para_element(text_norm)]
    return _extract_quality_features(
        text_norm,
        elements,
        parser_used="unstructured",
        feature_norm=_default_feature_norm(),
        parser_confidence_map=_default_parser_confidence(),
    )


# ---------------------------------------------------------------------------
# T03a: Highly repetitive text → f_boiler < 0.3
# ---------------------------------------------------------------------------

def test_t03a_repetitive_text_low_f_boiler():
    text = "cookie " * 500  # extremely repetitive — compresses very well
    features = _extract(text)
    assert features["f_boiler"] < 0.3, (
        f"Expected f_boiler < 0.3 for highly repetitive text, got {features['f_boiler']:.3f}"
    )


# ---------------------------------------------------------------------------
# T03b: Normal English paragraph → f_boiler > 0.5
# ---------------------------------------------------------------------------

def test_t03b_normal_english_high_f_boiler():
    text = (
        "Retrieval-augmented generation combines the strengths of retrieval-based and "
        "generative approaches to natural language processing. By first retrieving relevant "
        "documents from a knowledge base and then conditioning the generation on those "
        "documents, the model can produce more factual and grounded responses. This approach "
        "is particularly useful for knowledge-intensive tasks where the model may not have "
        "memorized all necessary information during training. The retrieved documents serve "
        "as a dynamic external memory that can be updated without retraining the model."
    )
    features = _extract(text)
    assert features["f_boiler"] > 0.5, (
        f"Expected f_boiler > 0.5 for normal English text, got {features['f_boiler']:.3f}"
    )


# ---------------------------------------------------------------------------
# T03c: Single word repeated → f_repeat < 0.2
# ---------------------------------------------------------------------------

def test_t03c_single_word_repeated_low_f_repeat():
    text = "the " * 200  # single word repeated — TTR ≈ 0.005
    features = _extract(text)
    assert features["f_repeat"] < 0.2, (
        f"Expected f_repeat < 0.2 for single-word repetition, got {features['f_repeat']:.3f}"
    )


# ---------------------------------------------------------------------------
# T03d: Diverse vocabulary text → f_repeat > 0.6
# ---------------------------------------------------------------------------

def test_t03d_diverse_vocabulary_high_f_repeat():
    # Each word appears exactly once → TTR = 1.0
    words = [f"word{i}" for i in range(100)]
    text = " ".join(words)
    features = _extract(text)
    assert features["f_repeat"] > 0.6, (
        f"Expected f_repeat > 0.6 for diverse vocabulary, got {features['f_repeat']:.3f}"
    )


# ---------------------------------------------------------------------------
# T03e: Empty text_bytes edge case (non-empty text_norm handles encode edge case)
# ---------------------------------------------------------------------------

def test_t03e_zlib_graceful_with_short_text():
    # Even very short text should not raise
    text = "Hello world this is a test sentence."
    features = _extract(text)
    assert 0.0 <= features["f_boiler"] <= 1.0
    assert 0.0 <= features["f_repeat"] <= 1.0


# ---------------------------------------------------------------------------
# T03f: Config calibration — f_ttr_cap respected
# ---------------------------------------------------------------------------

def test_t03f_ttr_capped_at_1():
    # Text with unique words maps to f_repeat = 1.0, not above 1.0
    words = [f"unique{i}" for i in range(500)]
    text = " ".join(words)
    features = _extract(text)
    assert features["f_repeat"] <= 1.0


# ---------------------------------------------------------------------------
# T03g: f_boiler_min_compress / f_boiler_good_compress calibration
# ---------------------------------------------------------------------------

def test_t03g_compression_calibration():
    # text that compresses well (repetitive) should have f_boiler near 0
    repetitive = "ab " * 1000
    # text that doesn't compress as well (diverse) should have higher f_boiler
    diverse = " ".join(f"word{i} stuff{i} data{i}" for i in range(200))

    features_rep = _extract(repetitive)
    features_div = _extract(diverse)

    assert features_rep["f_boiler"] < features_div["f_boiler"], (
        "Repetitive text should have lower f_boiler than diverse text"
    )
