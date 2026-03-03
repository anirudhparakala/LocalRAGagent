"""CQ-04 tests: Sentence boundary false-split on abbreviations."""

import pytest

from rag.config import CKBConfig
from rag.models.elements import DocumentElement
from rag.ingest.chunker import _split_sentences_safe, chunk_document


# ---------------------------------------------------------------------------
# T04a: "Dr. Smith arrived. He spoke well." → 2 sentences
# ---------------------------------------------------------------------------

def test_t04a_dr_abbreviation():
    result = _split_sentences_safe("Dr. Smith arrived. He spoke well.")
    assert result == ["Dr. Smith arrived.", "He spoke well."]


# ---------------------------------------------------------------------------
# T04b: "Fig. 3 shows the results. The data confirms."
# ---------------------------------------------------------------------------

def test_t04b_fig_abbreviation():
    result = _split_sentences_safe("Fig. 3 shows the results. The data confirms.")
    assert result == ["Fig. 3 shows the results.", "The data confirms."]


# ---------------------------------------------------------------------------
# T04c: "See e.g. the following items. They are listed."
# ---------------------------------------------------------------------------

def test_t04c_mid_abbrev_eg():
    result = _split_sentences_safe("See e.g. the following items. They are listed.")
    assert result == ["See e.g. the following items.", "They are listed."]


# ---------------------------------------------------------------------------
# T04d: "U.S. forces withdrew. NATO confirmed." → _MID_ABBREV_RE catches "U.S."
# ---------------------------------------------------------------------------

def test_t04d_us_mid_abbrev():
    result = _split_sentences_safe("U.S. forces withdrew. NATO confirmed.")
    assert result == ["U.S. forces withdrew.", "NATO confirmed."]


# ---------------------------------------------------------------------------
# T04e: "J. R. Smith said hello. He was kind." → single-letter initials
# ---------------------------------------------------------------------------

def test_t04e_single_letter_initials():
    result = _split_sentences_safe("J. R. Smith said hello. He was kind.")
    assert result == ["J. R. Smith said hello.", "He was kind."]


# ---------------------------------------------------------------------------
# T04f: "No. 1 rule applies. Rule 2 follows."
# ---------------------------------------------------------------------------

def test_t04f_no_abbreviation():
    result = _split_sentences_safe("No. 1 rule applies. Rule 2 follows.")
    assert result == ["No. 1 rule applies.", "Rule 2 follows."]


# ---------------------------------------------------------------------------
# T04g: "First sentence. Second sentence." → genuine split
# ---------------------------------------------------------------------------

def test_t04g_genuine_split():
    result = _split_sentences_safe("First sentence. Second sentence.")
    assert result == ["First sentence.", "Second sentence."]


# ---------------------------------------------------------------------------
# T04h: single sentence → single element
# ---------------------------------------------------------------------------

def test_t04h_single_sentence():
    result = _split_sentences_safe("Only one sentence here.")
    assert result == ["Only one sentence here."]


# ---------------------------------------------------------------------------
# T04i: empty string → [""]
# ---------------------------------------------------------------------------

def test_t04i_empty_string():
    result = _split_sentences_safe("")
    assert result == [""]


# ---------------------------------------------------------------------------
# T04j: Integration — _split_sentences_safe doesn't split on Dr. or Fig.
# ---------------------------------------------------------------------------

def test_t04j_integration_no_abbrev_splits():
    """A 4000-char paragraph with Dr. and Fig. should not split at those positions."""
    # Trailing space on last sentence ensures repetitions don't glue "theory.Dr." into
    # a single whitespace token (which would defeat the abbreviation check).
    core = (
        "Dr. Smith published the findings. "
        "Fig. 3 illustrates the mechanism. "
        "The experiment confirmed the hypothesis. "
        "Further analysis showed agreement with theory. "
    )
    # Repeat to get 4000+ chars
    text = (core * 30)[:4000]

    result = _split_sentences_safe(text)

    # No fragment should start immediately after "Dr." or "Fig."
    for frag in result:
        assert not frag.startswith("Smith"), f"Fragment starts with 'Smith': {frag[:40]}"
        assert not frag.startswith("3 illustrates"), f"Fragment starts with '3 illustrates': {frag[:40]}"


# ---------------------------------------------------------------------------
# Extra: _split_sentences_safe never raises on any input
# ---------------------------------------------------------------------------

def test_no_exception_on_edge_inputs():
    for text in ["", ".", "...", "A", "  ", "Dr. Dr. Dr.", "a.b.c. Some text."]:
        result = _split_sentences_safe(text)
        assert isinstance(result, list)
        assert len(result) >= 1


# ---------------------------------------------------------------------------
# Extra: verify _split_at_sentences (indirect) uses safe splitter
# ---------------------------------------------------------------------------

def _make_config() -> CKBConfig:
    return CKBConfig(
        config_version="phase1_v1",
        runtime={
            "chunking": {
                "target_tokens": 50,   # tiny target so oversized paras trigger split
                "max_tokens": 100,
                "min_tokens": 10,
                "overlap_tokens": 0,
            },
            "token_estimation": {"chars_per_token": 4},
        },
    )


def test_split_at_sentences_uses_safe_splitter():
    """An oversized paragraph containing Dr. and Fig. must not split at those points."""
    config = _make_config()
    # Build a long text that exceeds max_chars=400 and contains abbreviations
    long_text = (
        "Dr. Smith is a researcher. "
        "Fig. 4 shows the chart clearly. "
        "The conclusion was reached. "
        "Results were reviewed carefully. "
        "All findings were reported. "
    ) * 5  # ~700 chars, well above max_chars=400

    elements = [DocumentElement(
        element_id=0,
        element_type="NarrativeText",
        text=long_text,
        metadata={},
        page_number=None,
        parent_id=None,
    )]

    chunks = chunk_document(elements, "doc_abbrev", "ckb1", config, url_final="http://x.com")
    for c in chunks:
        # No chunk should start with 'Smith' (would indicate split after 'Dr.')
        assert not c.text_norm.lstrip().startswith("Smith"), (
            f"Chunk split after 'Dr.': {c.text_norm[:60]}"
        )
        # No chunk should start with '4 shows' (would indicate split after 'Fig.')
        assert not c.text_norm.lstrip().startswith("4 shows"), (
            f"Chunk split after 'Fig.': {c.text_norm[:60]}"
        )
