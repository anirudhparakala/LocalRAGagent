"""Tests for CP-FR2: API fetcher routing and content extraction.

Section 1 (pure logic): no HTTP, no mocking.
Section 2 (integration): real HTTP to Wikipedia/arXiv APIs.
Run integration tests with: pytest tests/test_cpfr2.py -m integration -v
"""
import hashlib
import pytest


# ---------------------------------------------------------------------------
# Section 1: Pure-logic tests — no HTTP, no mocking
# ---------------------------------------------------------------------------

class TestGetApiRoute:
    def test_wikipedia_url(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("https://en.wikipedia.org/wiki/Python_(programming_language)") == "wikipedia"
        assert get_api_route("https://en.wikipedia.org/wiki/Transformer_(machine_learning_model)") == "wikipedia"

    def test_wikipedia_url_http(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("http://en.wikipedia.org/wiki/Python") == "wikipedia"

    def test_arxiv_abs_url(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("https://arxiv.org/abs/2301.00001") == "arxiv_abs"
        assert get_api_route("https://arxiv.org/abs/1706.03762v5") == "arxiv_abs"

    def test_arxiv_pdf_not_routed(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("https://arxiv.org/pdf/2301.00001.pdf") is None

    def test_unknown_domain(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("https://example.com/page") is None
        assert get_api_route("https://python.org/docs/3/library/") is None


_ATOM_XML_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models are based on complex neural networks.</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
  </entry>
</feed>"""

_WIKI_JSON_FIXTURE = {
    "title": "Python (programming language)",
    "extract": "Python is a high-level, general-purpose programming language.",
}


class TestBuildFromWikipediaJson:
    """Tests for the internal Wikipedia JSON → APIFetchResult builder.
    No HTTP. Calls _build_from_wikipedia_json() directly with fixture data.
    """

    def test_elements_shape(self):
        from rag.ingest.api_fetcher import _build_from_wikipedia_json
        result = _build_from_wikipedia_json(
            data=_WIKI_JSON_FIXTURE,
            page_title="Python_(programming_language)",
            api_url="https://en.wikipedia.org/api/rest_v1/page/summary/Python_(programming_language)",
        )
        assert result.api_source == "wikipedia_summary"
        assert len(result.elements) == 2
        assert result.elements[0].element_type == "Title"
        assert result.elements[0].text == "Python (programming language)"
        assert result.elements[1].element_type == "NarrativeText"
        assert "Python is a high-level" in result.elements[1].text
        assert result.elements[0].metadata == {"api_source": "wikipedia_summary"}

    def test_content_bytes_contains_title_and_extract(self):
        from rag.ingest.api_fetcher import _build_from_wikipedia_json
        result = _build_from_wikipedia_json(
            data=_WIKI_JSON_FIXTURE,
            page_title="Python_(programming_language)",
            api_url="https://en.wikipedia.org/api/rest_v1/page/summary/Python_(programming_language)",
        )
        assert b"Python (programming language)" in result.fetch_result.content_bytes
        assert b"Python is a high-level" in result.fetch_result.content_bytes

    def test_content_hash_is_sha256(self):
        from rag.ingest.api_fetcher import _build_from_wikipedia_json
        result = _build_from_wikipedia_json(
            data=_WIKI_JSON_FIXTURE,
            page_title="Python_(programming_language)",
            api_url="https://en.wikipedia.org/api/rest_v1/page/summary/Python_(programming_language)",
        )
        expected = hashlib.sha256(result.fetch_result.content_bytes).hexdigest()
        assert result.fetch_result.content_hash == expected
        assert len(result.fetch_result.content_hash) == 64

    def test_empty_extract_raises(self):
        from rag.ingest.api_fetcher import _build_from_wikipedia_json
        with pytest.raises(ValueError, match="empty extract"):
            _build_from_wikipedia_json(
                data={"title": "X", "extract": ""},
                page_title="X",
                api_url="https://en.wikipedia.org/api/rest_v1/page/summary/X",
            )


class TestBuildFromArxivXml:
    """Tests for the internal arXiv Atom XML → APIFetchResult builder.
    No HTTP. Calls _build_from_arxiv_xml() directly with fixture XML.
    """

    def test_elements_shape(self):
        from rag.ingest.api_fetcher import _build_from_arxiv_xml
        result = _build_from_arxiv_xml(
            xml_text=_ATOM_XML_FIXTURE,
            arxiv_id="1706.03762",
            api_url="https://export.arxiv.org/api/query?id_list=1706.03762",
        )
        assert result.api_source == "arxiv_abstract"
        assert len(result.elements) == 3  # title + abstract + authors
        assert result.elements[0].element_type == "Title"
        assert "Attention Is All You Need" in result.elements[0].text
        assert result.elements[1].element_type == "NarrativeText"
        assert result.elements[1].text.startswith("Abstract:")
        assert result.elements[2].element_type == "NarrativeText"
        assert "Ashish Vaswani" in result.elements[2].text
        assert result.elements[2].text.startswith("Authors:")
        assert result.elements[0].metadata == {"api_source": "arxiv_abstract"}

    def test_no_authors_produces_two_elements(self):
        from rag.ingest.api_fetcher import _build_from_arxiv_xml
        xml_no_authors = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>A Paper</title>
    <summary>Some abstract text here.</summary>
  </entry>
</feed>"""
        result = _build_from_arxiv_xml(
            xml_text=xml_no_authors,
            arxiv_id="0000.00000",
            api_url="https://export.arxiv.org/api/query?id_list=0000.00000",
        )
        assert len(result.elements) == 2  # no authors element

    def test_empty_abstract_raises(self):
        from rag.ingest.api_fetcher import _build_from_arxiv_xml
        xml_empty = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><title>X</title><summary></summary></entry>
</feed>"""
        with pytest.raises(ValueError, match="empty abstract"):
            _build_from_arxiv_xml(
                xml_text=xml_empty,
                arxiv_id="0000.00000",
                api_url="https://export.arxiv.org/api/query?id_list=0000.00000",
            )

    def test_no_entry_raises(self):
        from rag.ingest.api_fetcher import _build_from_arxiv_xml
        xml_empty_feed = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>"""
        with pytest.raises(ValueError, match="no entry"):
            _build_from_arxiv_xml(
                xml_text=xml_empty_feed,
                arxiv_id="0000.00000",
                api_url="https://export.arxiv.org/api/query?id_list=0000.00000",
            )

    def test_arxiv_pdf_not_routed(self):
        from rag.ingest.api_fetcher import get_api_route
        assert get_api_route("https://arxiv.org/pdf/1706.03762.pdf") is None


# ---------------------------------------------------------------------------
# Section 2: Integration tests — real HTTP calls
# Run with: pytest tests/test_cpfr2.py -m integration -v
# ---------------------------------------------------------------------------

def _make_integration_config():
    from rag.config import CKBConfig
    return CKBConfig(config_version="phase1_v1", runtime={
        'budgets': {'fetch_timeout_s': 20, 'fetch_retries': 0,
                    'retry_backoff_s': [1], 'max_download_mb': 50},
        'api_fetcher': {'enabled': True},
    })


@pytest.mark.integration
class TestIntegrationWikipedia:
    """Real HTTP to Wikipedia REST API. Requires network."""

    def test_real_wikipedia_fetch(self):
        from rag.ingest.api_fetcher import try_api_fetch, APIFetchResult
        result = try_api_fetch(
            "https://en.wikipedia.org/wiki/Python_(programming_language)",
            _make_integration_config(),
        )
        assert result is not None, "Wikipedia API fetch must succeed"
        assert isinstance(result, APIFetchResult)
        assert result.api_source == "wikipedia_sections"
        assert len(result.elements) >= 3
        assert result.elements[0].element_type == "Title"
        assert len(result.fetch_result.content_bytes) > 100

    def test_real_wikipedia_nonexistent_page_returns_none(self):
        from rag.ingest.api_fetcher import try_api_fetch
        result = try_api_fetch(
            "https://en.wikipedia.org/wiki/Zzzz_xyzzy_nonexistent_page_9999",
            _make_integration_config(),
        )
        assert result is None, "Nonexistent Wikipedia page must return None (fallback)"


@pytest.mark.integration
class TestIntegrationArxiv:
    """Real HTTP to arXiv Atom API. Requires network."""

    def test_real_arxiv_fetch(self):
        from rag.ingest.api_fetcher import try_api_fetch, APIFetchResult
        result = try_api_fetch(
            "https://arxiv.org/abs/1706.03762",
            _make_integration_config(),
        )
        assert result is not None, "arXiv API fetch must succeed for 1706.03762"
        assert isinstance(result, APIFetchResult)
        assert result.api_source == "arxiv_abstract"
        assert len(result.elements) >= 2
        assert result.elements[0].element_type == "Title"
        assert "Attention" in result.elements[0].text
