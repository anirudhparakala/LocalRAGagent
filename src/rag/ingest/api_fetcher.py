"""API fetcher for known structured sources (Wikipedia, arXiv).

Per spec_patch_fetch_reliability.md CP-FR2.
Returns APIFetchResult with pre-built DocumentElements, bypassing the rescue ladder.
"""

import html as _html_lib
import re
import hashlib
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional

import httpx

from ..models.fetch import FetchResult
from ..models.elements import DocumentElement

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r'<[^>]+>')
_WIKI_HEADING_RE = re.compile(r'^(={2,6})\s*(.+?)\s*={2,6}\s*$', re.MULTILINE)


def _strip_html(html_str: str) -> str:
    """Strip HTML tags and decode entities to plain text."""
    text = _TAG_RE.sub(' ', html_str)
    text = _html_lib.unescape(text)
    return ' '.join(text.split())


# URL routing patterns
_WIKIPEDIA_RE = re.compile(r'^https?://en\.wikipedia\.org/wiki/(.+)$')
_ARXIV_ABS_RE = re.compile(
    r'^https?://(?:www\.)?arxiv\.org/abs/([0-9]+\.[0-9]+(?:v[0-9]+)?)$'
)


@dataclass
class APIFetchResult:
    """Result of an API fetch: a FetchResult plus pre-built DocumentElements.

    Attributes:
        fetch_result: Standard FetchResult (content_bytes is plain text UTF-8).
        elements: DocumentElement list produced from API response.
        api_source: Identifier string ('wikipedia_summary' or 'arxiv_abstract').
    """
    fetch_result: FetchResult
    elements: List[DocumentElement]
    api_source: str


def get_api_route(url: str) -> Optional[str]:
    """Return the API route type for a URL, or None if no API route matches.

    Args:
        url: URL to classify.

    Returns:
        'wikipedia'  — en.wikipedia.org/wiki/* URLs
        'arxiv_abs'  — arxiv.org/abs/{id} URLs
        None         — everything else (includes arxiv.org/pdf/*, all other domains)
    """
    if _WIKIPEDIA_RE.match(url):
        return 'wikipedia'
    if _ARXIV_ABS_RE.match(url):
        return 'arxiv_abs'
    return None


def try_api_fetch(url: str, config) -> Optional[APIFetchResult]:
    """Attempt to fetch a URL via an official API.

    Returns None on any failure — caller falls back to basic_fetch().

    Args:
        url: URL to fetch.
        config: CKBConfig object.

    Returns:
        APIFetchResult on success, None on any failure.
    """
    route = get_api_route(url)
    if route is None:
        return None

    try:
        if route == 'wikipedia':
            return _fetch_wikipedia_sections(url, config)
        elif route == 'arxiv_abs':
            return _fetch_arxiv_abstract(url, config)
    except Exception as e:
        logger.warning("API fetch failed for %s, falling back to basic_fetch: %s", url, e)

    return None


def _build_from_wikipedia_json(data: dict, page_title: str, api_url: str) -> APIFetchResult:
    """Build APIFetchResult from a parsed Wikipedia REST API JSON response.

    Pure function — no HTTP I/O. Called by _fetch_wikipedia_summary after the request.
    Raises ValueError if extract is absent or empty.
    """
    title = data.get("title", page_title.replace("_", " "))
    extract = data.get("extract", "")

    if not extract:
        raise ValueError(f"Wikipedia REST API returned empty extract for {page_title}")

    plain_text = f"{title}\n\n{extract}"
    content_bytes = plain_text.encode("utf-8")
    content_hash = hashlib.sha256(content_bytes).hexdigest()

    fetch_result = FetchResult(
        status_code=200,
        content_bytes=content_bytes,
        headers={"content-type": "text/plain; charset=utf-8"},
        url_final=api_url,
        content_hash=content_hash,
        etag=None,
        last_modified=None,
    )

    elements = [
        DocumentElement(
            element_id=0,
            element_type="Title",
            text=title,
            metadata={"api_source": "wikipedia_summary"},
        ),
        DocumentElement(
            element_id=1,
            element_type="NarrativeText",
            text=extract,
            metadata={"api_source": "wikipedia_summary"},
        ),
    ]

    return APIFetchResult(
        fetch_result=fetch_result,
        elements=elements,
        api_source="wikipedia_summary",
    )


def _build_from_arxiv_xml(xml_text: str, arxiv_id: str, api_url: str) -> APIFetchResult:
    """Build APIFetchResult from a parsed arXiv Atom XML response string.

    Pure function — no HTTP I/O. Called by _fetch_arxiv_abstract after the request.
    Raises ValueError if entry is missing, abstract is empty.
    """
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    entry = root.find("atom:entry", ns)

    if entry is None:
        raise ValueError(f"arXiv Atom API returned no entry for {arxiv_id}")

    title_el = entry.find("atom:title", ns)
    summary_el = entry.find("atom:summary", ns)
    author_name_els = entry.findall("atom:author/atom:name", ns)

    title = (title_el.text or "").strip() if title_el is not None else arxiv_id
    abstract = (summary_el.text or "").strip() if summary_el is not None else ""
    authors = [a.text.strip() for a in author_name_els if a.text]

    if not abstract:
        raise ValueError(f"arXiv Atom API returned empty abstract for {arxiv_id}")

    content_bytes = "\n\n".join(
        [title, f"Abstract: {abstract}"]
        + ([f"Authors: {', '.join(authors)}"] if authors else [])
    ).encode("utf-8")
    content_hash = hashlib.sha256(content_bytes).hexdigest()

    fetch_result = FetchResult(
        status_code=200,
        content_bytes=content_bytes,
        headers={"content-type": "text/plain; charset=utf-8"},
        url_final=api_url,
        content_hash=content_hash,
        etag=None,
        last_modified=None,
    )

    elements = [
        DocumentElement(
            element_id=0,
            element_type="Title",
            text=title,
            metadata={"api_source": "arxiv_abstract"},
        ),
        DocumentElement(
            element_id=1,
            element_type="NarrativeText",
            text=f"Abstract: {abstract}",
            metadata={"api_source": "arxiv_abstract"},
        ),
    ]
    if authors:
        elements.append(DocumentElement(
            element_id=2,
            element_type="NarrativeText",
            text=f"Authors: {', '.join(authors)}",
            metadata={"api_source": "arxiv_abstract"},
        ))

    return APIFetchResult(
        fetch_result=fetch_result,
        elements=elements,
        api_source="arxiv_abstract",
    )


def _fetch_wikipedia_summary(url: str, config) -> APIFetchResult:
    """Fetch Wikipedia article summary via MediaWiki REST API.

    Delegates parsing to _build_from_wikipedia_json after the HTTP call.
    Raises ValueError if response is non-200.
    """
    timeout_s = config.runtime['budgets']['fetch_timeout_s']
    match = _WIKIPEDIA_RE.match(url)
    page_title = match.group(1)
    api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_title}"

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(api_url, headers={
            "Accept": "application/json",
            "User-Agent": "RAGIngestBot/1.0 (automated content indexing; https://github.com/wikimedia/api-endpoint)",
        })

    if response.status_code != 200:
        raise ValueError(
            f"Wikipedia REST API returned {response.status_code} for {api_url}"
        )

    return _build_from_wikipedia_json(response.json(), page_title, api_url)


def _build_from_wikipedia_sections(query_data: dict, page_title: str, api_url: str) -> APIFetchResult:
    """Build APIFetchResult from Wikipedia Action API extracts response (explaintext=1).

    Pure function — no HTTP I/O.
    Raises ValueError if page is missing or no usable content is found.

    The extract uses == Heading == markers (from exsectionformat=wiki) which we
    parse into Header + NarrativeText elements.
    """
    pages = query_data.get("query", {}).get("pages", {})
    if not pages:
        raise ValueError(f"No pages in Wikipedia API response for {page_title}")

    page = next(iter(pages.values()))
    if "missing" in page:
        raise ValueError(f"Wikipedia page not found: {page_title}")

    title = page.get("title", page_title.replace("_", " "))
    extract = (page.get("extract") or "").strip()

    if not extract:
        raise ValueError(f"Wikipedia API returned empty extract for {page_title}")

    elements = []
    element_id = 0
    all_text_parts = [title]

    elements.append(DocumentElement(
        element_id=element_id,
        element_type="Title",
        text=title,
        metadata={"api_source": "wikipedia_sections"},
    ))
    element_id += 1

    # Split on == Heading == markers. With 2 capture groups, re.split produces:
    # [lead_text, depth_markers, heading, content, depth_markers, heading, content, ...]
    parts = _WIKI_HEADING_RE.split(extract)

    lead_text = parts[0].strip()
    if len(lead_text) > 50:
        elements.append(DocumentElement(
            element_id=element_id,
            element_type="NarrativeText",
            text=lead_text,
            metadata={"api_source": "wikipedia_sections"},
        ))
        element_id += 1
        all_text_parts.append(lead_text)

    for i in range(1, len(parts), 3):
        if i + 2 >= len(parts):
            break
        depth = len(parts[i])        # 2 for '==', 3 for '===' etc.
        heading = parts[i + 1].strip()
        content = parts[i + 2].strip()

        if heading:
            elements.append(DocumentElement(
                element_id=element_id,
                element_type="Header",
                text=heading,
                metadata={"api_source": "wikipedia_sections", "category_depth": depth - 1},
            ))
            element_id += 1
            all_text_parts.append(heading)

        if len(content) > 50:
            elements.append(DocumentElement(
                element_id=element_id,
                element_type="NarrativeText",
                text=content,
                metadata={"api_source": "wikipedia_sections"},
            ))
            element_id += 1
            all_text_parts.append(content)

    if element_id <= 1:
        raise ValueError(f"Wikipedia API returned no usable content for {page_title}")

    plain_text = "\n\n".join(all_text_parts)
    content_bytes = plain_text.encode("utf-8")
    content_hash = hashlib.sha256(content_bytes).hexdigest()

    fetch_result = FetchResult(
        status_code=200,
        content_bytes=content_bytes,
        headers={"content-type": "text/plain; charset=utf-8"},
        url_final=api_url,
        content_hash=content_hash,
        etag=None,
        last_modified=None,
    )

    return APIFetchResult(
        fetch_result=fetch_result,
        elements=elements,
        api_source="wikipedia_sections",
    )


def _fetch_wikipedia_sections(url: str, config) -> APIFetchResult:
    """Fetch full Wikipedia article via MediaWiki Action API (prop=extracts, explaintext=1).

    Delegates parsing to _build_from_wikipedia_sections after the HTTP call.
    Raises ValueError if response is non-200 or page is missing.
    """
    from urllib.parse import quote as _url_quote, unquote as _url_unquote

    timeout_s = config.runtime['budgets']['fetch_timeout_s']
    match = _WIKIPEDIA_RE.match(url)
    page_title = _url_unquote(match.group(1))
    encoded_title = _url_quote(page_title, safe='')
    api_url = (
        f"https://en.wikipedia.org/w/api.php"
        f"?action=query&titles={encoded_title}&prop=extracts"
        f"&explaintext=1&exsectionformat=wiki&format=json"
    )

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(api_url, headers={
            "User-Agent": "RAGIngestBot/1.0 (automated content indexing; https://github.com/wikimedia/api-endpoint)",
        })

    if response.status_code != 200:
        raise ValueError(
            f"Wikipedia Action API returned {response.status_code} for {api_url}"
        )

    return _build_from_wikipedia_sections(response.json(), page_title, api_url)


def _fetch_arxiv_abstract(url: str, config) -> APIFetchResult:
    """Fetch arXiv paper abstract via Atom API.

    Delegates parsing to _build_from_arxiv_xml after the HTTP call.
    Raises ValueError if response is non-200.
    """
    timeout_s = config.runtime['budgets']['fetch_timeout_s']
    match = _ARXIV_ABS_RE.match(url)
    arxiv_id = match.group(1)
    api_url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        response = client.get(api_url)

    if response.status_code != 200:
        raise ValueError(
            f"arXiv Atom API returned {response.status_code} for {api_url}"
        )

    return _build_from_arxiv_xml(response.text, arxiv_id, api_url)
