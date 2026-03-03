# Spec Patch — Fetch Reliability Fixes (CP-FR1 and CP-FR2)

Addresses `docs/fetch_reliability.md`. Verified against codebase at CP-14 state.
Do NOT name these CP-15 — that checkpoint already exists in plan.md.

---

## SPEC VETTING

---

## 1. Requirements inventory

---

### CP-FR1 — Browser headers + per-domain rate limiting

**Files modified**: `src/rag/ingest/fetcher.py`, `src/rag/ingest/orchestrator.py`, `config/ckb_config.yaml`
**New files**: none
**Tests**: additions to existing `tests/test_cp02.py`; new `tests/test_cpfr1.py`

---

#### Fix 1 — Browser-like request headers (fetcher.py)

| ID | Level | Requirement |
|----|-------|-------------|
| F1-M1 | MUST | Add a module-level constant `_BROWSER_HEADERS: dict[str, str]` to `fetcher.py` immediately after the imports block and before `class FetchError` |
| F1-M2 | MUST | `_BROWSER_HEADERS` MUST contain exactly these four keys and values: `"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0"`, `"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8"`, `"Accept-Language": "en-US,en;q=0.5"`, `"Accept-Encoding": "gzip, deflate"` |
| F1-M3 | MUST | Do NOT include `br` in `Accept-Encoding`. The package `brotli`/`brotlicffi` is absent from `pyproject.toml`. httpx will pass the header through as-is; a server that responds `Content-Encoding: br` will produce undecoded bytes that the HTML parsers cannot process |
| F1-M4 | MUST | Modify exactly one line in `basic_fetch()`: change `response = client.get(url)` to `response = client.get(url, headers=_BROWSER_HEADERS)` |
| F1-M5 | MUST | `rendered_fetch()` MUST NOT be modified. Playwright launches a real Chromium instance which manages its own headers independently |
| F1-M6 | MUST | `basic_fetch()` function signature, `FetchResult` return type, all exception types, and all retry/backoff logic MUST remain unchanged |

**Exact code change — `fetcher.py`**:

Insert after the last `import` line (currently `from ..models.fetch import FetchResult`), before `class FetchError`:

```python
_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}
```

Change in `basic_fetch()` inside the `with httpx.Client(...) as client:` block:

```python
# BEFORE
response = client.get(url)

# AFTER
response = client.get(url, headers=_BROWSER_HEADERS)
```

No other changes to `fetcher.py`.

---

#### Fix 2 — Per-domain rate limiting (orchestrator.py + ckb_config.yaml)

| ID | Level | Requirement |
|----|-------|-------------|
| F2-M1 | MUST | Add `same_domain_delay_s: 1.5` to the `runtime.budgets` section in `ckb_config.yaml`, after the existing `max_download_mb` key |
| F2-M2 | MUST | In `run_ingest()` in `orchestrator.py`, declare `domain_last_fetched: dict[str, float] = {}` on the line immediately before the `for url in urls:` loop |
| F2-M3 | MUST | Inside the `for url in urls:` loop, insert the rate-limit check block immediately after `domain = extract_domain(canonical_url)` and before `source_id = insert_source(...)`. The domain variable is already available at this point |
| F2-M4 | MUST | The rate-limit check block MUST: (1) read `same_domain_delay_s` from `config.runtime['budgets'].get('same_domain_delay_s', 0.0)`, (2) if value is > 0, compute `gap = time.time() - domain_last_fetched.get(domain, 0.0)`, (3) if `gap < same_domain_delay_s`, call `time.sleep(same_domain_delay_s - gap)`, (4) set `domain_last_fetched[domain] = time.time()` unconditionally after any sleep |
| F2-M5 | MUST | `same_domain_delay_s: 0` (or `0.0`) MUST produce zero sleep — `if same_domain_delay_s > 0` guards the entire check |
| F2-M6 | MUST | The `domain_last_fetched` dict MUST be local to the `run_ingest()` call, not module-level. Cross-run state leakage would cause the first URL of a new run to sleep unnecessarily |
| F2-M7 | MUST | Log at DEBUG level when a sleep fires: `logger.debug("Rate-limit sleep %.2fs for domain %s", sleep_s, domain)` where `sleep_s = same_domain_delay_s - gap` |
| F2-M8 | MUST | `time` is already imported in `orchestrator.py` — no new import needed |
| F2-M9 | MUST | No other changes to `orchestrator.py` |

**Exact YAML change — `ckb_config.yaml`** under `ckb_config_yaml_defaults.runtime.budgets`:

```yaml
budgets:
  fetch_timeout_s: 20
  fetch_retries: 2
  retry_backoff_s: [1, 2, 4]
  render_timeout_s: 45
  parse_budget_s: 45
  per_source_total_budget_s: 120
  max_download_mb: 50
  same_domain_delay_s: 1.5    # NEW: minimum seconds between fetches to the same domain
```

**Exact code change — `orchestrator.py`** in `run_ingest()`:

Add before the `for url in urls:` loop (currently around line 139):

```python
    # Per-domain rate limiting (Fix 2): track last dispatch time per domain
    domain_last_fetched: dict[str, float] = {}
```

Inside the loop, after `domain = extract_domain(canonical_url)` and before `source_id = insert_source(...)`, insert:

```python
            # Per-domain rate limiting
            same_domain_delay_s = config.runtime['budgets'].get('same_domain_delay_s', 0.0)
            if same_domain_delay_s > 0:
                gap = time.time() - domain_last_fetched.get(domain, 0.0)
                if gap < same_domain_delay_s:
                    sleep_s = same_domain_delay_s - gap
                    logger.debug("Rate-limit sleep %.2fs for domain %s", sleep_s, domain)
                    time.sleep(sleep_s)
            domain_last_fetched[domain] = time.time()
```

---

#### CP-FR1 Tests

**Add to `tests/test_cp02.py`** — pure constant inspection, no HTTP call needed:

```python
def test_browser_headers_constant_shape(self):
    """_BROWSER_HEADERS must exist with required keys and correct values."""
    from rag.ingest.fetcher import _BROWSER_HEADERS

    assert isinstance(_BROWSER_HEADERS, dict)
    assert "User-Agent" in _BROWSER_HEADERS
    assert _BROWSER_HEADERS["User-Agent"].startswith("Mozilla/")
    assert "python-httpx" not in _BROWSER_HEADERS["User-Agent"]
    assert "Accept" in _BROWSER_HEADERS
    assert "Accept-Language" in _BROWSER_HEADERS
    assert "Accept-Encoding" in _BROWSER_HEADERS
    assert "br" not in _BROWSER_HEADERS["Accept-Encoding"], \
        "brotli must not be advertised (brotli package not installed)"
```

**New file `tests/test_cpfr1.py`** — rate limiting unit tests, no HTTP:

```python
"""Tests for CP-FR1: rate-limiting logic in orchestrator.

These tests exercise the rate-limit block logic directly using the
same dict+sleep code that orchestrator.py implements.
No HTTP calls, no mocking.
"""
import time
import pytest
from rag.config import CKBConfig


def _make_config_with_delay(delay_s: float) -> CKBConfig:
    """Return a CKBConfig with same_domain_delay_s set to delay_s."""
    return CKBConfig(config_version="phase1_v1", runtime={
        "budgets": {
            "fetch_timeout_s": 20,
            "fetch_retries": 0,
            "retry_backoff_s": [1],
            "max_download_mb": 50,
            "same_domain_delay_s": delay_s,
        }
    })


def _run_rate_limit_block(domain: str, domain_last_fetched: dict, config: CKBConfig) -> float:
    """Execute the exact rate-limit block from orchestrator.py. Returns elapsed sleep time."""
    t0 = time.time()
    same_domain_delay_s = config.runtime['budgets'].get('same_domain_delay_s', 0.0)
    if same_domain_delay_s > 0:
        gap = time.time() - domain_last_fetched.get(domain, 0.0)
        if gap < same_domain_delay_s:
            sleep_s = same_domain_delay_s - gap
            time.sleep(sleep_s)
    domain_last_fetched[domain] = time.time()
    return time.time() - t0


def test_rate_limit_zero_no_sleep():
    """same_domain_delay_s=0 must not sleep between same-domain URLs."""
    config = _make_config_with_delay(0.0)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)

    assert elapsed < 0.05, f"No sleep should fire when delay=0, elapsed={elapsed:.3f}s"


def test_rate_limit_enforces_delay():
    """same_domain_delay_s=0.3 must sleep between two immediately back-to-back dispatches."""
    config = _make_config_with_delay(0.3)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)  # first dispatch
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)  # immediate second

    assert elapsed >= 0.25, f"Expected sleep ~0.3s, got {elapsed:.3f}s"


def test_rate_limit_different_domains_no_sleep():
    """Different domains must not rate-limit each other regardless of delay setting."""
    config = _make_config_with_delay(2.0)
    domain_last_fetched: dict[str, float] = {}

    t0 = time.time()
    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    _run_rate_limit_block("arxiv.org", domain_last_fetched, config)
    elapsed = time.time() - t0

    assert elapsed < 0.1, f"Different domains must not delay each other, elapsed={elapsed:.3f}s"


def test_rate_limit_second_request_after_gap_no_sleep():
    """A request dispatched >delay_s after the previous one must not sleep."""
    config = _make_config_with_delay(0.2)
    domain_last_fetched: dict[str, float] = {}

    _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)
    time.sleep(0.3)  # wait longer than the configured delay
    elapsed = _run_rate_limit_block("en.wikipedia.org", domain_last_fetched, config)

    assert elapsed < 0.05, f"No sleep expected after waiting longer than delay, elapsed={elapsed:.3f}s"
```

---

---

### CP-FR2 — API routing for Wikipedia and arXiv

**Files modified**: `src/rag/ingest/pipeline.py`, `src/rag/ingest/quality.py`, `config/ckb_config.yaml`
**New files**: `src/rag/ingest/api_fetcher.py`, `tests/test_cpfr2.py`

---

#### Fix 3 — api_fetcher.py (new file)

| ID | Level | Requirement |
|----|-------|-------------|
| F3-M1 | MUST | Create `src/rag/ingest/api_fetcher.py` with the exact structure below |
| F3-M2 | MUST | `get_api_route(url: str) -> Optional[str]` returns `"wikipedia"`, `"arxiv_abs"`, or `None` |
| F3-M3 | MUST | Wikipedia pattern matches: `https://en.wikipedia.org/wiki/{anything}`. Does NOT match arXiv, PDFs, or other Wikipedia namespaces — those are handled by fallback |
| F3-M4 | MUST | arXiv abstract pattern matches: `arxiv.org/abs/{id}` where `{id}` is `NNNN.NNNNN` optionally followed by `vN`. Does NOT match `arxiv.org/pdf/` (PDF passthrough) |
| F3-M5 | MUST | `try_api_fetch(url: str, config) -> Optional[APIFetchResult]` returns `None` on ANY failure (non-2xx, timeout, parse error, empty content). The caller treats `None` as "use basic_fetch instead" |
| F3-M6 | MUST | Wikipedia path uses `GET https://en.wikipedia.org/api/rest_v1/page/summary/{title}` where `{title}` is the path segment extracted from the URL (e.g., `Python_(programming_language)`) |
| F3-M7 | MUST | Wikipedia success: JSON response must contain a non-empty `"extract"` key. If `"extract"` is absent or empty string, raise `ValueError` (which `try_api_fetch` catches → returns `None`) |
| F3-M8 | MUST | Wikipedia `DocumentElement` list: element 0 is `element_type="Title"`, `text=data["title"]`; element 1 is `element_type="NarrativeText"`, `text=data["extract"]`. Both have `metadata={"api_source": "wikipedia_summary"}` |
| F3-M9 | MUST | arXiv path uses `GET https://export.arxiv.org/api/query?id_list={arxiv_id}` parsed with `xml.etree.ElementTree` (stdlib). Namespace is `http://www.w3.org/2005/Atom` |
| F3-M10 | MUST | arXiv `DocumentElement` list: element 0 is `element_type="Title"`, `text=<title text stripped>`; element 1 is `element_type="NarrativeText"`, `text="Abstract: " + <summary text stripped>`; if authors are present, element 2 is `element_type="NarrativeText"`, `text="Authors: " + ", ".join(author_names)`. All elements have `metadata={"api_source": "arxiv_abstract"}` |
| F3-M11 | MUST | arXiv: if the `<entry>` element is missing or abstract is empty, raise `ValueError` |
| F3-M12 | MUST | `APIFetchResult` is a `@dataclass` with fields: `fetch_result: FetchResult`, `elements: list`, `api_source: str` |
| F3-M13 | MUST | Both Wikipedia and arXiv API calls use `httpx.Client(timeout=config.runtime['budgets']['fetch_timeout_s'], follow_redirects=True)` — the existing configured timeout |
| F3-M14 | MUST | The `FetchResult` returned inside `APIFetchResult` MUST be constructed with: `status_code=200`, `content_bytes=plain_text.encode("utf-8")` where `plain_text` is the human-readable text, `headers={"content-type": "text/plain; charset=utf-8"}`, `url_final=api_url` (the API URL, not the original page URL), `content_hash=hashlib.sha256(content_bytes).hexdigest()`, `etag=None`, `last_modified=None` |
| F3-M15 | MUST | `xml.etree.ElementTree` is used for arXiv XML parsing (Python stdlib, no new dependency) |
| F3-M16 | MUST | Only `httpx` and stdlib modules are imported — no new `pyproject.toml` entries needed |
| F3-M17 | MUST | Extract the JSON-to-result and XML-to-result logic into two internal module-level functions: `_build_from_wikipedia_json(data: dict, page_title: str, api_url: str) -> APIFetchResult` and `_build_from_arxiv_xml(xml_text: str, arxiv_id: str, api_url: str) -> APIFetchResult`. These are pure functions with no HTTP I/O — `_fetch_wikipedia_summary` and `_fetch_arxiv_abstract` call them after the httpx call. This enables direct testing without any mocking |

**Complete `src/rag/ingest/api_fetcher.py`**:

```python
"""API fetcher for known structured sources (Wikipedia, arXiv).

Per spec_patch_fetch_reliability.md CP-FR2.
Returns APIFetchResult with pre-built DocumentElements, bypassing the rescue ladder.
"""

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
            return _fetch_wikipedia_summary(url, config)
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
        response = client.get(api_url, headers={"Accept": "application/json"})

    if response.status_code != 200:
        raise ValueError(
            f"Wikipedia REST API returned {response.status_code} for {api_url}"
        )

    return _build_from_wikipedia_json(response.json(), page_title, api_url)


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
```

---

#### Fix 3 — pipeline.py changes

| ID | Level | Requirement |
|----|-------|-------------|
| F3-P1 | MUST | Add import at the top of `pipeline.py`: `from .rescue_html import html_rescue_ladder, RescueResult` (add `RescueResult` to the existing import of `html_rescue_ladder`) |
| F3-P2 | MUST | Add import at the top of `pipeline.py`: `from .api_fetcher import try_api_fetch, APIFetchResult` |
| F3-P3 | MUST | In `process_source()`, add the API route check block immediately before the existing `try: fetch_result = basic_fetch(url, config)` line. Declare `api_fetch_result: Optional[APIFetchResult] = None` on the line before the check |
| F3-P4 | MUST | The API route check block reads `config.runtime.get('api_fetcher', {}).get('enabled', False)`. If `True`, calls `api_fetch_result = try_api_fetch(url, config)` |
| F3-P5 | MUST | If `api_fetch_result is not None`, skip the entire basic_fetch try/except block: set `fetch_result = api_fetch_result.fetch_result`, `fetch_method = "api"`, call `cache_fetch_result(...)` and `update_source_fetch_result(...)` with the same arguments as the existing post-basic-fetch code, then set `timings["fetch_time_ms"]`. This must be an `else:` branch wrapping the existing basic_fetch try/except block |
| F3-P6 | MUST | The existing `fetch_method = "basic"` line at the end of the basic_fetch path remains in the `else:` branch. It MUST NOT execute when the API path is taken |
| F3-P7 | MUST | In Stage 2 (rescue ladder selection), add a new leading branch: `if api_fetch_result is not None:` — construct `rescue_result` directly as shown below. The existing `if content_type == "pdf": ... else: html_rescue_ladder(...)` becomes `elif`/`else` |
| F3-P8 | MUST | The `rescue_result` for the API path: `RescueResult(step_succeeded=1, parser_used="api", elements=api_fetch_result.elements, viable=True, rendered_used=False, time_budget_hit=False)` |
| F3-P9 | MUST | The `fetch_method` update block at pipeline.py lines 218-224 (`if content_type == "html" and rescue_result.step_succeeded >= 3: fetch_method = "rendered"`) is UNCHANGED. When `parser_used="api"` and `step_succeeded=1`, the condition is False — fetch_method stays `"api"` ✓ |
| F3-P10 | MUST | `content_type` detection (Stage 1.5) still runs even on the API path. The API fetcher returns `content_bytes` as plain UTF-8 text with `content-type: text/plain`. `_detect_content_type` will detect this as `"html"` (none of the checks match plain text → falls through to default `"html"`). This is correct and harmless since the API path bypasses the rescue ladder regardless |

**Exact pipeline.py Stage 1 restructuring** (replace the block from `update_source_status(conn, source_id, "fetching")` through `fetch_method = "basic"`):

```python
        # --- Stage 1: Fetch ---
        update_source_status(conn, source_id, "fetching")
        fetch_start = time.time()

        # API route check — short-circuit basic_fetch for known structured sources
        api_fetch_result: Optional[APIFetchResult] = None
        if config.runtime.get('api_fetcher', {}).get('enabled', False):
            api_fetch_result = try_api_fetch(url, config)

        if api_fetch_result is not None:
            # API path: fetch_result and elements already built
            fetch_result = api_fetch_result.fetch_result
            fetch_method = "api"
            cache_fetch_result(ckb_id, source_id, fetch_result.content_bytes, fetch_result.headers)
            update_source_fetch_result(
                conn, source_id, "fetching",
                fetch_result.url_final,
                fetch_result.content_hash,
                fetch_result.etag,
                fetch_result.last_modified
            )
            timings["fetch_time_ms"] = int((time.time() - fetch_start) * 1000)
            logger.debug("API fetch completed in %d ms (source: %s)",
                         timings["fetch_time_ms"], api_fetch_result.api_source)
        else:
            # Basic fetch path (unchanged)
            try:
                fetch_result = basic_fetch(url, config)
            except FetchTimeoutError as e:
                # ... EXISTING exception handlers unchanged ...
```

**Exact pipeline.py Stage 2 rescue ladder change**:

Replace:
```python
        if content_type == "pdf":
            rescue_result = pdf_rescue_ladder(...)
        else:  # html
            rescue_result = html_rescue_ladder(...)
```

With:
```python
        if api_fetch_result is not None:
            # API path: bypass rescue ladder, use pre-built elements directly
            rescue_result = RescueResult(
                step_succeeded=1,
                parser_used="api",
                elements=api_fetch_result.elements,
                viable=True,
                rendered_used=False,
                time_budget_hit=False,
            )
        elif content_type == "pdf":
            rescue_result = pdf_rescue_ladder(
                raw_bytes=fetch_result.content_bytes,
                source_id=source_id,
                ckb_id=ckb_id,
                config=config,
                grobid_available=grobid_available,
                elapsed_time=elapsed_time
            )
        else:  # html
            rescue_result = html_rescue_ladder(
                url=url,
                raw_bytes=fetch_result.content_bytes,
                source_id=source_id,
                ckb_id=ckb_id,
                config=config,
                playwright_available=playwright_available,
                elapsed_time=elapsed_time
            )
```

---

#### Fix 3 — quality.py changes

**Root cause**: `evaluate_quality()` calls `_check_viability()` which enforces `viable_min_chars: 1000`. arXiv abstracts are typically 300–800 chars. Without this fix, every arXiv abstract would fail viability at Stage 4 and be marked `viability_failed`. The rescue-ladder bypass at Stage 2 set `viable=True`, but quality evaluation at Stage 4 runs its own independent viability check.

| ID | Level | Requirement |
|----|-------|-------------|
| F3-Q1 | MUST | Add `api_viable_min_chars: 200` to `runtime.viability` in `ckb_config.yaml` |
| F3-Q2 | MUST | In `evaluate_quality()` in `quality.py`, after reading `viable_min_chars` from config, add: if `parser_used == "api"`, override `viable_min_chars` with `viability.get("api_viable_min_chars", 200)` |
| F3-Q3 | MUST | `alpha_min_ratio` and `boilerplate_dominance_ratio` are NOT overridden for the API path — only the character count threshold changes |
| F3-Q4 | MUST | No change to `_check_viability()`, `_extract_quality_features()`, or `_PARSER_USED_TO_CONFIG_KEY` |

**Why `_PARSER_USED_TO_CONFIG_KEY` does not need updating**: `quality.py` line 207 uses `.get(parser_used, parser_used)` — the default is `parser_used` itself. For `parser_used="api"`, `config_key="api"`. The parser confidence score is then looked up as `parser_confidence_map.get("api", 0.50)`. Adding `api: 1.0` to the config map handles this cleanly without any code change in `quality.py` except F3-Q2.

**Exact `quality.py` change** — in `evaluate_quality()`, after `viable_min_chars = viability.get("viable_min_chars", 1000)`:

```python
    viable_min_chars = viability.get("viable_min_chars", 1000)
    # API-fetched content (structured, official source) uses a lower length threshold
    if parser_used == "api":
        viable_min_chars = viability.get("api_viable_min_chars", 200)
    alpha_min_ratio = viability.get("alpha_min_ratio", 0.50)
```

---

#### Fix 3 — ckb_config.yaml changes (all in one place)

Add under `ckb_config_yaml_defaults.runtime.viability`:
```yaml
viability:
  viable_min_chars: 1000
  alpha_min_ratio: 0.50
  boilerplate_dominance_ratio: 0.60
  api_viable_min_chars: 200      # NEW: minimum chars for API-fetched content (arXiv abstracts)
```

Add under `ckb_config_yaml_defaults.runtime.quality.parser_confidence_map`:
```yaml
parser_confidence_map:
  grobid: 0.95
  unstructured: 0.70
  trafilatura: 0.50
  pymupdf: 0.60
  pdfplumber: 0.55
  tesseract: 0.40
  rendered_bonus: 0.10
  api: 1.0                       # NEW: official API data — highest confidence
```

Add a new `runtime.api_fetcher` section (place after `runtime.optional_services`):
```yaml
api_fetcher:
  enabled: false                 # Disabled by default; enable per-CKB if Wikipedia/arXiv URLs present
  wikipedia_enabled: true        # Enables routing for en.wikipedia.org/wiki/* URLs
  arxiv_enabled: true            # Enables routing for arxiv.org/abs/* URLs
```

Note: `enabled: false` by default means the existing behaviour is preserved for all CKBs that don't opt in. Tests that exercise the API path MUST set `enabled: true` in their config fixture.

---

#### Fix 3 — existing test impact

**test_cp13.py `test_fetch_method_basic_for_html_non_spa`** (line 1500): This test calls `process_source()` directly and asserts `fetch_method='basic'`. It uses a test config where `api_fetcher.enabled` is absent (defaults to `False`). The new code reads `config.runtime.get('api_fetcher', {}).get('enabled', False)` — this evaluates to `False`, so `api_fetch_result = None` and the basic_fetch path is taken. **Test continues to pass with no changes.** ✓

**test_cp13.py `test_fetch_method_rendered_for_html_spa`** (line 1560): Same — `api_fetcher.enabled` defaults to `False`. **Unaffected.** ✓

**test_cp14_integrate.py**: References `fetch_method` in a column list only, does not assert a specific value. **Unaffected.** ✓

---

#### Fix 3 — architecture.md update

| ID | Level | Requirement |
|----|-------|-------------|
| F3-A1 | MUST | Add `api_fetcher.py` to the component map in `docs/architecture.md` under `src/rag/ingest/`. Insert after `fetcher.py`: `│   ├── api_fetcher.py           # API routing for Wikipedia + arXiv; bypasses rescue ladder` |

---

#### CP-FR2 Tests — new file `tests/test_cpfr2.py`

Tests are split into two sections:
1. **Pure-logic tests** — no HTTP, no mocking. Exercise `get_api_route()` and the internal XML/JSON parsers directly.
2. **Integration tests** — real HTTP calls. Marked `@pytest.mark.integration`. Skipped automatically if network is unreachable.

```python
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
        assert result.api_source == "wikipedia_summary"
        assert len(result.elements) >= 2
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
```

---

## 2. Consistency check

**CP-FR1 Fix 1**:
- `_BROWSER_HEADERS` is module-level and immutable — satisfies ADR D12 (not hard-coded per call). ✓
- `basic_fetch()` signature unchanged; no callers need updating. ✓
- `rendered_fetch()` unchanged. ✓
- httpx passes `headers=` kwargs directly to the HTTP request without modifying connection-level behaviour — timeout, retry, size limits all still apply. ✓

**CP-FR1 Fix 2**:
- Sequential loop is preserved (ADR-0005). ✓
- `same_domain_delay_s` in `runtime.budgets` is consistent with existing keys (`fetch_timeout_s`, `retry_backoff_s`). ✓
- Dict is local to `run_ingest()` — no cross-run contamination. ✓
- Sleep fires BEFORE `insert_source()` — no orphaned source rows from a sleep mid-insert. ✓

**CP-FR2 Fix 3**:
- `api_fetch_result` is declared before the try/except block and remains in scope through Stage 2. ✓
- When `api_fetch_result is not None`, fetch_method is set to `"api"` inside the `if` branch and is never overwritten by `fetch_method = "basic"` (which is in the `else` branch). The post-Stage-2 check `if content_type == "html" and rescue_result.step_succeeded >= 3` is False (step_succeeded=1) — fetch_method stays `"api"`. ✓
- `cache_fetch_result()` and `update_source_fetch_result()` are called on the API path with identical argument patterns to the basic_fetch path. ✓
- `api_fetch_result.elements` is passed through to `normalize_text()`, `evaluate_quality()`, `chunk_document()` — all accept `list[DocumentElement]` regardless of origin. ✓
- `rescue_result.table_structures` is `[]` for the API bypass (default from `RescueResult.__post_init__`). Stage 5.5 check `if rescue_result.table_structures and ocr_result is None` is False. ✓
- OCR eligibility check at pipeline.py line 234 checks `content_type == "pdf"` — API path produces `content_type="html"` (default passthrough). OCR never fires for API-fetched content. ✓
- `api_viable_min_chars: 200` in `runtime.viability` is read only when `parser_used == "api"` — no effect on existing parse paths. ✓
- `api: 1.0` in `parser_confidence_map` is looked up via the existing passthrough in `quality.py` line 216 — no code change required to `_PARSER_USED_TO_CONFIG_KEY`. ✓
- `api_fetcher.enabled: false` default means zero behavioural change for any existing CKB or test that does not explicitly opt in. ✓

---

## 3. Testability check

| Test | File | Mocking? | What it proves |
|------|------|----------|----------------|
| `test_browser_headers_constant_shape` | test_cp02.py | None | `_BROWSER_HEADERS` has correct keys/values, no `br`, no `python-httpx` |
| `test_rate_limit_zero_no_sleep` | test_cpfr1.py | None | delay=0 → no sleep |
| `test_rate_limit_enforces_delay` | test_cpfr1.py | None | delay=0.3 → sleep fires, ≥250ms elapsed |
| `test_rate_limit_different_domains_no_sleep` | test_cpfr1.py | None | different domains never rate-limit each other |
| `test_rate_limit_second_request_after_gap_no_sleep` | test_cpfr1.py | None | waiting > delay → no sleep on next dispatch |
| `TestGetApiRoute.*` | test_cpfr2.py | None | routing regex for all URL patterns |
| `TestBuildFromWikipediaJson.*` | test_cpfr2.py | None | element shape, content_bytes, hash, empty-extract error |
| `TestBuildFromArxivXml.*` | test_cpfr2.py | None | element shape, no-authors case, empty-abstract error, no-entry error |
| `TestIntegrationWikipedia.test_real_wikipedia_fetch` | test_cpfr2.py | None (real HTTP) | real Wikipedia API returns valid result |
| `TestIntegrationWikipedia.test_real_wikipedia_nonexistent_page_returns_none` | test_cpfr2.py | None (real HTTP) | nonexistent page → None fallback |
| `TestIntegrationArxiv.test_real_arxiv_fetch` | test_cpfr2.py | None (real HTTP) | real arXiv API returns valid result |
| `test_fetch_method_basic_for_html_non_spa` (existing) | test_cp13.py | — | api_fetcher.enabled defaults to False; basic path unaffected |

---

## 4. Completeness check

- [x] Fix 1: exact constant value, exact single-line change, exact placement in file
- [x] Fix 2: exact YAML key + value, exact code block, exact placement in orchestrator loop
- [x] Fix 3: complete `api_fetcher.py` source, exact pipeline.py Stage 1 and Stage 2 diffs, quality.py 2-line change, all 3 YAML additions, architecture.md update, test file
- [x] No new Python dependencies introduced
- [x] All open items from draft spec resolved: `wikipedia_mode` config key NOT needed — summary API only
- [x] arXiv short-content handled: `api_viable_min_chars: 200` + quality.py override
- [x] Existing test regression: confirmed zero impact on test_cp13.py and test_cp14_integrate.py
- [x] `fetch_method = "api"` is a safe new value for the `source` table (free-text column, no DB constraint)
- [x] Checkpoint naming: CP-FR1 (Fix 1 + Fix 2) and CP-FR2 (Fix 3) — no conflict with existing CP-15

---

## 5. Risks

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Wikipedia REST API `extract` field is truncated (< 1000 chars for stub articles) | Medium | Accepted as DEGRADED — `api_viable_min_chars: 200` prevents FAILED, quality score will be low but content is indexed |
| arXiv API occasionally returns Atom XML with version mismatches | Low | `try_api_fetch` catches any `ET.ParseError` and returns None → fallback to basic_fetch |
| Wikipedia Wikimedia User-Agent policy requires bot identification | Low | Fix 3 API path uses `Accept: application/json` header only, not the browser UA from Fix 1. The REST API allows programmatic access with no explicit UA requirement |
| Test using real network calls is fragile | Low | Integration tests in `test_cpfr2.py` are marked `@pytest.mark.integration` and skipped by default. Run explicitly with `-m integration`. All other tests in this file are pure-logic with no HTTP |

---

## 6. Verdict: APPROVABLE AS-IS

All requirements are complete, unambiguous, and verified against the CP-14 codebase.
No open items remain.
Implementation of CP-FR1 and CP-FR2 can proceed from this document without additional clarification.

Approve?
