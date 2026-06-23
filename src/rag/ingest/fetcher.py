"""HTTP fetching with retry and size limits."""

import hashlib
import time
from typing import Any, Optional

import httpx

from ..models.fetch import FetchResult

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
}


class FetchError(Exception):
    """Base exception for fetch failures."""
    pass


class FetchTimeoutError(FetchError):
    """Fetch timeout exceeded."""
    pass


class FetchHTTPError(FetchError):
    """HTTP error response."""
    pass


class FetchTooLargeError(FetchError):
    """Response body exceeds size limit."""
    pass


class FetchBlockedSchemeError(FetchError):
    """URL scheme is blocked."""
    pass


def basic_fetch(url: str, config: Any) -> FetchResult:
    """Fetch a URL via HTTP with timeout, retries, and size limits.

    Args:
        url: URL to fetch
        config: CKBConfig object with runtime.budgets settings

    Returns:
        FetchResult with response data and computed content_hash

    Raises:
        FetchBlockedSchemeError: URL scheme is not http/https
        FetchTimeoutError: Fetch exceeded timeout after retries
        FetchHTTPError: HTTP error status code
        FetchTooLargeError: Response body exceeds max_download_mb
    """
    # Validate scheme
    if not url.startswith(('http://', 'https://')):
        raise FetchBlockedSchemeError(f"Blocked scheme in URL: {url}")

    # Extract config values
    budgets = config.runtime['budgets']
    timeout_s = budgets['fetch_timeout_s']
    retries = budgets['fetch_retries']
    backoff_s = budgets['retry_backoff_s']
    max_bytes = budgets['max_download_mb'] * 1024 * 1024

    last_exception = None

    # Retry loop
    for attempt in range(retries + 1):
        try:
            with httpx.Client(
                timeout=timeout_s,
                follow_redirects=True,
                limits=httpx.Limits(max_connections=10)
            ) as client:
                response = client.get(url, headers=_BROWSER_HEADERS)

                # Check size limit
                content_length = response.headers.get('content-length')
                if content_length and int(content_length) > max_bytes:
                    raise FetchTooLargeError(
                        f"Content-Length {content_length} exceeds {max_bytes} bytes"
                    )

                # Read content with streaming check (collect into list to avoid O(n²) concat)
                chunks = []
                total_size = 0
                for chunk in response.iter_bytes():
                    total_size += len(chunk)
                    if total_size > max_bytes:
                        raise FetchTooLargeError(
                            f"Response body exceeds {max_bytes} bytes"
                        )
                    chunks.append(chunk)
                content_bytes = b''.join(chunks)

                # Check HTTP status
                if response.status_code >= 400:
                    raise FetchHTTPError(
                        f"HTTP {response.status_code} for {url}"
                    )

                # Compute content hash
                content_hash = hashlib.sha256(content_bytes).hexdigest()

                # Extract headers
                headers = dict(response.headers)
                etag = headers.get('etag')
                last_modified = headers.get('last-modified')

                return FetchResult(
                    status_code=response.status_code,
                    content_bytes=content_bytes,
                    headers=headers,
                    url_final=str(response.url),
                    content_hash=content_hash,
                    etag=etag,
                    last_modified=last_modified
                )

        except httpx.TimeoutException as e:
            last_exception = FetchTimeoutError(f"Timeout fetching {url}: {e}")
        except (FetchTooLargeError, FetchBlockedSchemeError):
            # Don't retry these
            raise
        except Exception as e:
            last_exception = FetchError(f"Error fetching {url}: {e}")

        # Backoff before retry (except on last attempt)
        if attempt < retries:
            sleep_time = backoff_s[min(attempt, len(backoff_s) - 1)]
            time.sleep(sleep_time)

    # All retries exhausted
    raise last_exception


def local_file_fetch(path: "Path") -> FetchResult:
    """Read bytes from a local file path and return a FetchResult.

    Called when the URL starts with file://. Replaces basic_fetch for local files.

    Args:
        path: Absolute Path to the file on disk.

    Returns:
        FetchResult with status_code=200 and content from disk.
    """
    from pathlib import Path as _Path
    p = _Path(path) if not hasattr(path, "read_bytes") else path
    content = p.read_bytes()
    return FetchResult(
        status_code=200,
        content_bytes=content,
        headers={},
        url_final=f"local://{p.name}",
        content_hash=hashlib.sha256(content).hexdigest(),
        etag=None,
        last_modified=None,
    )


def check_playwright_available() -> bool:
    """Check if Playwright is available for rendered fetching.

    Returns:
        True if playwright is installed and can be used, False otherwise
    """
    try:
        from playwright.sync_api import sync_playwright
        return True
    except ImportError:
        return False


class RenderError(FetchError):
    """Rendered fetch failed."""
    pass


class RenderTimeoutError(RenderError):
    """Rendered fetch timeout."""
    pass


class RenderCrashError(RenderError):
    """Playwright browser crashed."""
    pass


def rendered_fetch(url: str, config: Any) -> FetchResult:
    """Fetch URL with Playwright browser rendering (for SPAs).

    Optional service - gracefully fails if Playwright unavailable.

    Args:
        url: URL to fetch with rendering
        config: CKBConfig object with runtime.budgets settings

    Returns:
        FetchResult with rendered HTML and computed content_hash

    Raises:
        RenderTimeoutError: Rendering exceeded timeout
        RenderCrashError: Browser crashed during rendering
        RenderError: Other rendering failures
    """
    try:
        from playwright.sync_api import sync_playwright, TimeoutError as PlaywrightTimeoutError
    except ImportError:
        raise RenderError("Playwright not installed")

    # Get timeout from config
    budgets = config.runtime['budgets']
    timeout_ms = budgets.get('render_timeout_s', 45) * 1000

    try:
        with sync_playwright() as p:
            # Launch headless browser
            browser = p.chromium.launch(headless=True)

            try:
                page = browser.new_page()

                # Navigate with timeout
                page.goto(url, timeout=timeout_ms, wait_until='networkidle')

                # Get rendered HTML
                content_html = page.content()
                content_bytes = content_html.encode('utf-8')

                # Compute content hash
                content_hash = hashlib.sha256(content_bytes).hexdigest()

                # Get final URL (after JS redirects)
                url_final = page.url

                # Close page and browser
                page.close()
                browser.close()

                return FetchResult(
                    status_code=200,  # Playwright doesn't expose HTTP status
                    content_bytes=content_bytes,
                    headers={'content-type': 'text/html'},
                    url_final=url_final,
                    content_hash=content_hash,
                    etag=None,
                    last_modified=None
                )

            except PlaywrightTimeoutError as e:
                browser.close()
                raise RenderTimeoutError(f"Playwright timeout for {url}: {e}") from e

            except Exception as e:
                browser.close()
                raise RenderCrashError(f"Playwright crash for {url}: {e}") from e

    except PlaywrightTimeoutError as e:
        raise RenderTimeoutError(f"Playwright timeout for {url}: {e}") from e
    except (RenderTimeoutError, RenderCrashError, RenderError):
        raise
    except Exception as e:
        raise RenderError(f"Rendered fetch failed for {url}: {e}") from e
