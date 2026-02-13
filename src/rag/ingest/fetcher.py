"""HTTP fetching with retry and size limits."""

import hashlib
import time
from typing import Any

import httpx

from ..models.fetch import FetchResult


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
                response = client.get(url)

                # Check size limit
                content_length = response.headers.get('content-length')
                if content_length and int(content_length) > max_bytes:
                    raise FetchTooLargeError(
                        f"Content-Length {content_length} exceeds {max_bytes} bytes"
                    )

                # Read content with streaming check
                content_bytes = b''
                for chunk in response.iter_bytes():
                    content_bytes += chunk
                    if len(content_bytes) > max_bytes:
                        raise FetchTooLargeError(
                            f"Response body exceeds {max_bytes} bytes"
                        )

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
        except httpx.HTTPStatusError as e:
            last_exception = FetchHTTPError(f"HTTP error fetching {url}: {e}")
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
