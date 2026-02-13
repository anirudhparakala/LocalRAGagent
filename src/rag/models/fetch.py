"""Fetch result data model."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class FetchResult:
    """Result of fetching a URL.

    Attributes:
        status_code: HTTP status code (200, 404, etc.)
        content_bytes: Raw response body
        headers: Response headers dict
        url_final: Final URL after redirects
        content_hash: SHA256 hash of content_bytes (hex string)
        etag: ETag header value if present
        last_modified: Last-Modified header value if present
    """
    status_code: int
    content_bytes: bytes
    headers: dict[str, str]
    url_final: str
    content_hash: str
    etag: Optional[str] = None
    last_modified: Optional[str] = None
