"""URL canonicalization and domain extraction."""

from urllib.parse import urlparse, urlunparse, parse_qs, urlencode


# Common tracking parameters to strip
TRACKING_PARAMS = {
    'utm_source', 'utm_medium', 'utm_campaign', 'utm_term', 'utm_content',
    'utm_id', 'utm_source_platform', 'utm_creative_format', 'utm_marketing_tactic',
    'fbclid', 'gclid', 'msclkid',
    '_ga', '_gl', '_ke',
    'mc_cid', 'mc_eid',
    'ref', 'referrer',
}


def canonicalize_url(url: str) -> str:
    """Canonicalize a URL by normalizing scheme/host and stripping tracking params.

    - Lowercases scheme and netloc
    - Strips common tracking query parameters (utm_*, fbclid, etc.)
    - Preserves path, legitimate query params, and fragment

    Args:
        url: Original URL

    Returns:
        Canonical URL string
    """
    parsed = urlparse(url)

    # Normalize scheme and netloc to lowercase
    scheme = parsed.scheme.lower() if parsed.scheme else 'https'
    netloc = parsed.netloc.lower()

    # Parse query string and filter out tracking params
    query_params = parse_qs(parsed.query, keep_blank_values=True)
    filtered_params = {
        k: v for k, v in query_params.items()
        if k.lower() not in TRACKING_PARAMS
    }

    # Rebuild query string
    query = urlencode(filtered_params, doseq=True) if filtered_params else ''

    # Reconstruct URL
    canonical = urlunparse((
        scheme,
        netloc,
        parsed.path,
        parsed.params,
        query,
        parsed.fragment
    ))

    return canonical


def extract_domain(url: str) -> str:
    """Extract the domain (netloc) from a URL.

    Args:
        url: URL string

    Returns:
        Domain string (e.g., "example.com", "docs.python.org")
    """
    parsed = urlparse(url)
    return parsed.netloc.lower()
