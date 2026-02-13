"""Filesystem caching for fetched content."""

import json
from pathlib import Path
from typing import Any


def cache_fetch_result(
    ckb_id: str,
    source_id: str,
    content_bytes: bytes,
    headers: dict[str, str],
    cache_root: str = "ckb"
) -> tuple[Path, Path]:
    """Cache raw fetch response to filesystem.

    Creates:
        ckb/{ckb_id}/raw/{source_id}/basic_response.bin
        ckb/{ckb_id}/raw/{source_id}/headers.json

    Args:
        ckb_id: CKB identifier
        source_id: Source identifier
        content_bytes: Raw response body
        headers: Response headers dict
        cache_root: Root directory for CKB storage (default: "ckb")

    Returns:
        Tuple of (content_path, headers_path)
    """
    raw_dir = Path(cache_root) / ckb_id / "raw" / source_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Write raw bytes
    content_path = raw_dir / "basic_response.bin"
    content_path.write_bytes(content_bytes)

    # Write headers as JSON
    headers_path = raw_dir / "headers.json"
    headers_path.write_text(json.dumps(headers, indent=2))

    return content_path, headers_path
