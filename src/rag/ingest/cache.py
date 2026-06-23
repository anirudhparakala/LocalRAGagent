"""Filesystem caching for fetched content."""

import json
from pathlib import Path
from typing import Any


def cache_fetch_result(
    ckb_id: str,
    source_id: str,
    content_bytes: bytes,
    headers: dict[str, str],
    base_dir: Path,
) -> tuple[Path, Path]:
    """Cache raw fetch response to filesystem.

    Creates:
        {base_dir}/{ckb_id}/raw/{source_id}/basic_response.bin
        {base_dir}/{ckb_id}/raw/{source_id}/headers.json

    Args:
        ckb_id: CKB identifier
        source_id: Source identifier
        content_bytes: Raw response body
        headers: Response headers dict
        base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)

    Returns:
        Tuple of (content_path, headers_path)
    """
    raw_dir = base_dir / ckb_id / "raw" / source_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Write raw bytes
    content_path = raw_dir / "basic_response.bin"
    content_path.write_bytes(content_bytes)

    # Write headers as JSON
    headers_path = raw_dir / "headers.json"
    headers_path.write_text(json.dumps(headers, indent=2))

    return content_path, headers_path


def cache_rendered_result(
    ckb_id: str,
    source_id: str,
    rendered_bytes: bytes,
    base_dir: Path,
) -> Path:
    """Cache rendered HTML response to filesystem.

    Creates:
        {base_dir}/{ckb_id}/raw/{source_id}/rendered_response.bin

    Args:
        ckb_id: CKB identifier
        source_id: Source identifier
        rendered_bytes: Rendered HTML content bytes
        base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)

    Returns:
        Path to cached rendered file
    """
    raw_dir = base_dir / ckb_id / "raw" / source_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Write rendered bytes
    rendered_path = raw_dir / "rendered_response.bin"
    rendered_path.write_bytes(rendered_bytes)

    return rendered_path
