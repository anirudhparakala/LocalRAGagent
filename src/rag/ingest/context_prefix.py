"""Structural context prefix injection for embedding (P1Q-02).

Mutates each eligible chunk's embed_text in-place with a short prefix derived
from the document title/type and section heading. The embed_text field is
ephemeral: never written to SQLite.
"""

from typing import Optional, List

from ..models.chunk import ChunkRecord


def inject_context_prefixes(
    chunks: List[ChunkRecord],
    title: Optional[str],
    doc_type: str,
    config: dict,
) -> None:
    """Set chunk.embed_text = contextual_prefix + ": " + chunk.text_norm for eligible chunks.

    Skips chunks where boilerplate_flag is True or duplicate_of_chunk_id is set
    (they are not embedded anyway). Leaves embed_text = None on skipped chunks.

    Gate: config["context_prefix"]["enabled"] defaults to True. If False, the
    function returns immediately without setting any embed_text.

    Args:
        chunks: List of ChunkRecord objects (mutated in-place).
        title: Document title (None if not available).
        doc_type: Document type label (e.g. "article", "paper").
        config: CKBConfig.runtime dict.
    """
    if not config.get("context_prefix", {}).get("enabled", True):
        return

    doc_label = title if title else doc_type

    for chunk in chunks:
        # Skip chunks that won't be embedded
        if chunk.boilerplate_flag or chunk.duplicate_of_chunk_id is not None:
            continue

        section = chunk.heading_path[-1] if chunk.heading_path else ""

        if section:
            prefix = f"This passage is from '{doc_label}', section '{section}'"
        else:
            prefix = f"This passage is from '{doc_label}'"

        chunk.embed_text = prefix + ": " + chunk.text_norm
