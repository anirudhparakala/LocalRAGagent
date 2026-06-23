"""Text normalization for parsed documents.

Per PHASE1_CKB_BUILD_SPEC.md §8.2.
"""

import unicodedata
import re
from typing import Tuple, List
from pathlib import Path
import json

from ..models.elements import DocumentElement
from ..config import CKBConfig


def normalize_text(elements: List[DocumentElement], doc_id: str, ckb_id: str, config: CKBConfig) -> Tuple[str, str]:
    """Normalize document elements into text_raw and text_norm.

    Applies Unicode NFKC normalization and whitespace normalization.
    Persists to ckb/{ckb_id}/parsed/{doc_id}/ directory.

    Args:
        elements: List of DocumentElement objects
        doc_id: Document ID for file path
        ckb_id: CKB ID for root directory path
        config: CKB configuration object

    Returns:
        Tuple of (text_raw, text_norm)
    """
    # Concatenate all element texts with double newlines
    text_raw = "\n\n".join(elem.text for elem in elements if elem.text and elem.text.strip())

    # Apply Unicode NFKC normalization
    text_norm = unicodedata.normalize('NFKC', text_raw)

    # PQ-03: Hyphenation joining — remove soft line-break hyphens from PDF text extraction.
    # Pattern: lowercase letter, hyphen, newline, lowercase letter → join without hyphen.
    # Preserves hard compound hyphens (well-Known, COVID-19) because those have uppercase
    # or non-alphabetic chars adjacent to the hyphen.
    text_norm = re.sub(r'([a-z])-\n([a-z])', r'\1\2', text_norm)

    # Whitespace normalization:
    # - Collapse multiple spaces to single space
    # - Collapse multiple newlines to max 2
    # - Strip leading/trailing whitespace per line

    # Collapse multiple spaces
    text_norm = re.sub(r' +', ' ', text_norm)

    # Strip lines and collapse newlines
    lines = [line.strip() for line in text_norm.split('\n')]
    text_norm = '\n'.join(lines)

    # Collapse multiple consecutive newlines to max 2
    text_norm = re.sub(r'\n{3,}', '\n\n', text_norm)

    # Final strip
    text_norm = text_norm.strip()

    # Persist to filesystem
    _persist_normalized_text(doc_id, ckb_id, text_raw, text_norm, elements,
                             base_dir=config.ckb_base_dir)

    return text_raw, text_norm


def _persist_normalized_text(doc_id: str, ckb_id: str, text_raw: str, text_norm: str, elements: List[DocumentElement], base_dir: Path) -> None:
    """Persist normalized text and elements to filesystem.

    Creates: {base_dir}/{ckb_id}/parsed/{doc_id}/
        - text_raw.txt
        - text_norm.txt
        - elements.json

    Args:
        doc_id: Document ID for directory name
        ckb_id: CKB ID for root directory path
        text_raw: Raw concatenated text
        text_norm: Normalized text
        elements: List of DocumentElement objects
        base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)
    """
    parsed_dir = base_dir / ckb_id / "parsed" / doc_id
    parsed_dir.mkdir(parents=True, exist_ok=True)

    # Write text files
    (parsed_dir / "text_raw.txt").write_text(text_raw, encoding="utf-8")
    (parsed_dir / "text_norm.txt").write_text(text_norm, encoding="utf-8")

    # Write elements as JSON
    elements_data = [
        {
            "element_id": elem.element_id,
            "element_type": elem.element_type,
            "text": elem.text,
            "metadata": elem.metadata,
            "page_number": elem.page_number,
            "parent_id": elem.parent_id
        }
        for elem in elements
    ]
    (parsed_dir / "elements.json").write_text(
        json.dumps(elements_data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
