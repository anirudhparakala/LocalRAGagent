"""SPA (Single Page Application) detection heuristics.

Per PHASE1_CKB_BUILD_SPEC.md §7.1 step 3 trigger.
"""

import re
from typing import Any


def detect_spa(raw_bytes: bytes, text_length: int, config: Any) -> bool:
    """Detect if HTML is likely an SPA shell requiring rendered fetch.

    Returns True if ANY of:
    (a) text_length < runtime.spa_detection.text_min (200)
    (b) script_tag_count > 10 AND text_length < text_min * 3
    (c) Empty container patterns: <div id="root"></div> or <div id="app"></div>

    Args:
        raw_bytes: Raw HTML content bytes
        text_length: Length of extracted text from basic parse
        config: CKBConfig object with runtime.spa_detection settings

    Returns:
        True if SPA detected, False otherwise
    """
    # Get config threshold
    text_min = config.runtime.get("spa_detection", {}).get("text_min", 200)

    # Rule (a): Text too short
    if text_length < text_min:
        return True

    # Decode bytes for pattern matching
    try:
        html_text = raw_bytes.decode('utf-8', errors='ignore')
    except Exception:
        # If decode fails, assume not SPA
        return False

    # Rule (b): High script density with moderate text — fires independently of Rule (a)
    # Rule (a) already covers text_length < text_min; Rule (b) catches the band [text_min, text_min*3)
    script_count = html_text.lower().count('<script')
    if script_count > 10 and text_length < text_min * 3:
        return True

    # Rule (c): Empty container patterns
    # Match <div id="root"></div> or <div id="root" ></div> (with optional whitespace)
    empty_root_pattern = r'<div\s+id=["\']root["\']\s*>\s*</div>'
    empty_app_pattern = r'<div\s+id=["\']app["\']\s*>\s*</div>'

    if re.search(empty_root_pattern, html_text, re.IGNORECASE):
        return True
    if re.search(empty_app_pattern, html_text, re.IGNORECASE):
        return True

    return False
