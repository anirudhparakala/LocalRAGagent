"""Token estimation per PHASE1_CKB_BUILD_SPEC.md §16.1.

token_estimate = len(text_norm) // chars_per_token
"""

from ..config import CKBConfig


def estimate_tokens(text_norm: str, config: CKBConfig) -> int:
    """Estimate token count from normalized text length.

    Args:
        text_norm: Normalized text (used for embedding/BM25/reranking)
        config: CKB configuration with token_estimation.chars_per_token

    Returns:
        Estimated token count (>= 1 for non-empty text)
    """
    chars_per_token = config.runtime.get("token_estimation", {}).get("chars_per_token", 4)
    if not text_norm:
        return 0
    return max(1, len(text_norm) // chars_per_token)
