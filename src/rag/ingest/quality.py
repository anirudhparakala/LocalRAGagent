"""Document quality evaluation.

Per PHASE1_CKB_BUILD_SPEC.md §9.1 (viability) and §9.2 (quality score).
"""

from dataclasses import dataclass
from typing import Dict, List
import re
import zlib

from ..models.elements import DocumentElement
from ..config import CKBConfig


# Mapping from parser_used string to config key for parser confidence
# PQ-03: unstructured_pdf now maps to its own key (0.65), distinct from HTML unstructured (0.70)
_PARSER_USED_TO_CONFIG_KEY = {
    "unstructured": "unstructured",
    "unstructured_pdf": "unstructured_pdf",   # PQ-03: separate key for PDF path (0.65)
    "trafilatura": "trafilatura",
    "unstructured_rendered": "unstructured",  # + rendered_bonus
    "trafilatura_rendered": "trafilatura",     # + rendered_bonus
    "pymupdf": "pymupdf",
    "pdfplumber": "pdfplumber",
    "grobid": "grobid",
}


@dataclass
class QualityResult:
    """Result of quality evaluation.

    Attributes:
        score: Quality score in [0, 1]
        tier: Quality tier (OK, DEGRADED, FAILED)
        signals: Dict of quality signals and their raw values
    """
    score: float
    tier: str
    signals: Dict[str, float]


def evaluate_quality(
    text_raw: str,
    text_norm: str,
    elements: List[DocumentElement],
    parser_used: str,
    config: CKBConfig
) -> QualityResult:
    """Evaluate document quality with viability test and scoring.

    Args:
        text_raw: Raw concatenated text
        text_norm: Normalized text
        elements: List of DocumentElement objects
        parser_used: Name of parser used (unstructured, trafilatura, etc.)
        config: CKB configuration object

    Returns:
        QualityResult with score, tier, and signals
    """
    # Get config values
    runtime = config.runtime
    viability = runtime.get("viability", {})
    quality_cfg = runtime.get("quality", {})

    viable_min_chars = viability.get("viable_min_chars", 1000)
    # API-fetched content (structured, official source) uses a lower length threshold
    if parser_used == "api":
        viable_min_chars = viability.get("api_viable_min_chars", 200)
    alpha_min_ratio = viability.get("alpha_min_ratio", 0.50)
    boilerplate_dominance_ratio = viability.get("boilerplate_dominance_ratio", 0.60)

    # Viability test (§9.1)
    viable, viability_reason = _check_viability(
        text_norm,
        viable_min_chars,
        alpha_min_ratio,
        boilerplate_dominance_ratio
    )

    if not viable:
        return QualityResult(
            score=0.0,
            tier="FAILED",
            signals={"viability_reason": viability_reason}
        )

    # Quality score calculation (§9.2)
    weights = quality_cfg.get("weights", {})
    feature_norm = quality_cfg.get("feature_normalization", {})
    parser_confidence_map = quality_cfg.get("parser_confidence_map", {})

    # Extract features
    features = _extract_quality_features(
        text_norm,
        elements,
        parser_used,
        feature_norm,
        parser_confidence_map
    )

    # Compute weighted score
    score = (
        weights.get("w_len", 0.15) * features["f_len"] +
        weights.get("w_alpha", 0.20) * features["f_alpha"] +
        weights.get("w_boiler", 0.15) * features["f_boiler"] +
        weights.get("w_repeat", 0.15) * features["f_repeat"] +
        weights.get("w_struct", 0.15) * features["f_struct"] +
        weights.get("w_parse", 0.20) * features["f_parse"]
    )

    # Clamp to [0, 1]
    score = max(0.0, min(1.0, score))

    # Determine tier
    ok_threshold = quality_cfg.get("ok_threshold", 0.55)
    if score >= ok_threshold:
        tier = "OK"
    else:
        tier = "DEGRADED"

    return QualityResult(score=score, tier=tier, signals=features)


def _check_viability(text_norm: str, min_chars: int, alpha_min: float, boiler_dom: float) -> tuple[bool, str]:
    """Check if document meets viability requirements.

    Args:
        text_norm: Normalized text
        min_chars: Minimum character count
        alpha_min: Minimum alphabetic character ratio
        boiler_dom: Maximum boilerplate dominance ratio

    Returns:
        Tuple of (viable: bool, reason: str)
    """
    # Check minimum length
    if len(text_norm) < min_chars:
        return False, f"too_short_{len(text_norm)}_chars"

    # Check alphabetic ratio
    alpha_chars = sum(1 for c in text_norm if c.isalpha())
    alpha_ratio = alpha_chars / len(text_norm) if len(text_norm) > 0 else 0.0

    if alpha_ratio < alpha_min:
        return False, f"low_alpha_{alpha_ratio:.2f}"

    # Boilerplate dominance check — denominator is non-empty lines only
    non_empty_lines = [line for line in text_norm.split('\n') if line.strip()]
    if non_empty_lines:
        short_lines = [line for line in non_empty_lines if len(line) < 50]
        short_line_ratio = len(short_lines) / len(non_empty_lines)
        if short_line_ratio > boiler_dom:
            return False, f"boilerplate_dominated_{short_line_ratio:.2f}"

    return True, "viable"


def _extract_quality_features(
    text_norm: str,
    elements: List[DocumentElement],
    parser_used: str,
    feature_norm: Dict,
    parser_confidence_map: Dict
) -> Dict[str, float]:
    """Extract 6 quality features.

    Args:
        text_norm: Normalized text
        elements: List of DocumentElement objects
        parser_used: Parser name
        feature_norm: Feature normalization config
        parser_confidence_map: Parser confidence scores

    Returns:
        Dict of feature name -> normalized score [0, 1]
    """
    # f_len: Length signal (normalized by cap)
    f_len_cap = feature_norm.get("f_len_cap_chars", 50000)
    f_len = min(len(text_norm), f_len_cap) / f_len_cap

    # f_alpha: Alphabetic character ratio
    alpha_chars = sum(1 for c in text_norm if c.isalpha())
    f_alpha_raw = alpha_chars / len(text_norm) if len(text_norm) > 0 else 0.0
    f_alpha_floor = feature_norm.get("f_alpha_floor", 0.30)
    # Normalize: floor -> 0, 1.0 -> 1.0
    f_alpha = max(0.0, (f_alpha_raw - f_alpha_floor) / (1.0 - f_alpha_floor))

    # f_boiler: Compression ratio signal — lower compress_ratio = more repetitive = lower quality
    text_bytes = text_norm.encode('utf-8')
    if text_bytes:
        compressed = zlib.compress(text_bytes, level=6)
        compress_ratio = len(compressed) / len(text_bytes)
    else:
        compress_ratio = 1.0
    f_boiler_min = feature_norm.get("f_boiler_min_compress", 0.10)
    f_boiler_good = feature_norm.get("f_boiler_good_compress", 0.40)
    f_boiler = max(0.0, min(1.0, (compress_ratio - f_boiler_min) / (f_boiler_good - f_boiler_min)))

    # f_repeat: Type-token ratio (vocabulary richness)
    words = text_norm.lower().split()
    ttr = len(set(words)) / len(words) if words else 0.0
    f_ttr_cap = feature_norm.get("f_ttr_cap", 0.70)
    f_repeat = min(1.0, ttr / f_ttr_cap)

    # f_struct: Structural richness (diverse element types)
    element_types = set(elem.element_type for elem in elements)
    f_struct_cap = feature_norm.get("f_struct_richness_cap", 20)
    f_struct = min(len(element_types), f_struct_cap) / f_struct_cap

    # f_parse: Parser confidence with rendered bonus if applicable
    # Map parser_used to config key (handles PDF parsers: unstructured_pdf → unstructured, etc.)
    config_key = _PARSER_USED_TO_CONFIG_KEY.get(parser_used, parser_used)

    if "_rendered" in parser_used:
        # Rendered parsers get base confidence + rendered bonus
        base_conf = parser_confidence_map.get(config_key, 0.50)
        rendered_bonus = parser_confidence_map.get("rendered_bonus", 0.10)
        f_parse = min(1.0, base_conf + rendered_bonus)  # Cap at 1.0
    else:
        # Regular parsers (including PDF parsers)
        f_parse = parser_confidence_map.get(config_key, 0.50)

    return {
        "f_len": f_len,
        "f_alpha": f_alpha,
        "f_boiler": f_boiler,
        "f_repeat": f_repeat,
        "f_struct": f_struct,
        "f_parse": f_parse
    }
