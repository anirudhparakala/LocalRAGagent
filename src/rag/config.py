"""Configuration loader for RAG system."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml


def _resolve_ckb_base(runtime: dict) -> Path:
    """Resolve the absolute CKB base directory.

    Resolution order (first match wins):
    1. Environment variable CKB_BASE_DIR (resolved to absolute)
    2. ckb_config.yaml key runtime.ckb_base_dir (if present and non-null)
    3. Default: Path(os.getcwd()).resolve() / "ckb"

    Args:
        runtime: The runtime dict from CKBConfig (or an empty dict).

    Returns:
        Absolute Path to the CKB base directory.
    """
    env = os.environ.get("CKB_BASE_DIR")
    if env:
        return Path(env).resolve()
    yaml_val = runtime.get("ckb_base_dir")
    if yaml_val:
        return Path(yaml_val).resolve()
    return Path(os.getcwd()).resolve() / "ckb"


@dataclass
class CKBConfig:
    """Configuration for Phase 1 CKB building."""

    config_version: str
    runtime: Dict[str, Any]
    # Resolved absolute path to the CKB base directory.
    # Default matches resolution rule #3 so that tests which construct
    # CKBConfig(config_version=..., runtime=...) directly continue to work
    # without supplying ckb_base_dir explicitly.  from_dict() always overrides
    # it via _resolve_ckb_base(), which honours the env-var and YAML-key rules.
    ckb_base_dir: Path = field(
        default_factory=lambda: Path(os.getcwd()).resolve() / "ckb"
    )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CKBConfig":
        """Load from parsed YAML dict."""
        defaults = data.get("ckb_config_yaml_defaults", {})
        runtime = defaults.get("runtime", {})
        return cls(
            config_version=defaults.get("config_version", "phase1_v1"),
            runtime=runtime,
            ckb_base_dir=_resolve_ckb_base(runtime),
        )


@dataclass
class RAGConfig:
    """Configuration for Phase 2 RAG query pipeline."""

    models: Dict[str, Any]
    retrieval_and_fusion: Dict[str, Any]
    dedup_and_diversity: Dict[str, Any]
    reranking: Dict[str, Any]
    graph_expansion: Dict[str, Any]
    context_packaging_budgets: Dict[str, Any]
    early_exits_and_not_found_policy: Dict[str, Any]
    time_budgets: Dict[str, Any]
    caching: Dict[str, Any]
    session: Dict[str, Any]
    token_estimation: Dict[str, Any]
    api: Dict[str, Any] = field(default_factory=dict)
    query: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGConfig":
        """Load from parsed YAML dict."""
        profiles = data.get("retrieval_profiles_v1", {})
        return cls(
            models=profiles.get("models", {}),
            retrieval_and_fusion=profiles.get("retrieval_and_fusion", {}),
            dedup_and_diversity=profiles.get("dedup_and_diversity", {}),
            reranking=profiles.get("reranking", {}),
            graph_expansion=profiles.get("graph_expansion", {}),
            context_packaging_budgets=profiles.get("context_packaging_budgets", {}),
            early_exits_and_not_found_policy=profiles.get("early_exits_and_not_found_policy", {}),
            time_budgets=profiles.get("time_budgets", {}),
            caching=profiles.get("caching", {}),
            session=profiles.get("session", {}),
            token_estimation=profiles.get("token_estimation", {}),
            api=data.get("api", {}),
            query=profiles.get("query", {}),
        )


def load_ckb_config(config_path: Path = None) -> CKBConfig:
    """Load CKB configuration from YAML file.

    Args:
        config_path: Path to ckb_config.yaml (defaults to config/ckb_config.yaml)

    Returns:
        Parsed CKBConfig object
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "ckb_config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return CKBConfig.from_dict(data)


def load_rag_config(config_path: Path = None) -> RAGConfig:
    """Load RAG configuration from YAML file.

    Args:
        config_path: Path to rag_config.yaml (defaults to config/rag_config.yaml)

    Returns:
        Parsed RAGConfig object
    """
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "config" / "rag_config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return RAGConfig.from_dict(data)
