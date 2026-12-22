"""Retrieval plan builder.

Per CP-16, PHASE2_RAG_BUILD_SPEC.md Step 3.

Changes from CP-07:
  - QueryForms: removed filter_query; added expanded_terms + must_have_terms
  - must_have_terms derived locally (evidence/verification + quoted strings)
  - soft_boosts.boost_doc_ids from qur.boost_doc_ids (was hardcoded [])
  - soft_boosts.boost_terms always [] (reserved for future use)
  - ckb_ids read from session.ckb_ids directly (unchanged)
"""

import re

from ..models.schemas import (
    Budgets,
    CoverageConfig,
    Exclusions,
    FusionConfig,
    GraphPolicyConfig,
    HardFilters,
    QueryForms,
    QueryUnderstandingResult,
    RerankConfig,
    RetrievalPlan,
    SessionState,
    SoftBoosts,
)


def _derive_must_have_terms(qur: QueryUnderstandingResult) -> list:
    """Extract quoted strings from standalone_query for evidence/verification intents."""
    if qur.intent_label not in ("evidence", "verification"):
        return []
    matches = re.findall(r'"([^"]+)"|\'([^\']+)\'', qur.standalone_query)
    return [m[0] or m[1] for m in matches]


def build_retrieval_plan(
    qur: QueryUnderstandingResult,
    session: SessionState,
    rag_config: dict,
) -> RetrievalPlan:
    """Build retrieval plan from rag_config defaults.

    Copies qur.grounding_mode and qur.intent_label onto the plan for downstream
    access.  Derives must_have_terms from intent + quoted strings locally.

    Args:
        qur: QueryUnderstandingResult from understand_query
        session: SessionState
        rag_config: RAGConfig dataclass (retrieval_profiles_v1)

    Returns:
        RetrievalPlan
    """
    retrieval_fusion = rag_config.retrieval_and_fusion
    dedup_diversity = rag_config.dedup_and_diversity
    reranking = rag_config.reranking
    graph_expansion = rag_config.graph_expansion

    profile = "normal"
    rerank_profile = reranking.get("profiles", {}).get(profile, {})
    graph_profile = graph_expansion.get("profiles", {}).get(profile, {})

    # Query forms — no filter_query; include expanded_terms and must_have_terms
    must_have_terms = _derive_must_have_terms(qur)
    query_forms = QueryForms(
        bm25_query=qur.standalone_query,
        dense_query=qur.standalone_query,
        expanded_terms=list(qur.expanded_terms),
        must_have_terms=must_have_terms,
    )

    # Hard filters
    hard_filters = HardFilters(
        ckb_ids=session.ckb_ids,
        doc_types=[],
        languages=[],
        time_range=None,
        quality_tiers=["OK", "DEGRADED"],
    )

    # Exclusions
    exclusions = Exclusions(
        exclude_boilerplate=dedup_diversity.get("exclusions", {}).get("exclude_boilerplate", True),
        exclude_duplicates=dedup_diversity.get("exclusions", {}).get("exclude_duplicates", True),
        exclude_chunk_ids=[],
    )

    # Soft boosts — boost_doc_ids from QUR; boost_terms always []
    soft_boosts = SoftBoosts(
        boost_doc_ids=list(qur.boost_doc_ids),
        boost_terms=[],
        recency_weight=0.0,
    )

    # Budgets
    hybrid = retrieval_fusion.get("hybrid_components", {})
    budgets = Budgets(
        retrieval_time_ms=rag_config.time_budgets.get("budgets_ms", {}).get("retrieval", 400),
        n_bm25=hybrid.get("bm25", {}).get("top_k_candidates", 50),
        n_dense=hybrid.get("dense", {}).get("top_k_candidates", 80),
        n_warm=retrieval_fusion.get("warm_start", {}).get("top_k", 10),
        union_cap=retrieval_fusion.get("union_cap", 200),
    )

    # Fusion config
    fusion = FusionConfig(
        method=retrieval_fusion.get("fusion", {}).get("method", "rrf"),
        rrf_k=retrieval_fusion.get("fusion", {}).get("rrf_k", 60),
    )

    # Rerank config
    evidence_output = reranking.get("evidence_output", {})
    k_evidence = (
        evidence_output.get("k_evidence_short", 10)
        if session.answer_mode == "short"
        else evidence_output.get("k_evidence_long", 14)
    )
    intent = qur.intent_label
    intent_map = dedup_diversity.get("max_per_doc_post_rerank_by_intent", {})
    max_per_doc_post = intent_map.get(intent, dedup_diversity.get("max_per_doc_post_rerank", 2))

    rerank = RerankConfig(
        enabled=reranking.get("enabled", True),
        k_rerank_in=rerank_profile.get("k_rerank_in", 75),
        k_evidence=k_evidence,
        max_per_doc_post_rerank=max_per_doc_post,
        max_per_doc_pre_rerank=dedup_diversity.get("max_per_doc_pre_rerank", 3),
    )

    # Coverage config
    coverage = CoverageConfig(
        min_doc_diversity=2,
        min_sources=1,
    )

    # Graph policy — both config AND intent must allow expansion
    graph_common = graph_expansion.get("common", {})
    config_graph_enabled = graph_common.get("graph_enabled", True)
    enabled_for_intents = graph_common.get("enabled_for_intents", ["explanation", "timeline", "continuity"])
    intent_enables_graph = qur.intent_label in enabled_for_intents
    graph_enabled = config_graph_enabled and intent_enables_graph

    entity_cfg = graph_expansion.get("entity", {})

    graph_policy = GraphPolicyConfig(
        enabled=graph_enabled,
        seed_k=graph_profile.get("seed_k", 6),
        depth_adjacent_parent=graph_profile.get("depth", {}).get("adjacent_parent", 1),
        depth_explicit=graph_profile.get("depth", {}).get("explicit", 1),
        per_seed_cap=graph_profile.get("caps", {}).get("per_seed_cap", 2),
        expansion_cap_total=graph_profile.get("caps", {}).get("expansion_cap_total", 12),
        mini_rerank=graph_common.get("mini_rerank_expansions", True),
        edge_allowlist=graph_expansion.get("edge_types", ["adjacent", "parent", "explicit"]),
        entity_enabled=bool(entity_cfg.get("enabled", False)),
        entity_per_seed_cap=entity_cfg.get("per_seed_cap", 1),
        entity_min_df=entity_cfg.get("min_df", 2),
        entity_max_df=entity_cfg.get("max_df", 30),
        entity_labels=tuple(entity_cfg.get("labels", [])),
        entity_bonus=entity_cfg.get("bonus", 0.15),
    )

    degraded_rrf_penalty = retrieval_fusion.get("degraded_rrf_penalty", 0.0)

    return RetrievalPlan(
        query_forms=query_forms,
        hard_filters=hard_filters,
        exclusions=exclusions,
        soft_boosts=soft_boosts,
        budgets=budgets,
        fusion=fusion,
        rerank=rerank,
        coverage=coverage,
        graph_policy=graph_policy,
        grounding_mode=qur.grounding_mode,
        intent_label=qur.intent_label,
        degraded_rrf_penalty=degraded_rrf_penalty,
    )
