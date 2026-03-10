"""Retrieval plan builder.

Per CP-07, PHASE2_RAG_BUILD_SPEC.md Step 3.
"""

from ..models.schemas import (
    QueryUnderstandingResult,
    SessionState,
    RetrievalPlan,
    QueryForms,
    HardFilters,
    Exclusions,
    SoftBoosts,
    Budgets,
    FusionConfig,
    RerankConfig,
    CoverageConfig,
    GraphPolicyConfig,
)


def build_retrieval_plan(
    qur: QueryUnderstandingResult,
    session: SessionState,
    rag_config: dict,
) -> RetrievalPlan:
    """Build retrieval plan from rag_config defaults.

    Per CP-07: fills all schema fields from rag_config defaults.
    Copies qur.grounding_mode and qur.intent_label onto the plan for downstream access.

    Args:
        qur: QueryUnderstandingResult from understand_query
        session: SessionState
        rag_config: RAGConfig dict (retrieval_profiles_v1)

    Returns:
        RetrievalPlan
    """
    # Extract config sections (rag_config is RAGConfig dataclass)
    retrieval_fusion = rag_config.retrieval_and_fusion
    dedup_diversity = rag_config.dedup_and_diversity
    reranking = rag_config.reranking
    graph_expansion = rag_config.graph_expansion

    # Determine profile (normal vs deep) - default to normal for CP-07
    profile = "normal"
    rerank_profile = reranking.get("profiles", {}).get(profile, {})
    graph_profile = graph_expansion.get("profiles", {}).get(profile, {})

    # Query forms (CP-07: all forms are identical, no expansion)
    query_forms = QueryForms(
        bm25_query=qur.standalone_query,
        dense_query=qur.standalone_query,
        filter_query=qur.standalone_query,
    )

    # Hard filters
    hard_filters = HardFilters(
        ckb_ids=session.ckb_ids,
        doc_types=[],  # No filters in CP-07 minimal
        languages=[],
        time_range=None,
        quality_tiers=["OK", "DEGRADED"],  # Include both by default
    )

    # Exclusions
    exclusions = Exclusions(
        exclude_boilerplate=dedup_diversity.get("exclusions", {}).get("exclude_boilerplate", True),
        exclude_duplicates=dedup_diversity.get("exclusions", {}).get("exclude_duplicates", True),
        exclude_chunk_ids=[],
    )

    # Soft boosts (warm-start not used in first turn)
    soft_boosts = SoftBoosts(
        boost_doc_ids=[],  # Populated from session.last_cited_doc_ids in follow-ups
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
    rerank = RerankConfig(
        enabled=reranking.get("enabled", True),
        k_rerank_in=rerank_profile.get("k_rerank_in", 75),
        k_evidence=k_evidence,
        max_per_doc_post_rerank=dedup_diversity.get("max_per_doc_post_rerank", 2),
        max_per_doc_pre_rerank=dedup_diversity.get("max_per_doc_pre_rerank", 3),
    )

    # Coverage config
    coverage = CoverageConfig(
        min_doc_diversity=2,
        min_sources=1,
    )

    # Graph policy
    graph_common = graph_expansion.get("common", {})
    graph_policy = GraphPolicyConfig(
        enabled=graph_common.get("graph_enabled", True),
        seed_k=graph_profile.get("seed_k", 6),
        depth_adjacent_parent=graph_profile.get("depth", {}).get("adjacent_parent", 1),
        depth_explicit=graph_profile.get("depth", {}).get("explicit", 1),
        per_seed_cap=graph_profile.get("caps", {}).get("per_seed_cap", 2),
        expansion_cap_total=graph_profile.get("caps", {}).get("expansion_cap_total", 12),
    )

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
    )
