"""Phase 2 dataclasses for query pipeline.

Per PHASE2_RAG_BUILD_SPEC.md and docs/plan.md CP-16.
All schemas match spec exactly (post CP-16 migration).
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


# ===== Ingest summary (Phase 1) =====

@dataclass
class SourceSummary:
    """Per-source outcome summary returned in IngestResult."""
    url: str
    status: str          # "completed" | "failed" | "degraded" | "skipped"
    chunks_added: int
    error_reason: Optional[str]   # None when status != "failed"
    quality_tier: str             # "nominal" | "degraded" | "n/a"


# ===== Session (Step 1) =====

@dataclass
class TopicEntry:
    """Topic stack entry."""
    turn_number: int
    topic_phrase: str
    entity_mentions: List[str]


@dataclass
class EntityEntry:
    """Entity registry entry (spec-aligned field names)."""
    canonical: str          # was entity_text
    aliases: List[str]
    first_seen_turn: int    # was first_turn
    last_seen_turn: int     # was last_turn


@dataclass
class LastTurnAnchors:
    """Anchors from last turn for warm-start."""
    last_cited_chunk_ids: List[str]
    last_cited_doc_ids: List[str]
    last_outline: Optional[Dict[str, Any]]


@dataclass
class SessionState:
    """Session state for conversational QA."""
    session_id: str
    ckb_ids: List[str]
    answer_mode: str  # "short" or "long"
    topic_stack: List[TopicEntry]
    entity_registry: List[EntityEntry]
    last_turn_anchors: LastTurnAnchors
    turn_count: int
    created_at: str
    last_updated_at: str


# ===== Injection Detection =====

@dataclass
class InjectionResult:
    """Result of prompt-injection detection."""
    detected: bool
    matched_pattern_name: Optional[str]   # e.g. "ignore_instruction_override", None if not detected
    grounding_mode: str                    # "strict" if detected, "normal" otherwise


# ===== Query Understanding (Step 2) =====

@dataclass
class EntityMatch:
    """Detected entity (spec-aligned field names)."""
    canonical: str          # normalized entity name (lowercased, stripped)
    aliases: List[str]      # alternative forms seen in this query (always [] for single-turn NER)
    span: str               # original text span from query
    label: Optional[str]    # spaCy NER label (PERSON, ORG, GPE, DATE, etc.) or None if no spaCy


@dataclass
class TimeHints:
    """Temporal hints extracted from query (spec-aligned)."""
    before: Optional[str]           # ISO date or year upper bound, e.g. "2023"
    after: Optional[str]            # ISO date or year lower bound
    around: Optional[str]           # approximate date reference
    explicit_dates: List[str]       # all date strings extracted verbatim from query


@dataclass
class AmbiguityOption:
    """Clarification option for ambiguous query (spec-aligned)."""
    candidate_query: str        # was option_text; the rewritten query candidate
    confidence: float           # 0..1
    probe_doc_count: Optional[int]  # always None in CP-16 (probing deferred)


@dataclass
class QueryUnderstandingResult:
    """Result of query understanding step (spec-aligned, post CP-16)."""
    standalone_query: str
    intent_label: str                               # lookup, explanation, comparison, timeline, evidence, verification, other
    entities: List[EntityMatch]
    time_hints: TimeHints
    grounding_mode: str                             # "normal" or "strict"
    resolution_method: str                          # "direct", "probe", "clarify"
    needs_resolution: bool                          # True if coreference or ellipsis detected
    needs_decomposition: bool                       # always False in CP-16 (stub)
    subquestion_estimate: int                       # always 0 in CP-16 (stub)
    expanded_terms: List[str]                       # alias expansions from entity_registry
    boost_doc_ids: List[str]                        # from session.last_turn_anchors.last_cited_doc_ids
    ambiguity_candidates: Optional[List[AmbiguityOption]]  # None in CP-16 (probing deferred)


# ===== Retrieval Plan (Step 3) =====

@dataclass
class QueryForms:
    """Query variants for different retrievers (post CP-16)."""
    bm25_query: str
    dense_query: str
    expanded_terms: List[str]    # from QUR.expanded_terms
    must_have_terms: List[str]   # derived by planner (evidence/verification + quoted strings)


@dataclass
class HardFilters:
    """Hard filters for retrieval."""
    ckb_ids: List[str]
    doc_types: List[str]
    languages: List[str]
    time_range: Optional[Dict[str, str]]
    quality_tiers: List[str]


@dataclass
class Exclusions:
    """Exclusion rules."""
    exclude_boilerplate: bool
    exclude_duplicates: bool
    exclude_chunk_ids: List[str]


@dataclass
class SoftBoosts:
    """Soft ranking boosts."""
    boost_doc_ids: List[str]
    boost_terms: List[str]
    recency_weight: float


@dataclass
class RetrieverConfig:
    """Retriever budget config."""
    n_bm25: int
    n_dense: int
    n_warm: int
    union_cap: int


@dataclass
class FusionConfig:
    """Fusion method config."""
    method: str  # "rrf"
    rrf_k: int


@dataclass
class Budgets:
    """Retrieval budgets."""
    retrieval_time_ms: int
    n_bm25: int
    n_dense: int
    n_warm: int
    union_cap: int


@dataclass
class RerankConfig:
    """Reranking config."""
    enabled: bool
    k_rerank_in: int
    k_evidence: int
    max_per_doc_post_rerank: int
    max_per_doc_pre_rerank: int = 3


@dataclass
class CoverageConfig:
    """Coverage requirements."""
    min_doc_diversity: int
    min_sources: int


@dataclass
class GraphPolicyConfig:
    """Graph expansion policy."""
    enabled: bool
    seed_k: int
    depth_adjacent_parent: int
    depth_explicit: int
    per_seed_cap: int
    expansion_cap_total: int
    mini_rerank: bool = True                        # from rag_config common.mini_rerank_expansions
    edge_allowlist: List[str] = field(default_factory=lambda: ["adjacent", "parent", "explicit"])
                                                    # from rag_config graph_expansion.edge_types
    # CP-S02 entity expansion (from rag_config graph_expansion.entity.*)
    entity_enabled: bool = False
    entity_per_seed_cap: int = 1
    entity_min_df: int = 2
    entity_max_df: int = 30
    entity_labels: tuple = ()
    entity_bonus: float = 0.15


@dataclass
class ExpansionCandidate:
    """Candidate from graph expansion step."""
    chunk_id: str
    graph_seed_chunk_id: str    # chunk_id of the reranked seed that produced this expansion
    edge_type: str              # "adjacent" | "parent" | "explicit"
    doc_id: Optional[str] = None       # populated after batch fetch from SQLite
    ckb_id: Optional[str] = None       # populated after batch fetch from SQLite
    text_norm: Optional[str] = None    # populated after batch fetch from SQLite
    mini_rerank_score: float = 0.0     # populated by expand_graph() before returning


@dataclass
class RetrievalPlan:
    """Complete retrieval plan.

    Note: Includes grounding_mode and intent_label copied from QUR
    to avoid passing QUR through the entire pipeline.
    """
    query_forms: QueryForms
    hard_filters: HardFilters
    exclusions: Exclusions
    soft_boosts: SoftBoosts
    budgets: Budgets
    fusion: FusionConfig
    rerank: RerankConfig
    coverage: CoverageConfig
    graph_policy: GraphPolicyConfig
    # Added for downstream steps (not in spec schema but needed)
    grounding_mode: str  # "normal" or "strict"
    intent_label: str  # copied from QUR
    degraded_rrf_penalty: float = 0.0  # populated by planner.py from rag_config; MUST be last


# ===== Candidates (Step 4) =====

@dataclass
class Candidate:
    """Single candidate chunk."""
    chunk_id: str
    doc_id: str
    ckb_id: str
    rrf_score: float
    bm25_score: Optional[float]
    dense_score: Optional[float]
    source_retrievers: List[str]  # ["bm25", "dense", "warm"]
    warm_start: bool
    quality_tier: str = "nominal"  # "nominal" | "degraded"; populated in retriever.py


@dataclass
class RetrievalTrace:
    """Trace of retrieval step."""
    bm25_count: int
    dense_count: int
    warm_count: int
    union_count_pre_cap: int
    union_count_post_cap: int
    fusion_method: str
    time_ms: int


@dataclass
class CandidateSet:
    """Set of candidates from retrieval."""
    candidates: List[Candidate]
    trace: RetrievalTrace


# ===== Reranking (Step 5) =====

@dataclass
class EvidenceChunk:
    """Reranked evidence chunk."""
    chunk_id: str
    doc_id: str
    ckb_id: str
    rerank_score: float
    rerank_rank: int  # 1-based
    provenance: str  # "retrieval" or "graph_expansion"
    rrf_score: float = 0.0  # from RRF fusion; propagated from Candidate
    source_retrievers: List[str] = field(default_factory=list)  # ["bm25","dense","warm"]
    graph_seed_chunk_id: Optional[str] = None  # set only when provenance="graph_expansion" (CP-17)
    quality_tier: str = "nominal"  # "nominal" | "degraded"; copied from Candidate in reranker.py


@dataclass
class RerankTrace:
    """Trace of reranking step."""
    model_used: str  # "cross-encoder/ms-marco-MiniLM-L-6-v2" or "heuristic_fallback"
    batch_size: int  # cross-encoder batch size (0 for heuristic)
    rerank_time_ms: int  # total rerank wall time
    cache_hits: int  # always 0 in CP-15 (caching deferred)
    input_count: int  # = min(len(candidates), k_rerank_in)
    output_count: int  # evidence chunks emitted
    graph_expansions_added: int  # always 0 in CP-15
    graph_expansion_time_ms: int  # always 0 in CP-15


@dataclass
class NotFoundDecision:
    """Result of multi-signal not-found gate."""
    is_not_found: bool  # True when all 4 baseline signals fire, OR Signal 5 (low_top_chunk_relevance) fires alone
    fired_signals: List[str]  # names of signals that fired
    signal_values: Dict[str, float]  # computed metric value per signal
    partial_answer_possible: bool  # True when not is_not_found and at least one signal fired


@dataclass
class RerankedEvidenceList:
    """Reranked and filtered evidence."""
    evidence: List[EvidenceChunk]
    trace: RerankTrace


# ===== Context Packaging (Step 6) =====

@dataclass
class ContextChunk:
    """Chunk packaged for generation."""
    chunk_id: str
    text: str  # text_raw for display, possibly truncated
    citation_id: str  # e.g., "D1.C1"
    heading_path: List[str]
    page: Optional[int]
    truncated: bool = False  # True if text was truncated for token budget
    chunk_type: str = ""  # e.g., "paragraph", "table", "table_row"


@dataclass
class EvidenceBlock:
    """Document-level evidence block."""
    doc_id: str
    doc_label: str  # e.g., "D1"
    doc_title: str
    doc_url: str
    chunks: List[ContextChunk]


@dataclass
class CitationEntry:
    """Citation index entry."""
    citation_id: str  # e.g., "D1.C1"
    chunk_id: str
    doc_id: str
    doc_title: str = ""
    doc_url: str = ""


@dataclass
class BundleTrace:
    """Trace of packaging step."""
    evidence_token_count: int
    overhead_token_count: int
    total_prompt_tokens: int
    ctx_evidence_ratio_actual: float
    time_ms: int
    dropped_chunk_ids: List[str] = field(default_factory=list)  # Chunks dropped due to budget
    drop_reasons: Dict[str, str] = field(default_factory=dict)  # chunk_id -> reason
    budget_used_ratio: float = 0.0  # evidence_tokens / evidence_budget


@dataclass
class ContextBundle:
    """Packaged context for generation."""
    grounding_instructions: str
    query_block: str
    evidence_blocks: List[EvidenceBlock]
    citation_index: List[CitationEntry]
    trace: BundleTrace


# ===== Generation (Step 7) =====

@dataclass
class GenerationTrace:
    """Trace of generation step."""
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    time_ms: int
    temperature: float


@dataclass
class AnswerUnit:
    """Single unit in answer outline."""
    unit_index: int
    unit_type: str  # "bullet" or "paragraph"
    text_snippet: str  # first 200 chars
    citation_ids: List[str]
    chunk_ids: List[str]
    entities: List[str]  # deferred to CP-19


@dataclass
class AnswerOutlineMap:
    """Structured outline of generated answer."""
    units: List[AnswerUnit]


@dataclass
class GeneratedAnswer:
    """Generated answer with metadata."""
    final_text: str
    outline_map: AnswerOutlineMap
    generation_trace: GenerationTrace


# ===== Verification (Step 8) =====

@dataclass
class VerificationIssue:
    """Issue found during verification."""
    issue_type: str  # "invalid_citation", "low_coverage", "low_overlap"
    severity: str  # "error", "warning"
    detail: str
    unit_index: Optional[int]


@dataclass
class VerifiedAnswerResult:
    """Verified answer with status."""
    final_text: str
    outline_map: AnswerOutlineMap
    status: str  # "pass", "revised", "downgraded", "not_found"
    issues: List[VerificationIssue]
    revision_count: int
    has_degraded_evidence: bool = False
    citation_density: float = 1.0  # fraction of factual sentences with ≥1 citation
