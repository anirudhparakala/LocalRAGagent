"""TurnResult dataclass aggregating all Phase 2 pipeline step outputs.

Per CP-18, docs/plan.md.
"""

from dataclasses import dataclass
from typing import Dict

from .schemas import (
    QueryUnderstandingResult,
    RetrievalPlan,
    CandidateSet,
    RerankedEvidenceList,
    NotFoundDecision,
    ContextBundle,
    GeneratedAnswer,
    VerifiedAnswerResult,
)


@dataclass
class TurnResult:
    """Aggregated output of a single pipeline turn (Steps 2-8).

    step_timings_ms keys (always present, int values):
        "understand", "plan", "retrieve", "rerank", "notfound",
        "package", "generate", "verify"
    """
    qur: QueryUnderstandingResult       # Step 2 output
    plan: RetrievalPlan                 # Step 3 output
    candidates: CandidateSet            # Step 4 output (.trace -> RetrievalTrace)
    evidence: RerankedEvidenceList      # Step 5 output (.trace -> RerankTrace)
    not_found_decision: NotFoundDecision  # evaluated after Step 5
    bundle: ContextBundle               # Step 6 output (.trace -> BundleTrace)
    answer: GeneratedAnswer             # Step 7 output (.generation_trace -> GenerationTrace)
    verified: VerifiedAnswerResult      # Step 8 output
    step_timings_ms: Dict[str, int]     # wall-time in ms per step
