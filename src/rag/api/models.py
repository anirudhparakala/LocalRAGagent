"""Pydantic request/response schemas for the RAG API layer.

Pydantic is permitted here only. All other modules use @dataclass.
"""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# CP-API-01 — CKB schemas
# ---------------------------------------------------------------------------

class CKBCreateRequest(BaseModel):
    ckb_id: str = Field(..., pattern=r"^[a-z0-9_-]{1,64}$")
    ckb_name: str = Field(..., max_length=200)


class CKBSummary(BaseModel):
    ckb_id: str
    name: str
    created_at: str
    build_status: str
    source_count: int
    chunk_count: int


class HealthResponse(BaseModel):
    status: str        # "ok" | "degraded"
    qdrant: bool
    ollama_embed: bool
    ollama_generate: bool
    checks: dict       # raw detail per service


# ---------------------------------------------------------------------------
# CP-API-02 — Ingest job schemas
# ---------------------------------------------------------------------------

class IngestURLRequest(BaseModel):
    urls: List[str] = Field(..., min_length=1, max_length=50)


class JobAccepted(BaseModel):
    job_id: str
    status: str = "queued"


class JobStatus(BaseModel):
    job_id: str
    ckb_id: str
    status: str
    created_at: str
    completed_at: Optional[str]
    sources_total: int
    sources_done: int
    sources_failed: int
    error: Optional[str]
    result: Optional[dict]   # IngestResult as dict when done, else null


class SourceRecord(BaseModel):
    source_id: str
    url_original: str
    url_final: Optional[str]
    status: str
    chunk_count: int
    quality_tier: Optional[str]
    fetched_at: Optional[str]
    error_reason: Optional[str]


# ---------------------------------------------------------------------------
# CP-API-05 — Session + query schemas
# ---------------------------------------------------------------------------

class CreateSessionRequest(BaseModel):
    ckb_ids: List[str] = Field(..., min_length=1, max_length=5)
    answer_mode: Literal["short", "long"] = "short"


class SessionInfo(BaseModel):
    session_id: str
    ckb_ids: List[str]
    answer_mode: str
    turn_count: int
    created_at: str
    last_updated_at: str


class QueryRequest(BaseModel):
    text: str = Field(..., max_length=2000)
    stream: bool = True


class QueryResponse(BaseModel):
    """Used when stream=False only."""
    answer: str
    citations: List[dict]
    not_found: bool
    turn_number: int
    timings_ms: dict
    retry: bool = False
