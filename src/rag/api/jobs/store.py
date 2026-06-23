"""Thread-safe in-memory job registry."""

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class JobRecord:
    job_id: str
    ckb_id: str
    status: str          # "queued" | "running" | "done" | "failed"
    created_at: str
    completed_at: Optional[str]
    sources_total: int
    sources_done: int
    sources_failed: int
    error: Optional[str]
    result_json: Optional[str]   # serialized IngestResult on completion


_MAX_JOBS = 100


class JobStore:
    def __init__(self) -> None:
        self._jobs: Dict[str, JobRecord] = {}
        self._lock = threading.Lock()

    def create(self, ckb_id: str, sources_total: int) -> JobRecord:
        job_id = str(uuid.uuid4())
        record = JobRecord(
            job_id=job_id,
            ckb_id=ckb_id,
            status="queued",
            created_at=datetime.utcnow().isoformat(),
            completed_at=None,
            sources_total=sources_total,
            sources_done=0,
            sources_failed=0,
            error=None,
            result_json=None,
        )
        with self._lock:
            if len(self._jobs) >= _MAX_JOBS:
                # evict oldest by insertion order
                oldest_key = next(iter(self._jobs))
                del self._jobs[oldest_key]
            self._jobs[job_id] = record
        return record

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_for_ckb(self, ckb_id: str) -> List[JobRecord]:
        with self._lock:
            return [r for r in reversed(list(self._jobs.values())) if r.ckb_id == ckb_id]

    def update(self, job_id: str, **kwargs) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            for key, value in kwargs.items():
                setattr(record, key, value)
