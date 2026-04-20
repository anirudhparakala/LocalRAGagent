"""Ingest job status endpoints."""

import json
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Request

from ..jobs.store import JobRecord
from ..models import JobStatus

router = APIRouter()


def _record_to_status(record: JobRecord) -> JobStatus:
    return JobStatus(
        job_id=record.job_id,
        ckb_id=record.ckb_id,
        status=record.status,
        created_at=record.created_at,
        completed_at=record.completed_at,
        sources_total=record.sources_total,
        sources_done=record.sources_done,
        sources_failed=record.sources_failed,
        error=record.error,
        result=json.loads(record.result_json) if record.result_json else None,
    )


@router.get("/ckbs/{ckb_id}/jobs", response_model=List[JobStatus])
def list_jobs(ckb_id: str, request: Request):
    job_store = request.app.state.job_store
    records = job_store.list_for_ckb(ckb_id)
    return [_record_to_status(r) for r in records]


@router.get("/ckbs/{ckb_id}/jobs/{job_id}", response_model=JobStatus)
def get_job(ckb_id: str, job_id: str, request: Request):
    job_store = request.app.state.job_store
    record = job_store.get(job_id)
    if record is None or record.ckb_id != ckb_id:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found for CKB {ckb_id!r}")
    return _record_to_status(record)
