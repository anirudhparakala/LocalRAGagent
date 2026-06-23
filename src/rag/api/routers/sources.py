"""Source endpoints: list, URL ingest, file upload, delete."""

import json
import tempfile
import uuid
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request, UploadFile

from ...db.connection import get_db
from ...db.ops_chunk import get_chunk_ids_for_source, delete_chunks_for_source
from ...db.ops_edge import delete_edges_for_chunks
from ...db.ops_source import delete_source_cascade, get_source
from ...index.bm25_store import BM25Store
from ...index.qdrant_store import QdrantStore
from ..jobs.runner import submit_ingest_job
from ..jobs.store import JobStore
from ..models import IngestURLRequest, JobAccepted, SourceRecord

router = APIRouter()

_ALLOWED_EXTENSIONS = {".pdf", ".txt", ".html", ".md", ".docx"}


def _make_bm25_refresh(app, ckb_config):
    """Return a callback that reloads the BM25 index for a CKB into app cache."""
    def _refresh(ckb_id: str) -> None:
        store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        try:
            store.load()
        except Exception:
            store = None
        with app.state.bm25_cache_lock:
            app.state.bm25_cache[ckb_id] = store
    return _refresh


def _ckb_exists(base_dir: Path, ckb_id: str) -> bool:
    return (base_dir / ckb_id / "data.db").exists()


@router.post("/ckbs/{ckb_id}/sources", response_model=JobAccepted, status_code=202)
def ingest_urls(ckb_id: str, body: IngestURLRequest, request: Request):
    ckb_config = request.app.state.ckb_config
    job_store: JobStore = request.app.state.job_store

    if not _ckb_exists(ckb_config.ckb_base_dir, ckb_id):
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")

    running = [r for r in job_store.list_for_ckb(ckb_id) if r.status == "running"]
    if running:
        raise HTTPException(status_code=409, detail="Ingest already in progress for this CKB")

    record = job_store.create(ckb_id, sources_total=len(body.urls))
    submit_ingest_job(
        job_store, record.job_id, ckb_id, body.urls, ckb_config,
        on_success=_make_bm25_refresh(request.app, ckb_config),
    )
    return JobAccepted(job_id=record.job_id)


@router.post("/ckbs/{ckb_id}/sources/upload", response_model=JobAccepted, status_code=202)
async def upload_file(ckb_id: str, request: Request, file: UploadFile):
    ckb_config = request.app.state.rag_config
    ckb_cfg = request.app.state.ckb_config
    job_store: JobStore = request.app.state.job_store

    if not _ckb_exists(ckb_cfg.ckb_base_dir, ckb_id):
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")

    # Extension check before reading bytes
    ext = Path(file.filename or "").suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=422, detail="Unsupported file type")

    content = await file.read()

    upload_max_bytes = request.app.state.rag_config.api.get("upload_max_bytes", 52428800)
    if len(content) > upload_max_bytes:
        raise HTTPException(status_code=413, detail="File too large")

    upload_tmp_dir_cfg = request.app.state.rag_config.api.get("upload_tmp_dir")
    tmp_dir = Path(upload_tmp_dir_cfg) if upload_tmp_dir_cfg else Path(tempfile.gettempdir())

    tmp_path = tmp_dir / f"{uuid.uuid4()}{ext}"
    tmp_path.write_bytes(content)

    synthetic_url = f"file://{tmp_path}"

    running = [r for r in job_store.list_for_ckb(ckb_id) if r.status == "running"]
    if running:
        tmp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=409, detail="Ingest already in progress for this CKB")

    record = job_store.create(ckb_id, sources_total=1)
    submit_ingest_job(
        job_store,
        record.job_id,
        ckb_id,
        [synthetic_url],
        ckb_cfg,
        cleanup_paths=[tmp_path],
        on_success=_make_bm25_refresh(request.app, ckb_cfg),
    )
    return JobAccepted(job_id=record.job_id)


@router.get("/ckbs/{ckb_id}/sources", response_model=List[SourceRecord])
def list_sources(ckb_id: str, request: Request):
    ckb_config = request.app.state.ckb_config
    base_dir = ckb_config.ckb_base_dir
    db_path = base_dir / ckb_id / "data.db"
    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")

    conn = get_db(db_path)
    try:
        rows = conn.execute("""
            SELECT s.source_id, s.url_original, s.url_final, s.status,
                   s.fetched_at, s.error_reason,
                   COUNT(c.chunk_id) as chunk_count,
                   ms.quality_tier
            FROM source s
            LEFT JOIN doc d ON d.source_id = s.source_id
            LEFT JOIN chunk c ON c.doc_id = d.doc_id AND c.active = 1
            LEFT JOIN metrics_source ms
              ON ms.source_id = s.source_id
              AND ms.ingest_run_id = (
                SELECT ingest_run_id FROM metrics_source
                WHERE source_id = s.source_id
                ORDER BY rowid DESC LIMIT 1
              )
            WHERE s.ckb_id = ?
            GROUP BY s.source_id, s.url_original, s.url_final, s.status,
                     s.fetched_at, s.error_reason, ms.quality_tier
            ORDER BY s.fetched_at DESC
        """, (ckb_id,)).fetchall()
    finally:
        conn.close()

    return [
        SourceRecord(
            source_id=r[0],
            url_original=r[1],
            url_final=r[2],
            status=r[3],
            fetched_at=r[4],
            error_reason=r[5],
            chunk_count=r[6] or 0,
            quality_tier=r[7],
        )
        for r in rows
    ]


@router.delete("/ckbs/{ckb_id}/sources/{source_id}", status_code=200)
def delete_source(ckb_id: str, source_id: str, request: Request):
    ckb_config = request.app.state.ckb_config
    job_store: JobStore = request.app.state.job_store
    base_dir = ckb_config.ckb_base_dir
    db_path = base_dir / ckb_id / "data.db"

    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")

    running = [r for r in job_store.list_for_ckb(ckb_id) if r.status == "running"]
    if running:
        raise HTTPException(status_code=409, detail="Ingest in progress — cannot delete source now")

    conn = get_db(db_path)
    try:
        source = get_source(conn, source_id)
        if source is None or source.get("ckb_id") != ckb_id:
            raise HTTPException(status_code=404, detail=f"Source {source_id!r} not found in CKB {ckb_id!r}")

        # Step 1: collect chunk IDs before cascade delete
        chunk_ids = get_chunk_ids_for_source(conn, source_id)

        # Steps 2-6: cascade delete in SQLite (BEGIN/COMMIT inside)
        counts = delete_source_cascade(conn, source_id)
    finally:
        conn.close()

    # Step 7: delete Qdrant points
    qs = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
    try:
        qs.delete_chunks_by_ids(chunk_ids)
    finally:
        qs.close()

    # Step 8: rebuild BM25 from remaining chunks
    conn2 = get_db(db_path)
    try:
        bm25 = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
        rebuilt_count = bm25.rebuild_from_chunks(conn2)
    finally:
        conn2.close()

    return {
        "source_id": source_id,
        "chunks_deleted": counts.get("chunks_deleted", 0),
        "edges_deleted": counts.get("edges_deleted", 0),
        "bm25_rebuilt": True,
    }
