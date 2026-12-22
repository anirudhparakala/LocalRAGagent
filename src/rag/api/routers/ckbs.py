"""CKB CRUD endpoints."""

import shutil
import time
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request

from ...db.connection import get_db
from ...index.qdrant_store import QdrantStore
from ... import main as rag_main
from ..models import CKBCreateRequest, CKBSummary

router = APIRouter()


def _ckb_base_dir(request: Request) -> Path:
    return request.app.state.ckb_config.ckb_base_dir


def _ckb_db_path(base_dir: Path, ckb_id: str) -> Path:
    return base_dir / ckb_id / "data.db"


def _read_ckb_summary(db_path: Path, ckb_id: str) -> CKBSummary:
    conn = get_db(db_path)
    try:
        row = conn.execute(
            "SELECT ckb_id, name, created_at, build_status FROM ckb WHERE ckb_id = ?",
            (ckb_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found in DB")

        source_count = conn.execute(
            "SELECT COUNT(*) FROM source WHERE ckb_id = ? AND status = 'done'",
            (ckb_id,),
        ).fetchone()[0]

        chunk_count = conn.execute(
            "SELECT COUNT(*) FROM chunk WHERE ckb_id = ? AND active = 1",
            (ckb_id,),
        ).fetchone()[0]
    finally:
        conn.close()

    return CKBSummary(
        ckb_id=row[0],
        name=row[1],
        created_at=row[2] or "",
        build_status=row[3] or "pending",
        source_count=source_count,
        chunk_count=chunk_count,
    )


@router.get("/ckbs", response_model=List[CKBSummary])
def list_ckbs(request: Request):
    base_dir = _ckb_base_dir(request)
    if not base_dir.exists():
        return []

    summaries = []
    for subdir in sorted(base_dir.iterdir()):
        if not subdir.is_dir():
            continue
        db_path = subdir / "data.db"
        if not db_path.exists():
            continue
        try:
            summaries.append(_read_ckb_summary(db_path, subdir.name))
        except Exception:
            continue
    return summaries


@router.post("/ckbs", response_model=CKBSummary, status_code=201)
def create_ckb(body: CKBCreateRequest, request: Request):
    base_dir = _ckb_base_dir(request)
    db_path = _ckb_db_path(base_dir, body.ckb_id)

    if db_path.exists():
        raise HTTPException(status_code=409, detail=f"CKB {body.ckb_id!r} already exists")

    ckb_config = request.app.state.ckb_config
    rag_main.create_ckb(body.ckb_id, body.ckb_name, ckb_config)
    return _read_ckb_summary(db_path, body.ckb_id)


@router.get("/ckbs/{ckb_id}", response_model=CKBSummary)
def get_ckb(ckb_id: str, request: Request):
    base_dir = _ckb_base_dir(request)
    db_path = _ckb_db_path(base_dir, ckb_id)
    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")
    return _read_ckb_summary(db_path, ckb_id)


@router.delete("/ckbs/{ckb_id}", status_code=204)
def delete_ckb(ckb_id: str, request: Request):
    base_dir = _ckb_base_dir(request)
    db_path = _ckb_db_path(base_dir, ckb_id)
    if not db_path.exists():
        raise HTTPException(status_code=404, detail=f"CKB {ckb_id!r} not found")

    ckb_config = request.app.state.ckb_config

    # Delete Qdrant collection, then evict the shared client so the storage
    # directory can be removed and a future re-create starts with a fresh client.
    qs = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
    qs.delete_collection()
    qs.evict_from_registry()  # releases the portalocker so rmtree can delete .lock

    # Windows: give the file handle a moment to release before rmtree
    try:
        shutil.rmtree(base_dir / ckb_id, ignore_errors=True)
    except PermissionError:
        time.sleep(0.1)
        shutil.rmtree(base_dir / ckb_id)

    with request.app.state.bm25_cache_lock:
        request.app.state.bm25_cache.pop(ckb_id, None)
