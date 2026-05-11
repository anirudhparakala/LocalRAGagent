"""FastAPI application factory."""

import json
import shutil
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import load_ckb_config, load_rag_config
from ..db.connection import get_db
from ..index.bm25_store import BM25Store
from .routers import health, ckbs, sources, jobs, sessions
from .jobs.store import JobStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- startup ---
    ckb_config_path = Path("config/ckb_config.yaml")
    rag_config_path = Path("config/rag_config.yaml")

    app.state.ckb_config = load_ckb_config(ckb_config_path)
    app.state.rag_config = load_rag_config(rag_config_path)
    app.state.job_store = JobStore()

    # Build session_index: session_id → list of ckb_ids
    session_index: dict[str, list] = {}
    ckb_base_dir = app.state.ckb_config.ckb_base_dir

    if ckb_base_dir.exists():
        for subdir in ckb_base_dir.iterdir():
            if not subdir.is_dir():
                continue
            db_path = subdir / "data.db"
            if not db_path.exists():
                continue
            try:
                conn = get_db(db_path)
                rows = conn.execute(
                    "SELECT session_id, selected_ckb_ids_json FROM session"
                ).fetchall()
                conn.close()
                for row in rows:
                    sid, ckb_ids_json = row[0], row[1]
                    try:
                        ckb_ids = json.loads(ckb_ids_json)
                        if ckb_ids:
                            session_index[sid] = ckb_ids
                    except (json.JSONDecodeError, IndexError):
                        continue
            except Exception:
                continue

    app.state.session_index = session_index
    app.state.session_index_lock = threading.Lock()

    # BM25 cache — keyed by ckb_id, loaded once at startup, refreshed after ingest
    bm25_cache: dict = {}
    if ckb_base_dir.exists():
        for subdir in ckb_base_dir.iterdir():
            if not subdir.is_dir():
                continue
            ckb_id = subdir.name
            db_path = subdir / "data.db"

            # Reset any source stuck at "indexing" from a prior crash.
            # No ingest can be legitimately in-flight when the server just started.
            if db_path.exists():
                try:
                    conn = get_db(db_path)
                    conn.execute(
                        "UPDATE source SET status=?, error_reason=? WHERE status=?",
                        ("failed", "interrupted", "indexing"),
                    )
                    conn.commit()
                    conn.close()
                except Exception:
                    pass

            store = BM25Store(ckb_id, app.state.ckb_config.runtime, base_dir=ckb_base_dir)
            try:
                store.load()
                bm25_cache[ckb_id] = store
            except Exception:
                bm25_cache[ckb_id] = None  # degraded: dense-only for this CKB
    app.state.bm25_cache = bm25_cache
    app.state.bm25_cache_lock = threading.Lock()

    yield
    # --- shutdown: no-op ---


def create_app(
    ckb_config_path: Path = None,
    rag_config_path: Path = None,
) -> FastAPI:
    app = FastAPI(title="RAG API", version="1.0.0", lifespan=lifespan)

    # CORS — read origins from config (loaded in lifespan; use defaults here for middleware setup)
    default_origins = [
        "http://localhost:3000",
        "http://localhost:5173",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=default_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api")
    app.include_router(ckbs.router, prefix="/api")
    app.include_router(sources.router, prefix="/api")
    app.include_router(jobs.router, prefix="/api")
    app.include_router(sessions.router, prefix="/api")

    return app


app = create_app()
