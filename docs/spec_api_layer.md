# CP-API: HTTP API Layer

**Status**: Implemented and tested  
**Date**: 2026-04-20  
**Scope**: Five sequential checkpoints that add a FastAPI HTTP server on top of the existing Python library. No existing backend logic changes — the API is a thin transport layer only.  
**Test file**: `tests/test_cp_api.py` — 73 tests, all passing.

---

## Overview

The RAG system today exposes three Python functions (`create_ckb`, `ingest`, `query`) through `src/rag/main.py`. A frontend cannot call Python functions directly — it needs HTTP. This spec adds a FastAPI application at `src/rag/api/` that wraps the existing library without modifying it.

Five checkpoints, each independently testable:

| Checkpoint | Deliverable |
|------------|-------------|
| CP-API-01 | App skeleton, config loading, health check, CKB CRUD |
| CP-API-02 | Async ingest from URLs (job queue, polling) |
| CP-API-03 | File upload ingest (PDF, DOCX, TXT, HTML, MD — multipart) |
| CP-API-04 | Source deletion (cascade SQLite + Qdrant + BM25 rebuild) |
| CP-API-05 | Sessions + query endpoint with SSE token streaming |

Dependencies: CP-API-02 requires CP-API-01. CP-API-03 requires CP-API-02. CP-API-04 requires CP-API-01. CP-API-05 requires CP-API-01. CP-API-03 and CP-API-04 can proceed in parallel after CP-API-02.

---

## Package layout

```
src/rag/api/
    __init__.py          # empty
    app.py               # FastAPI app factory, router registration, startup/shutdown
    deps.py              # FastAPI dependency injectors (config, DB connection)
    models.py            # Pydantic request/response schemas (API layer only)
    routers/
        __init__.py
        health.py        # GET /api/health
        ckbs.py          # CKB CRUD
        sources.py       # source list, ingest URLs, file upload, delete
        jobs.py          # ingest job status
        sessions.py      # session create/delete + query
    jobs/
        __init__.py
        store.py         # in-memory job registry (thread-safe)
        runner.py        # background thread that executes ingest
```

New top-level entry point: `src/rag/server.py` — one-liner that calls `uvicorn.run(app)`. Users start the server with `python -m rag.server` or `uvicorn rag.api.app:app`.

**Pydantic is permitted in `src/rag/api/models.py` only.** All other modules continue using `@dataclass`. The API Pydantic models are transport schemas, not domain models.

---

## Configuration

Add to `config/rag_config.yaml` under a new top-level `api:` key:

```yaml
api:
  host: "127.0.0.1"
  port: 8000
  cors_origins:
    - "http://localhost:3000"    # frontend dev server
    - "http://localhost:5173"    # Vite dev server
  upload_max_bytes: 52428800     # 50 MB
  upload_tmp_dir: null           # null = system temp; override for custom path
```

`app.py` reads `rag_config.yaml` and `ckb_config.yaml` at startup using the existing `CKBConfig.from_dict` / `RAGConfig.from_dict` loaders. Both config objects are stored as app state (`app.state.ckb_config`, `app.state.rag_config`) and injected via `deps.py`.

---

## CP-API-01 — App skeleton, health, CKB CRUD

### Files created

- `src/rag/api/__init__.py`
- `src/rag/api/app.py`
- `src/rag/api/deps.py`
- `src/rag/api/models.py`
- `src/rag/api/routers/__init__.py`
- `src/rag/api/routers/health.py`
- `src/rag/api/routers/ckbs.py`
- `src/rag/server.py`

### `app.py`

```python
def create_app(ckb_config_path: Path = None, rag_config_path: Path = None) -> FastAPI:
```

- Creates FastAPI with `title="RAG API"`, `version="1.0.0"`.
- Adds `CORSMiddleware` using `cors_origins` from config.
- Registers all routers under `/api` prefix.
- Uses `lifespan` context manager (FastAPI >= 0.111.0 pattern — do **not** use deprecated `@app.on_event("startup")`):
  ```python
  from contextlib import asynccontextmanager
  @asynccontextmanager
  async def lifespan(app: FastAPI):
      # --- startup ---
      # load configs, build session_index (see below)
      yield
      # --- shutdown: no-op ---
  app = FastAPI(..., lifespan=lifespan)
  ```
- Required imports in `app.py`: `import threading`, `import json`, `import shutil` (for CKB delete), `from ..db.connection import get_db` (used in startup session-index scan — 2 dots: up from `rag.api` to `rag`, then `db`), plus the standard FastAPI/lifespan imports. The `threading` import is specifically required for `session_index_lock`.
- On startup: loads both configs, stores on `app.state`. Also builds `app.state.session_index: dict[str, str]` mapping `session_id → primary ckb_id` by scanning all CKB `data.db` files under `ckb_base_dir` for existing `session` table rows (reads `session_id` and `selected_ckb_ids_json` columns; `primary ckb_id = json.loads(selected_ckb_ids_json)[0]`). Guards: (a) if `ckb_base_dir` does not exist, initialize `session_index = {}` and skip the scan entirely; (b) skip any session row where `json.loads(selected_ckb_ids_json)` is an empty list (malformed row). Skip subdirectories that have no `data.db` (e.g. freshly created dirs). This runs once at startup and is the source of truth for all session DB lookups. Also initialises `app.state.session_index_lock = threading.Lock()` alongside the dict — all subsequent reads and writes to `session_index` must hold this lock.
- On shutdown: no-op (connections are per-request).
- Config paths default to `config/ckb_config.yaml` and `config/rag_config.yaml` relative to CWD.

### `deps.py`

Two dependency functions:
```python
def get_ckb_config(request: Request) -> CKBConfig: ...
def get_rag_config(request: Request) -> RAGConfig: ...
```

Both read from `request.app.state`. No DB connection pooling — each request that needs a DB opens and closes its own connection (same pattern as `main.py`).

### `models.py` — CP-API-01 schemas

```python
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
```

### Endpoints — CP-API-01

**`GET /api/health`**

**Required imports in `health.py`**: `import threading`, `import httpx` (already a project dependency — used in `fetcher.py`; no new package needed), `from qdrant_client import QdrantClient`, plus standard FastAPI imports.

Checks three services in parallel (using `threading.Thread` or `concurrent.futures`):
1. Qdrant: instantiate `QdrantClient(":memory:")` and call `.get_collections()` — no HTTP, purely checks the Qdrant library is importable and functional. No timeout needed (in-memory, sub-millisecond). Wrap in `try/except Exception` and set `qdrant=True` on success.
2. Ollama embed model: `POST {ollama_host}/api/embeddings` with `{"model": embed_model, "prompt": "x"}` — 5s timeout. `ollama_host = ckb_config.runtime["embedding"]["host"]`, `embed_model = ckb_config.runtime["embedding"]["model_id"]`.
3. Ollama generate model: `GET {generate_host}/api/tags` check model in list — 2s timeout. `generate_host = rag_config.models["generation"]["host"]`, `generate_model = rag_config.models["generation"]["model_id"]`. Note: use `rag_config.models["generation"]["host"]` here, **not** the embed `ollama_host` — they are the same in default config but must be read from separate config keys.

Returns 200 with `HealthResponse` regardless of individual service state. `status = "ok"` only if all three are True. Never returns 5xx for service-down — the health endpoint itself must always respond.

**`GET /api/ckbs`**

Returns `List[CKBSummary]`. If `ckb_base_dir` does not exist, return `[]` immediately (no error). Otherwise discovers CKBs by scanning `ckb_base_dir` for subdirectories containing `data.db`. For each, opens the DB, reads `ckb` table + counts from `source` and `chunk` tables. Returns `[]` if no subdirectories contain `data.db`. Never raises.

```sql
SELECT COUNT(*) FROM source WHERE ckb_id = ? AND status = 'done'
SELECT COUNT(*) FROM chunk WHERE ckb_id = ? AND active = 1
```

**`POST /api/ckbs`**

Body: `CKBCreateRequest`. Calls `main.create_ckb(ckb_id, ckb_name, ckb_config)`. Returns `CKBSummary` with counts=0. Returns 409 if `ckb_id` already exists (check for `data.db` before calling create).

`ckb_id` and `ckb_name` are validated by the Pydantic model (`Field` pattern + `max_length`). FastAPI returns 422 automatically — no manual regex check needed in the endpoint body.

**`GET /api/ckbs/{ckb_id}`**

Returns `CKBSummary`. Returns 404 if `data.db` not found.

**`DELETE /api/ckbs/{ckb_id}`**

Returns 404 if `data.db` not found. Otherwise executes the following steps **in this exact order** (order matters — wrong order causes directory recreation on Windows):

```
1. qs = QdrantStore(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
2. qs.delete_collection()          # no-op if collection absent
3. qs.close()                      # release file lock BEFORE rmtree
4. shutil.rmtree(ckb_base_dir / ckb_id, ignore_errors=True)
```

`QdrantStore.__init__` calls `qdrant_path.mkdir(parents=True, exist_ok=True)`, so calling `rmtree` first would recreate the deleted directory. On Windows, `rmtree` may also fail with a permission error if the Qdrant file lock is still held. Always `close()` before `rmtree`.

Returns 204. This is a destructive operation — no soft delete, no confirmation step (the frontend is responsible for confirming). There is no 409 guard for a running ingest job — if a job thread is mid-flight when the CKB directory is removed, that thread will fail with an error recorded in the in-memory job store, which is acceptable.

**Windows note**: On Windows, `qdrant_client.close()` may not release the file handle immediately. If `shutil.rmtree` still raises a `PermissionError`, add `time.sleep(0.1)` after `qs.close()` and retry `rmtree` once. If the second `rmtree` also raises, propagate the exception — FastAPI will return 500. Do not swallow it.

### New index operation — CP-API-01

**`qdrant_store.py`** — add `delete_collection()` here (required by `DELETE /api/ckbs/{ckb_id}`):

```python
def delete_collection(self) -> None:
    """Delete the entire Qdrant collection for this CKB. No-op if not found."""
    try:
        self.client.delete_collection(collection_name=self.collection_name)
    except Exception:
        pass  # collection not found or already deleted — no-op
```

To instantiate `QdrantStore` for the delete endpoint, use `app.state.ckb_config` — the same config object used everywhere else. The collection name is derived from `embedding.model_id` + `embedding.dim` in that config.

### Dependencies added

```
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
python-multipart>=0.0.9   # required by FastAPI for multipart/form-data (file upload)
```

Added to `pyproject.toml` under `[project.dependencies]`.

### `config.py` change — CP-API-01

Add `api: Dict[str, Any] = field(default_factory=dict)` to `RAGConfig` before the existing `query` field. Also remove the `# MUST be last` comment on the `query` field — it is no longer the last field and the comment is misleading. In `RAGConfig.from_dict`, add:

```python
api=data.get("api", {}),   # top-level YAML key, NOT under retrieval_profiles_v1
```

Note: `api:` is a top-level key in `rag_config.yaml`, not nested under `retrieval_profiles_v1:`. Read it from `data`, not from `profiles`. The `app.py` accesses it via `app.state.rag_config.api.get("host", "127.0.0.1")`, etc.

---

## CP-API-02 — Async ingest from URLs

### Files created/modified

- `src/rag/api/jobs/__init__.py`
- `src/rag/api/jobs/store.py`
- `src/rag/api/jobs/runner.py`
- `src/rag/api/routers/jobs.py`
- `src/rag/api/routers/sources.py` (created, partial — URLs only)
- `src/rag/api/models.py` (new schemas appended)

### Job lifecycle

Ingest is long-running (seconds to minutes). The API returns immediately with a `job_id` and the work runs in a background thread. The client polls for completion.

```
POST /api/ckbs/{ckb_id}/sources  →  202 Accepted  {"job_id": "..."}
GET  /api/ckbs/{ckb_id}/jobs/{job_id}  →  job status + per-source progress
```

### `jobs/store.py`

Thread-safe in-memory job registry:

```python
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

class JobStore:
    def create(self, ckb_id: str, sources_total: int) -> JobRecord: ...
    def get(self, job_id: str) -> Optional[JobRecord]: ...
    def list_for_ckb(self, ckb_id: str) -> List[JobRecord]: ...
    def update(self, job_id: str, **kwargs) -> None: ...
```

Internal storage: `dict[str, JobRecord]` protected by `threading.Lock`. Jobs are kept in memory only — they do not survive server restart. Max 100 jobs retained; when the limit is exceeded, evict the **oldest by insertion order** — use a plain `dict` (which preserves insertion order in Python 3.7+) and remove the first key via `next(iter(self._jobs))`.

Job IDs: `str(uuid.uuid4())`.

### `jobs/runner.py`

```python
def submit_ingest_job(
    job_store: JobStore,
    job_id: str,
    ckb_id: str,
    urls: List[str],
    ckb_config: CKBConfig,
    cleanup_paths: Optional[List[Path]] = None,
) -> None:
```

Spawns a `threading.Thread(daemon=True)` that:
1. Sets `job.status = "running"`
2. Reads the existing CKB name from `data.db` before calling ingest:
   ```python
   db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
   conn = get_db(db_path)
   row = conn.execute("SELECT name FROM ckb WHERE ckb_id = ?", (ckb_id,)).fetchone()
   conn.close()
   existing_name = row[0] if row else ckb_id
   ```
   This prevents `main.ingest(ckb_name=None)` from overwriting the CKB display name with `ckb_id`.
3. Calls `main.ingest(ckb_id, urls, ckb_config, ckb_name=existing_name)`
4. On success: updates the job record with all of the following fields together:
   ```python
   job_store.update(job_id,
       status="done",
       sources_done=result.sources_ok + result.sources_degraded,
       sources_failed=result.sources_failed,
       result_json=json.dumps(dataclasses.asdict(result)),
       completed_at=datetime.utcnow().isoformat(),
   )
   ```
   Note: `IngestResult` has `sources_ok`, `sources_degraded`, `sources_failed` — not a `sources_done` field. `sources_done` on `JobRecord` = OK + DEGRADED (i.e. sources that finished without hard failure).
5. On exception: sets `status = "failed"`, `error = str(e)`, `completed_at = datetime.utcnow().isoformat()`
6. Sets `completed_at` in both cases (already included above)
7. In a `finally` block, cleans up any temp files:
   ```python
   finally:
       if cleanup_paths:
           for p in cleanup_paths:
               try:
                   p.unlink(missing_ok=True)
               except Exception:
                   pass
   ```

For URL ingest (CP-API-02), pass `cleanup_paths=None` (default). For file upload (CP-API-03), pass `cleanup_paths=[tmp_path]`.

The `job_store` singleton is created once in `app.py` and stored on `app.state.job_store`.

**Required imports in `runner.py`**: `import dataclasses`, `import json`, `import threading`, `import uuid` (for `job_id` generation in `JobStore.create()`), `from datetime import datetime`, `from ...db.connection import get_db` (3 dots: up from `rag.api.jobs` to `rag`, then `db`), `from ... import main` (3 dots: up to `rag`).

### `models.py` — CP-API-02 schemas

```python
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
```

### Endpoints — CP-API-02

**`POST /api/ckbs/{ckb_id}/sources`** (URLs variant)

- `Content-Type: application/json`
- Body: `IngestURLRequest`
- Validates: `urls` list non-empty, max 50 URLs, CKB exists (404 if not), no running job for this CKB (check `job_store.list_for_ckb(ckb_id)` for any `status="running"` — return 409 with `{"detail": "Ingest already in progress for this CKB"}` if found). **No URL format validation at the API layer** — malformed or unreachable URLs are passed through; the ingest pipeline marks them `failed` with an appropriate `error_reason`.
- Returns 202 `JobAccepted`

**`GET /api/ckbs/{ckb_id}/jobs`**

Returns `List[JobStatus]` for the given CKB, newest first.

**`GET /api/ckbs/{ckb_id}/jobs/{job_id}`**

Returns `JobStatus`. 404 if not found or belongs to different CKB. When building `JobStatus` from a `JobRecord`, convert `result_json` to the `result` dict field via `json.loads(record.result_json) if record.result_json else None`. This same conversion applies when building `JobStatus` in `GET /api/ckbs/{ckb_id}/jobs` (the list endpoint).

**`GET /api/ckbs/{ckb_id}/sources`**

Returns `List[SourceRecord]`. Queries:
```sql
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
GROUP BY s.source_id, s.url_original, s.url_final, s.status, s.fetched_at, s.error_reason, ms.quality_tier
ORDER BY s.fetched_at DESC
```

---

## CP-API-03 — File upload ingest

### Files modified

- `src/rag/api/routers/sources.py` (file upload handler added)
- `src/rag/api/models.py` (no new schemas needed)

### Endpoint

**`POST /api/ckbs/{ckb_id}/sources/upload`** (file variant)

- Distinct path from the URL ingest endpoint (`/sources`). FastAPI does not dispatch by Content-Type, so these must be separate paths.
- `Content-Type: multipart/form-data`
- Fields: `file` (UploadFile), optional `source_name: str` (accepted but unused — reserved for future display labelling)
- Accepted extensions: `.pdf`, `.txt`, `.html`, `.md`, `.docx`. Check `Path(file.filename).suffix.lower()` against `_ALLOWED_EXTENSIONS` **before reading any bytes**; if not in the set, return 422 immediately with `{"detail": "Unsupported file type"}`.
- Size limit: `upload_max_bytes` from config (default 50 MB) — read all bytes with `content = await file.read()`, then check `len(content) > upload_max_bytes` and return 413 before writing to temp. FastAPI does not enforce upload size automatically.
- Returns 202 `JobAccepted` (same job lifecycle as URL ingest)

**Implementation**:

1. Check `Path(file.filename).suffix.lower()` against `{".pdf", ".txt", ".html", ".md", ".docx"}` → 422 if not in set. Do this before reading bytes.
2. Read all bytes into memory: `content = await file.read()`. Check `len(content) > upload_max_bytes` → 413 before writing anything to disk.
3. Resolve temp directory: if `upload_tmp_dir` from config is `None`, use `Path(tempfile.gettempdir())`. Import `tempfile` at the top of `sources.py`.
4. Write `content` to `upload_tmp_dir / {uuid}.{ext}`.
5. Construct a synthetic `file://{tmp_path}` URL.
6. Call `submit_ingest_job` with `urls=[synthetic_url]`, `cleanup_paths=[tmp_path]`.
7. Return 202 `JobAccepted`.

**Note on pipeline support**: `file://` URLs and DOCX parsing are both implemented. See additions below.

**Required addition to `src/rag/ingest/fetcher.py`**:

Add a `local_file_fetch(path: Path) -> FetchResult` function that reads bytes from disk. The full `FetchResult` construction (all fields must be provided):

```python
import hashlib
from ..models.fetch import FetchResult

def local_file_fetch(path: Path) -> FetchResult:
    content = path.read_bytes()
    return FetchResult(
        status_code=200,
        content_bytes=content,
        headers={},
        url_final=f"local://{path.name}",
        content_hash=hashlib.sha256(content).hexdigest(),
        etag=None,
        last_modified=None,
    )
```

Called when the URL starts with `file://`. This replaces the ad-hoc pattern currently in `run_ingest_stress_test.py` with a proper pipeline path.

Add to `process_source()` in `pipeline.py`: if `source.url_original.startswith("file://")`, call `local_file_fetch` instead of `basic_fetch`, and bypass `canonicalize_url()` (set `canonical_url = source.url_original`, `domain = "local"` directly in the dispatch branch — `canonicalize_url` expects HTTP/HTTPS and will fail on a `file://` scheme). Strip `file://` prefix to get the path.

Temp file cleanup is handled automatically by the job runner's `finally` block via the `cleanup_paths` parameter (see `runner.py`).

**DOCX pipeline additions** (implemented in `pipeline.py`):

`_detect_content_type()` returns `"docx"` when the URL ends with `.docx`. Stage 2 of `process_source()` has a dedicated branch:

```python
elif content_type == "docx":
    elements = _parse_docx(fetch_result.content_bytes)
    rescue_result = RescueResult(
        step_succeeded=1, parser_used="docx",
        elements=elements, viable=len(elements) > 0,
        rendered_used=False, time_budget_hit=False,
    )
```

Private helper `_parse_docx(raw_bytes: bytes) -> List[DocumentElement]` uses `python-docx` to extract paragraphs. Headings (`para.style.name.startswith("Heading")`) map to `element_type="Title"`; all other non-empty paragraphs map to `"NarrativeText"`. Empty paragraphs are skipped. The import is lazy (`from docx import Document`) inside the function to keep startup fast.

**Required dependency**: `python-docx>=1.1.0` — added to `pyproject.toml`.

### `job_store` and `ckb_config` access in `sources.py`

Both are stored on `app.state` and accessed via `request`:
```python
job_store: JobStore = request.app.state.job_store
ckb_config: CKBConfig = request.app.state.ckb_config
```
All endpoints in `sources.py` that submit jobs or check for running jobs must access them this way — do **not** import `job_store` as a module-level singleton.

### Required imports — `sources.py`

```python
import tempfile
import uuid
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request, UploadFile
from ..jobs.store import JobStore             # sibling package: rag.api.jobs
from ..jobs.runner import submit_ingest_job   # sibling package: rag.api.jobs
from ...db.connection import get_db           # 3 dots: up to rag, then db
```

---

## CP-API-04 — Source deletion

### Files created/modified

- `src/rag/api/routers/sources.py` (delete endpoint)
- `src/rag/db/ops_source.py` (new: `delete_source_cascade`)
- `src/rag/db/ops_chunk.py` (new: `get_chunk_ids_for_source`, `delete_chunks_for_source`)
- `src/rag/db/ops_edge.py` (existing `deactivate_edges_for_chunks` is sufficient; also need `delete_edges_for_chunks`)
- `src/rag/index/qdrant_store.py` (new: `delete_chunks_by_ids`, `delete_collection`)
- `src/rag/index/bm25_store.py` (new: `rebuild_from_chunks`)

### Deletion sequence (must execute in this order)

```
1. get_chunk_ids_for_source(conn, source_id)      →  List[str]
2-6. delete_source_cascade(conn, source_id)        →  {"chunks_deleted": N, "edges_deleted": M}
     (internally: BEGIN; delete edges, chunks, doc, metrics_source, source; COMMIT)
7. qdrant_store.delete_chunks_by_ids(chunk_ids)   →  Qdrant point delete (see below)
8. bm25_store = BM25Store(ckb_id, ckb_config.runtime, base_dir=ckb_config.ckb_base_dir)
   bm25_store.rebuild_from_chunks(conn)            →  full BM25 rebuild from remaining active chunks
```

The SQLite transaction (BEGIN/COMMIT) for the cascade delete is managed entirely inside `delete_source_cascade`. The endpoint does **not** call `conn.commit()` — it calls `delete_source_cascade`, receives the counts, then calls Qdrant and BM25 in sequence. Steps 7–8 are outside the transaction (they cannot be rolled back atomically, but failure leaves only orphaned vectors, not corrupt DB state).

### New DB operations

**`ops_chunk.py`**:

```python
def get_chunk_ids_for_source(conn, source_id: str) -> List[str]:
    """Return all chunk_ids for a source (via source → doc → chunk join)."""

def delete_chunks_for_source(conn, source_id: str) -> int:
    """Hard DELETE all chunks for a source. Returns count deleted."""
```

**`ops_edge.py`**:

```python
def delete_edges_for_chunks(conn, chunk_ids: List[str]) -> int:
    """Hard DELETE edges where from_chunk_id OR to_chunk_id is in chunk_ids.
    Returns count deleted. Returns 0 if chunk_ids is empty."""
```

Uses the same IN-clause pattern as the existing `deactivate_edges_for_chunks`.

**`ops_source.py`**:

```python
def delete_source_cascade(conn, source_id: str) -> dict:
    """Orchestrate full SQLite cascade delete for one source.
    Returns {"chunks_deleted": N, "edges_deleted": M}.
    Caller is responsible for Qdrant and BM25 cleanup after this returns.
    """
```

### New index operations

**`qdrant_store.py`**:

```python
def delete_chunks_by_ids(self, chunk_ids: List[str]) -> None:
    """Delete Qdrant points by chunk_id list.

    Converts each chunk_id to its Qdrant point UUID via
    generate_qdrant_point_id(chunk_id) before deletion.
    No-op if list is empty.
    """
    if not chunk_ids:
        return
    from qdrant_client.models import PointIdsList
    from ..models.ids import generate_qdrant_point_id
    point_ids = [str(generate_qdrant_point_id(cid)) for cid in chunk_ids]
    self.client.delete(
        collection_name=self.collection_name,
        points_selector=PointIdsList(points=point_ids),
    )

def delete_collection(self) -> None:
    """Delete the entire Qdrant collection for this CKB. No-op if not found."""
```

**Important**: Qdrant point IDs are `uuid5(NAMESPACE_CKB, chunk_id)` (set at upsert time in CP-05). The method accepts raw `chunk_id` strings and performs the UUID conversion internally. Passing `chunk_id` strings directly to Qdrant without this conversion would silently no-op and leave vectors orphaned.

**Replace the existing `delete()` stub** in `qdrant_store.py` with the following corrected implementation (the stub at line ~241 uses `points_selector=point_ids` which is a bare list — incorrect for `qdrant-client>=1.7.0`):

```python
def delete(self, point_ids: List[str]) -> None:
    """Delete Qdrant points by their Qdrant UUID point IDs (not chunk_ids).

    Use delete_chunks_by_ids() when you have chunk_id strings — it performs
    the uuid5 conversion internally. This method is kept for forward-compat
    and accepts pre-converted UUID strings only.
    """
    if not point_ids:
        return
    from qdrant_client.models import PointIdsList
    try:
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=point_ids),
        )
    except Exception as e:
        raise QdrantUpsertError(f"Qdrant delete failed: {e}") from e
```

**`bm25_store.py`**:

```python
def rebuild_from_chunks(self, conn: sqlite3.Connection) -> int:
    """Rebuild BM25 index over remaining active chunks, persist to disk.
    Returns chunk count used for rebuild. 0 if no chunks remain."""
```

Implementation: call `self.build(conn)` then `self.persist()`. The existing `build()` already queries all active non-duplicate non-boilerplate chunks from the connection (which is already scoped to the correct CKB's `data.db` — no `ckb_id` filter needed).

**Zero-chunk case**: `build()` raises `BM25BuildError("No chunks to index")` or `BM25BuildError("No valid chunks after text loading")` when the corpus is empty. Catch `BM25BuildError` and inspect the message: if it starts with `"No chunks"` or `"No valid chunks"`, handle the empty-corpus path — write an empty docmap (`[]`) to `bm25_docmap.json`, delete `bm25_index.bin` if it exists, and return 0. **Re-raise any other `BM25BuildError`** (e.g. SQLite failures wrap their message as `"BM25 build failed: ..."`) — those are real errors and must not be swallowed. Example pattern:

```python
except BM25BuildError as exc:
    msg = str(exc)
    if msg.startswith("No chunks") or msg.startswith("No valid chunks"):
        # empty corpus — write empty state
        json.dump([], open(self.docmap_path, "w"))
        if self.index_path.exists():
            self.index_path.unlink()
        return 0
    raise
```

Note: `persist()` requires a built index so it must not be called in the zero-chunk path — write the empty docmap directly as shown above.

### Endpoint

**`DELETE /api/ckbs/{ckb_id}/sources/{source_id}`**

1. Verify CKB exists → 404 if not
2. Verify source exists and belongs to ckb_id → 404 if not
3. Run deletion sequence (above)
4. Return 200:

```json
{
  "source_id": "...",
  "chunks_deleted": 47,
  "edges_deleted": 12,
  "bm25_rebuilt": true
}
```

Returns 409 if an ingest job for this CKB is currently `"running"` — don't delete while ingest is mid-flight.

---

## CP-API-05 — Sessions + query with SSE streaming

### Files created/modified

- `src/rag/api/routers/sessions.py`
- `src/rag/api/models.py` (session + query schemas)
- `src/rag/db/ops_session.py` (add `delete_session` only — other helpers already exist)

### Session persistence

`SessionState` is currently an in-memory Python object. For the API, it must survive between HTTP requests. Solution: serialize to/from the existing `session` SQLite table.

The `session` table already has `state_json TEXT` — use this to store `dataclasses.asdict(session_state)`.

**`ops_session.py`** — one new function only:

`save_session`, `load_session`, `deserialize_session`, and `load_and_deserialize_session` already exist in this module. **Do not re-implement them.** The only addition is:

```python
def delete_session(conn: sqlite3.Connection, session_id: str) -> bool:
    """DELETE session row. Returns True if deleted, False if not found."""
    cursor = conn.execute("DELETE FROM session WHERE session_id = ?", (session_id,))
    conn.commit()
    return cursor.rowcount > 0
```

For serialization/deserialization use the existing helpers: `save_session(conn, session)` for UPSERT, `load_and_deserialize_session(conn, session_id)` for load + reconstruct in one call, `deserialize_session(row)` for standalone deserialization.

The session DB lives in `ckb_ids[0]`'s `data.db`. The correct DB is resolved via `app.state.session_index` (populated at startup and maintained on create/delete — see `app.py` startup).

### models.py — CP-API-05 schemas

Add `from typing import Literal` to the imports at the top of `models.py` (alongside the existing `List`, `Optional` imports).

```python
class CreateSessionRequest(BaseModel):
    ckb_ids: List[str] = Field(..., min_length=1, max_length=5)  # 1–5 CKB IDs; all must exist
    answer_mode: Literal["short", "long"] = "short"

class SessionInfo(BaseModel):
    session_id: str
    ckb_ids: List[str]
    answer_mode: str
    turn_count: int
    created_at: str
    last_updated_at: str

class QueryRequest(BaseModel):
    text: str = Field(..., max_length=2000)  # raw user query
    stream: bool = True                      # True = SSE stream; False = wait for full answer

class QueryResponse(BaseModel):
    """Used when stream=False only."""
    answer: str
    citations: List[dict]
    not_found: bool
    turn_number: int
    timings_ms: dict
```

### Endpoints — CP-API-05

There is **no `GET /api/sessions` list endpoint** — the frontend is responsible for tracking its own session IDs (e.g. in localStorage). A list endpoint is intentionally omitted to keep the API stateless beyond individual session operations.

**`POST /api/sessions`**

- Validates all `ckb_ids` exist (check `data.db` for each) → 404 if any are missing.
- Calls `create_session(ckb_ids, answer_mode, ckb_config.runtime, rag_config)` from `src/rag/query/session.py`. Note: pass `ckb_config.runtime` (the runtime `dict`) for the `ckb_config` parameter and the full `RAGConfig` object for `rag_config`. The function's type annotation says `dict` for both but its body accesses `rag_config.models.get(...)` as a dataclass — the call pattern here is correct as-is.
- If `create_session` raises `SessionCreationError` (Qdrant/Ollama/BM25 unavailable), catch it and return **503** with `{"detail": str(e)}`. Do not let it propagate as a 500.
- Opens `ckb_ids[0]/data.db`, calls `save_session(conn, session)`.
- Registers in `session_index` under lock:
  ```python
  with request.app.state.session_index_lock:
      request.app.state.session_index[session.session_id] = ckb_ids[0]
  ```
- Returns 201 `SessionInfo`.

**`GET /api/sessions/{session_id}`**

Resolves DB under lock: `with request.app.state.session_index_lock: ckb_id = session_index.get(session_id)` → 404 if not in index. Opens `ckb_id/data.db`, calls `load_and_deserialize_session(conn, session_id)` → 404 if `None`. Returns `SessionInfo`.

**`DELETE /api/sessions/{session_id}`**

Resolves DB under lock → 404 if not in index. Opens DB, calls `delete_session(conn, session_id)`. Removes entry from `session_index` under lock:
```python
with request.app.state.session_index_lock:
    request.app.state.session_index.pop(session_id, None)
```
Returns 204.

**`POST /api/sessions/{session_id}/query`**

The most complex endpoint. Two modes based on `stream` field:

**`stream=False` (simple)**:
1. Resolve DB under lock: `with session_index_lock: ckb_id = session_index.get(session_id)` → 404 if not in index
2. Open `ckb_id/data.db`, call `load_and_deserialize_session(conn, session_id)` → 404 if `None`
3. Call `turn = main.query(text, session, ckb_config, rag_config)` (no token_callback)
4. Call `save_session(conn, session)` with the updated session
5. Build and return 200 `QueryResponse` using this mapping:

| `QueryResponse` field | Source |
|---|---|
| `answer` | `turn.verified.final_text` — `VerifiedAnswerResult.final_text: str` |
| `citations` | `[dataclasses.asdict(c) for c in turn.bundle.citation_index]` — `ContextBundle.citation_index: List[CitationEntry]` |
| `not_found` | `turn.not_found_decision.is_not_found` — `NotFoundDecision.is_not_found: bool` |
| `turn_number` | `session.turn_count` (read after `main.query()` returns — `update_session()` has already incremented it) |
| `timings_ms` | `turn.step_timings_ms` — `Dict[str, int]` with keys `"understand"`, `"plan"`, `"retrieve"`, `"rerank"`, `"notfound"`, `"package"`, `"generate"`, `"verify"` |

**`stream=True` (SSE)**:
Returns `EventSourceResponse` from `sse-starlette`. Import: `from sse_starlette.sse import EventSourceResponse`. SSE event catalog:

```
event: token
data: {"text": "The "}

event: token
data: {"text": "answer "}

... (one event per token, via token_callback) ...

event: done
data: {"answer": "...", "citations": [...], "not_found": false, "turn_number": 1, "timings_ms": {...}}

event: error                          ← only sent if generation raises an exception
data: {"detail": "...error message"}
```

**Implementation**: use `asyncio.Queue` + `token_callback` + an error holder list.

**Conn lifecycle for `stream=True`**: The `conn` used for `load_and_deserialize_session` in the outer endpoint step 2 must be **closed before returning `EventSourceResponse`**. A *separate* `conn` is opened inside `event_generator()` solely for `save_session` at the end. This avoids the bug where a single `conn` would be closed by the outer endpoint's `finally` before the generator finishes streaming.

Step-by-step:

1. Inside the `async def` endpoint, resolve DB under lock and deserialize session exactly as in `stream=False` steps 1–2. Then **close the conn immediately** — it was only needed for session load:
   ```python
   with request.app.state.session_index_lock:
       ckb_id = request.app.state.session_index.get(session_id)
   if ckb_id is None:
       raise HTTPException(404)
   db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
   conn = get_db(db_path)
   session = load_and_deserialize_session(conn, session_id)
   conn.close()   # ← close here; generator opens its own conn for save_session
   if session is None:
       raise HTTPException(404)
   ```

2. Call `loop = asyncio.get_running_loop()` — **not** `asyncio.get_event_loop()` (deprecated in Python 3.10+).

3. Create the queue and error holder:
   ```python
   queue: asyncio.Queue = asyncio.Queue()
   error: list = []   # one-element mutable container; avoids nonlocal complexity
   turn: list = []    # same pattern for the result
   ```

4. Define the token callback (called from a thread pool thread — must be thread-safe):
   ```python
   def cb(token: str) -> None:
       loop.call_soon_threadsafe(queue.put_nowait, token)
   ```
   Use `loop.call_soon_threadsafe` — **not** `queue.put_nowait(token)` directly — because the callback fires from the executor thread, not the event loop thread.

5. Define an async helper that runs the query in the executor and always signals the generator when done:
   ```python
   async def run_query() -> None:
       try:
           result = await loop.run_in_executor(
               None,
               lambda: main.query(text, session, ckb_config, rag_config, token_callback=cb),
           )
           turn.append(result)
       except Exception as exc:
           error.append(exc)
       finally:
           loop.call_soon_threadsafe(queue.put_nowait, None)  # always unblock generator
   ```
   Schedule it without awaiting: `_bg_task = asyncio.create_task(run_query())` — **not** `asyncio.ensure_future()` (deprecated since Python 3.10; project requires 3.11+). Storing the result in `_bg_task` prevents CPython's garbage collector from discarding the task before it completes (Python 3.11+ asyncio docs requirement).

6. Define the SSE generator. The generator opens its own `conn` for `save_session` and closes it in a `finally`:
   ```python
   async def event_generator():
       while True:
           token = await queue.get()
           if token is None:
               break
           yield {"event": "token", "data": json.dumps({"text": token})}

       if error:
           yield {"event": "error", "data": json.dumps({"detail": str(error[0])})}
           return

       # Persist updated session state and build done payload
       t = turn[0]
       gen_conn = get_db(db_path)
       try:
           save_session(gen_conn, session)
       finally:
           gen_conn.close()
       payload = {
           "answer":      t.verified.final_text,
           "citations":   [dataclasses.asdict(c) for c in t.bundle.citation_index],
           "not_found":   t.not_found_decision.is_not_found,
           "turn_number": session.turn_count,
           "timings_ms":  t.step_timings_ms,
       }
       yield {"event": "done", "data": json.dumps(payload)}
   ```

7. Return `EventSourceResponse(event_generator())`.

**`GET /api/sessions/{session_id}/turns`**

Resolves DB via `session_index` (under lock) → 404 if not in index. Queries `turn_trace` table for all turns in session order:

```sql
SELECT turn_number, raw_query, final_answer_text, created_at
FROM turn_trace
WHERE session_id = ?
ORDER BY turn_number ASC
```

Returns list of turn summaries:
```json
[{"turn_number": 1, "query": "...", "answer": "...", "created_at": "..."}]
```

Map: `raw_query → query`, `final_answer_text → answer`.

### Required imports — `sessions.py`

```python
import asyncio
import dataclasses
import json
from typing import List, Literal, Optional
from sse_starlette.sse import EventSourceResponse
from ...db.connection import get_db                          # 3 dots: up to rag, then db
from ...db.ops_session import (                              # 3 dots: up to rag, then db
    load_and_deserialize_session, save_session, delete_session
)
from ...query.session import create_session                  # 3 dots: up to rag, then query
from ... import main                                         # 3 dots: up to rag
```

### Dependency added

```
sse-starlette>=1.6.0
```

Added to `pyproject.toml` under `[project.dependencies]`.

---

## Error handling (all checkpoints)

All endpoints follow this error shape:
```json
{"detail": "human readable message"}
```

Standard HTTP codes:
- `200` success with body
- `201` created
- `202` accepted (async job)
- `204` no content (delete)
- `400` bad request (validation failed, business rule violated)
- `404` resource not found
- `409` conflict (duplicate CKB, ingest in progress)
- `422` Pydantic validation error (FastAPI default)
- `500` unhandled exception (FastAPI default)

All 5xx errors are logged at ERROR level with full traceback. Do not expose internal Python exceptions or file paths in 4xx/5xx responses.

---

## Files changed per checkpoint

### CP-API-01
| File | Action |
|------|--------|
| `src/rag/api/__init__.py` | Create (empty) |
| `src/rag/api/app.py` | Create |
| `src/rag/api/deps.py` | Create |
| `src/rag/api/models.py` | Create (CP-01 schemas only) |
| `src/rag/api/routers/__init__.py` | Create (empty) |
| `src/rag/api/routers/health.py` | Create |
| `src/rag/api/routers/ckbs.py` | Create |
| `src/rag/server.py` | Create |
| `src/rag/index/qdrant_store.py` | Add `delete_collection()` |
| `src/rag/config.py` | Add `api` field to `RAGConfig`; add `api=data.get("api", {})` to `from_dict` |
| `pyproject.toml` | Add `fastapi`, `uvicorn[standard]` |

### CP-API-02
| File | Action |
|------|--------|
| `src/rag/api/jobs/__init__.py` | Create (empty) |
| `src/rag/api/jobs/store.py` | Create |
| `src/rag/api/jobs/runner.py` | Create |
| `src/rag/api/routers/jobs.py` | Create |
| `src/rag/api/routers/sources.py` | Create (URL ingest + source list) |
| `src/rag/api/models.py` | Append CP-02 schemas |
| `src/rag/api/app.py` | Modify — add `app.state.job_store = JobStore()` to startup event; add `app.include_router(sources_router, prefix="/api")` and `app.include_router(jobs_router, prefix="/api")` |

### CP-API-03
| File | Action |
|------|--------|
| `src/rag/api/routers/sources.py` | Add file upload handler; `_ALLOWED_EXTENSIONS` includes `.docx` |
| `src/rag/ingest/fetcher.py` | Add `local_file_fetch()` |
| `src/rag/ingest/pipeline.py` | Add `file://` dispatch; add `_parse_docx()` helper; add `"docx"` branch in `_detect_content_type` and Stage 2 |
| `pyproject.toml` | Add `python-multipart>=0.0.9`, `python-docx>=1.1.0` |

### CP-API-04
| File | Action |
|------|--------|
| `src/rag/api/routers/sources.py` | Add DELETE endpoint |
| `src/rag/db/ops_source.py` | Add `delete_source_cascade()` |
| `src/rag/db/ops_chunk.py` | Add `get_chunk_ids_for_source()`, `delete_chunks_for_source()` |
| `src/rag/db/ops_edge.py` | Add `delete_edges_for_chunks()` |
| `src/rag/index/qdrant_store.py` | Add `delete_chunks_by_ids()` (with UUID conversion); fix existing `delete()` stub (`delete_collection()` already added in CP-API-01) |
| `src/rag/index/bm25_store.py` | Add `rebuild_from_chunks()` |

### CP-API-05
| File | Action |
|------|--------|
| `src/rag/api/routers/sessions.py` | Create |
| `src/rag/api/app.py` | Modify — add `app.include_router(sessions_router, prefix="/api")` |
| `src/rag/api/models.py` | Append CP-05 schemas |
| `src/rag/db/ops_session.py` | Add `delete_session()` only (`save_session`, `load_session`, `load_and_deserialize_session`, `deserialize_session` already exist) |
| `pyproject.toml` | Add `sse-starlette` |

---

## Test coverage (per checkpoint)

### CP-API-01
- `GET /api/health` returns 200 with `{"status": "ok"|"degraded", "qdrant": bool, ...}` — mock all three services using `unittest.mock.patch`. Patch targets: `rag.api.routers.health.QdrantClient` (mock `.get_collections()` to succeed or raise); `httpx.Client.post` for the embed check and `httpx.Client.get` for the generate-model check (patch at `rag.api.routers.health.httpx.Client` or use `unittest.mock.patch.object`). No additional test dependencies required.
- `GET /api/ckbs` returns `[]` on empty base dir; returns list after `create_ckb`
- `POST /api/ckbs` creates CKB dir and DB; 409 on duplicate `ckb_id`; 422 on invalid `ckb_id` (`"My CKB!"`)
- `GET /api/ckbs/{ckb_id}` returns 200 for existing, 404 for missing
- `DELETE /api/ckbs/{ckb_id}` removes directory; 404 for missing

### CP-API-02
- `POST /api/ckbs/{ckb_id}/sources` with `{"urls": ["https://example.com"]}` → 202 with `job_id`
- `GET /api/ckbs/{ckb_id}/jobs/{job_id}` → status transitions `"queued"` → `"running"` → `"done"`. To observe `"running"` deterministically: mock `main.ingest` with a `threading.Event` gate — hold the event so the thread stays in `"running"`, assert status is `"running"`, then release the event and poll until `"done"`. Without the gate, `"running"` is a race and the assertion is flaky.
- `GET /api/ckbs/{ckb_id}/sources` → returns source list after job completes
- Validation: empty `urls` → 422; more than 50 → 422; CKB not found → 404

### CP-API-03
- `POST /api/ckbs/{ckb_id}/sources/upload` with a valid PDF fixture (`tests/fixtures/sample.pdf`) → 202, job completes (mock `main.ingest`), source appears in `/sources`
- Upload oversized file → 413
- Upload unsupported extension (`.exe`) → 422 with `{"detail": "Unsupported file type"}`
- Temp file cleaned up after job completes: poll `job_store.get(job_id).status` with 50ms sleep up to 5s; only assert `tmp_path.exists() == False` after `status == "done"`. Do not assert cleanup before the job finishes — the `finally` block runs in the daemon thread, not in the test thread.

### CP-API-04
- Delete existing source → 200 with correct counts; source no longer in `/sources`; Qdrant vectors gone; BM25 rebuilt
- Delete non-existent source → 404
- Delete while ingest running → 409
- Delete source from wrong CKB → 404

### CP-API-05
- `POST /api/sessions` → 201 with `session_id`; session persisted in DB
- `POST /api/sessions/{id}/query` `stream=False` → 200 with `answer`
- `POST /api/sessions/{id}/query` `stream=True` → SSE events received, `done` event last. Use FastAPI's `TestClient` with `stream=True`: `with client.stream("POST", url, json={...}) as r: lines = list(r.iter_lines())`. Parse SSE lines to find `event: token` lines and the final `event: done` line; assert `done` is the last event and its `data` JSON contains `answer` and `citations` keys.
- Multi-turn: second query uses context from first (turn_count=2)
- `DELETE /api/sessions/{id}` → 204; subsequent GET → 404

---

## Start command (all checkpoints)

```bash
# Install new deps
pip install "fastapi>=0.111.0" "uvicorn[standard]>=0.29.0"   # CP-01
pip install "sse-starlette>=1.6.0"                            # CP-05

# Start server
python -m rag.server
# or
uvicorn rag.api.app:app --host 127.0.0.1 --port 8000 --reload

# Smoke test
curl http://localhost:8000/api/health
```
