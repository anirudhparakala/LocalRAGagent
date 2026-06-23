"""Background ingest job runner."""

import dataclasses
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ...db.connection import get_db
from ... import main as rag_main
from .store import JobStore


def submit_ingest_job(
    job_store: JobStore,
    job_id: str,
    ckb_id: str,
    urls: List[str],
    ckb_config,
    cleanup_paths: Optional[List[Path]] = None,
    on_success=None,  # Optional[Callable[[str], None]] — called with ckb_id after successful ingest
) -> None:
    """Spawn a daemon thread that runs ingest and updates job status."""

    def _run():
        job_store.update(job_id, status="running")
        try:
            # Read existing CKB name to avoid overwriting display name
            db_path = ckb_config.ckb_base_dir / ckb_id / "data.db"
            conn = get_db(db_path)
            row = conn.execute("SELECT name FROM ckb WHERE ckb_id = ?", (ckb_id,)).fetchone()
            conn.close()
            existing_name = row[0] if row else ckb_id

            result = rag_main.ingest(ckb_id, urls, ckb_config, ckb_name=existing_name)

            job_store.update(
                job_id,
                status="done",
                sources_done=result.sources_ok + result.sources_degraded,
                sources_failed=result.sources_failed,
                result_json=json.dumps(dataclasses.asdict(result)),
                completed_at=datetime.utcnow().isoformat(),
            )
            if on_success:
                try:
                    on_success(ckb_id)
                except Exception:
                    pass  # cache refresh failure must never fail the job
        except Exception as exc:
            job_store.update(
                job_id,
                status="failed",
                error=str(exc),
                completed_at=datetime.utcnow().isoformat(),
            )
        finally:
            if cleanup_paths:
                for p in cleanup_paths:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
