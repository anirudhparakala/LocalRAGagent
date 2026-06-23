"""Recreate standard CKBs from docs/ckb_inventory.yaml.

Usage:
    python scripts/setup_ckbs.py

The backend must be running on http://localhost:8000 before running this.
Sources are created sequentially; each ingest job is polled until done
before the next source batch is submitted.
"""

import sys
import time
from pathlib import Path

import httpx
import yaml

REPO_ROOT = Path(__file__).parent.parent
INVENTORY = REPO_ROOT / "docs" / "ckb_inventory.yaml"
API_BASE = "http://localhost:8000/api"
POLL_INTERVAL_S = 3
JOB_TIMEOUT_S = 600


def poll_job(client: httpx.Client, ckb_id: str, job_id: str) -> bool:
    """Poll until job is done or failed. Returns True on success."""
    deadline = time.time() + JOB_TIMEOUT_S
    while time.time() < deadline:
        r = client.get(f"{API_BASE}/ckbs/{ckb_id}/jobs/{job_id}")
        r.raise_for_status()
        status = r.json()["status"]
        done = r.json().get("sources_done", 0)
        total = r.json().get("sources_total", 0)
        print(f"  job {job_id[:8]}… status={status} ({done}/{total})")
        if status == "done":
            return True
        if status == "failed":
            print(f"  ERROR: {r.json().get('error')}")
            return False
        time.sleep(POLL_INTERVAL_S)
    print("  TIMEOUT waiting for job")
    return False


def main():
    with open(INVENTORY, encoding="utf-8") as f:
        inventory = yaml.safe_load(f)

    ckbs = inventory.get("ckbs", [])
    if not ckbs:
        print("No CKBs in inventory.")
        sys.exit(0)

    with httpx.Client(timeout=30.0) as client:
        # Health check
        try:
            client.get(f"{API_BASE}/health").raise_for_status()
        except Exception as e:
            print(f"Backend not reachable at {API_BASE}: {e}")
            sys.exit(1)

        for ckb in ckbs:
            ckb_id = ckb["ckb_id"]
            name = ckb.get("name", ckb_id)
            urls = ckb.get("urls", [])
            pdfs = [REPO_ROOT / p for p in ckb.get("pdfs", [])]

            print(f"\n=== {ckb_id} ===")

            # Create CKB (ignore 409 if already exists)
            r = client.post(f"{API_BASE}/ckbs", json={"ckb_id": ckb_id, "ckb_name": name})
            if r.status_code == 409:
                print("  CKB already exists, skipping creation.")
            elif r.status_code == 201:
                print(f"  Created CKB '{name}'.")
            else:
                r.raise_for_status()

            # Ingest URLs in one batch
            if urls:
                print(f"  Ingesting {len(urls)} URL(s)…")
                r = client.post(
                    f"{API_BASE}/ckbs/{ckb_id}/sources",
                    json={"urls": urls},
                )
                if r.status_code == 409:
                    print("  Ingest already running, skipping URLs.")
                else:
                    r.raise_for_status()
                    job_id = r.json()["job_id"]
                    ok = poll_job(client, ckb_id, job_id)
                    if not ok:
                        print("  URL ingest failed — continuing to PDFs.")

            # Upload PDFs one at a time
            for pdf_path in pdfs:
                if not pdf_path.exists():
                    print(f"  SKIP {pdf_path.name} — file not found")
                    continue
                print(f"  Uploading {pdf_path.name}…")
                with open(pdf_path, "rb") as fh:
                    r = client.post(
                        f"{API_BASE}/ckbs/{ckb_id}/sources/upload",
                        files={"file": (pdf_path.name, fh, "application/pdf")},
                        timeout=120.0,
                    )
                if r.status_code == 409:
                    print(f"  Ingest already running, skipping {pdf_path.name}.")
                    continue
                job_id = r.json()["job_id"]
                poll_job(client, ckb_id, job_id)

            print(f"  Done: {ckb_id}")

    print("\nAll CKBs set up.")


if __name__ == "__main__":
    main()
