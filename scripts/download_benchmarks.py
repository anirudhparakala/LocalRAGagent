"""One-time download of all benchmark datasets.

Usage:
    python scripts/download_benchmarks.py            # download all
    python scripts/download_benchmarks.py --verify   # verify checksums only
    python scripts/download_benchmarks.py --dataset beir_scifact  # single dataset

Per BENCHMARK_SPEC.md CP-B01.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "eval" / "datasets"
BEIR_DIR = DATASETS_DIR / "beir"
HOTPOTQA_DIR = DATASETS_DIR / "hotpotqa"
LEGALBENCH_DIR = DATASETS_DIR / "legalbench_rag"
MANIFEST_PATH = DATASETS_DIR / "download_manifest.json"

HOTPOTQA_URL = (
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
)

BEIR_DATASETS = ["scifact", "nfcorpus", "fiqa", "trec-covid"]

# ── Helpers ───────────────────────────────────────────────────────────────────

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def _save_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


# ── BEIR ──────────────────────────────────────────────────────────────────────

def _download_beir_dataset(short_name: str) -> dict:
    """Download a single BEIR dataset using the beir package."""
    dest = BEIR_DIR / short_name
    if (dest / "corpus.jsonl").exists():
        log.info("BEIR/%s already downloaded — skipping", short_name)
        sizes = {
            f.name: f.stat().st_size
            for f in dest.iterdir()
            if f.is_file() and not f.name.startswith(".")
        }
        checksums = {
            f.name: sha256_file(dest / f.name)
            for f in dest.iterdir()
            if f.is_file() and not f.name.startswith(".")
        }
        return {
            "source": f"beir_package/{short_name}",
            "downloaded_at": "cached",
            "files": sizes,
            "checksums": checksums,
        }

    try:
        from beir import util as beir_util
        from beir.datasets.data_loader import GenericDataLoader
    except ImportError:
        log.error(
            "beir package not installed. Run: pip install --no-deps beir"
        )
        sys.exit(1)

    log.info("Downloading BEIR/%s ...", short_name)
    dest.mkdir(parents=True, exist_ok=True)

    # beir.util.download_and_unzip downloads to a data_path folder
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{short_name}.zip"
    data_path = beir_util.download_and_unzip(url, str(BEIR_DIR))
    downloaded_dir = Path(data_path)

    # If beir downloaded to a subdir with the same name, move files up
    if downloaded_dir != dest and downloaded_dir.exists():
        import shutil
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(downloaded_dir), str(dest))

    log.info("BEIR/%s download complete: %s", short_name, dest)

    sizes = {
        f.name: f.stat().st_size
        for f in dest.iterdir()
        if f.is_file() and not f.name.startswith(".")
    }
    checksums = {
        f.name: sha256_file(dest / f.name)
        for f in dest.iterdir()
        if f.is_file() and not f.name.startswith(".")
    }
    # Include qrels subdirectory
    qrels_dir = dest / "qrels"
    if qrels_dir.exists():
        for f in qrels_dir.iterdir():
            if f.is_file():
                sizes[f"qrels/{f.name}"] = f.stat().st_size
                checksums[f"qrels/{f.name}"] = sha256_file(f)

    return {
        "source": url,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "files": sizes,
        "checksums": checksums,
    }


# ── HotpotQA ─────────────────────────────────────────────────────────────────

def _download_hotpotqa() -> dict:
    dest = HOTPOTQA_DIR / "hotpot_dev_distractor_v1.json"
    if dest.exists():
        log.info("HotpotQA already downloaded — skipping")
        return {
            "source": HOTPOTQA_URL,
            "downloaded_at": "cached",
            "files": {"hotpot_dev_distractor_v1.json": dest.stat().st_size},
            "checksums": {"hotpot_dev_distractor_v1.json": sha256_file(dest)},
        }

    HOTPOTQA_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Downloading HotpotQA distractor-dev ...")
    urllib.request.urlretrieve(HOTPOTQA_URL, dest)
    log.info("HotpotQA download complete: %s (%d bytes)", dest, dest.stat().st_size)

    return {
        "source": HOTPOTQA_URL,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "files": {"hotpot_dev_distractor_v1.json": dest.stat().st_size},
        "checksums": {"hotpot_dev_distractor_v1.json": sha256_file(dest)},
    }


# ── LegalBench-RAG ────────────────────────────────────────────────────────────

def _download_legalbench_rag() -> dict:
    """Download LegalBench-RAG from HuggingFace datasets."""
    dest = LEGALBENCH_DIR
    marker = dest / "dataset_info.json"

    if marker.exists():
        log.info("LegalBench-RAG already downloaded — skipping")
        return {
            "source": "huggingface/legalbench-rag",
            "downloaded_at": "cached",
            "files": {},
            "checksums": {},
        }

    dest.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError:
        log.error(
            "datasets package not installed. Run: pip install --no-deps datasets"
        )
        sys.exit(1)

    log.info("Downloading LegalBench-RAG from HuggingFace ...")

    # Try to load from HuggingFace; the dataset may be named differently
    # Common HF names for LegalBench-RAG
    hf_names = [
        "nguha/legalbench",
        "legalbench/legalbench-rag",
        "legalbench",
    ]

    ds = None
    used_name = None
    for hf_name in hf_names:
        try:
            log.info("Trying HuggingFace dataset: %s", hf_name)
            ds = load_dataset(hf_name, cache_dir=str(dest / "hf_cache"))
            used_name = hf_name
            break
        except Exception as e:
            log.warning("Failed to load %s: %s", hf_name, e)
            continue

    if ds is None:
        log.warning(
            "Could not download LegalBench-RAG automatically. "
            "Please download manually and place in eval/datasets/legalbench_rag/. "
            "Writing FORMAT.md with instructions."
        )
        _write_legalbench_format_md(dest, note="Manual download required")
        # Write a minimal marker so we don't retry
        (dest / "dataset_info.json").write_text(
            json.dumps({"status": "manual_download_required", "note": "See FORMAT.md"})
        )
        return {
            "source": "manual",
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "files": {},
            "checksums": {},
        }

    # Save splits to JSONL
    files_info = {}
    checksums = {}
    for split_name, split_data in ds.items():
        out_path = dest / f"{split_name}.jsonl"
        log.info("Saving %s split (%d rows) → %s", split_name, len(split_data), out_path)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in split_data:
                f.write(json.dumps(dict(row)) + "\n")
        files_info[out_path.name] = out_path.stat().st_size
        checksums[out_path.name] = sha256_file(out_path)

    # Record schema
    sample = dict(list(ds.values())[0][0]) if ds else {}
    _write_legalbench_format_md(dest, sample_fields=list(sample.keys()), hf_name=used_name)
    (dest / "dataset_info.json").write_text(
        json.dumps({"hf_name": used_name, "splits": list(ds.keys()), "fields": list(sample.keys())})
    )

    log.info("LegalBench-RAG download complete")
    return {
        "source": f"huggingface/{used_name}",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "files": files_info,
        "checksums": checksums,
    }


def _write_legalbench_format_md(dest: Path, sample_fields=None, hf_name=None, note=None) -> None:
    lines = ["# LegalBench-RAG Format\n"]
    if note:
        lines.append(f"> **Note**: {note}\n")
    if hf_name:
        lines.append(f"**Source**: HuggingFace `{hf_name}`\n")
    lines.append("\n## Fields\n")
    if sample_fields:
        for f in sample_fields:
            lines.append(f"- `{f}`\n")
    else:
        lines.append("Fields not yet determined — run download first.\n")
    lines.append("\n## Expected structure for legalbench_rag_adapter.py\n")
    lines.append("- Each row should have: `question`, `answer`, `context`/`passage` fields\n")
    lines.append("- The adapter maps these to BenchmarkItem(category='legal')\n")
    (dest / "FORMAT.md").write_text("".join(lines))


# ── Verify ────────────────────────────────────────────────────────────────────

def _verify_all(manifest: dict) -> bool:
    ok = True
    for dataset_name, info in manifest.items():
        log.info("Verifying %s ...", dataset_name)
        checksums = info.get("checksums", {})
        for fname, expected_cs in checksums.items():
            if dataset_name.startswith("beir_"):
                short = dataset_name.replace("beir_", "")
                fpath = BEIR_DIR / short / fname
            elif dataset_name == "hotpotqa":
                fpath = HOTPOTQA_DIR / fname
            elif dataset_name == "legalbench_rag":
                fpath = LEGALBENCH_DIR / fname
            else:
                continue

            if not fpath.exists():
                log.error("MISSING: %s", fpath)
                ok = False
                continue

            actual = sha256_file(fpath)
            if actual != expected_cs:
                log.error("CHECKSUM MISMATCH: %s (expected %s, got %s)", fpath, expected_cs, actual)
                ok = False
            else:
                log.info("  OK: %s  sha256=%s", fname, actual[:16] + "...")
    return ok


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Download benchmark datasets")
    parser.add_argument("--verify", action="store_true", help="Verify existing downloads only")
    parser.add_argument("--dataset", type=str, help="Download a single dataset (e.g. beir_scifact)")
    args = parser.parse_args()

    manifest = _load_manifest()

    if args.verify:
        if not manifest:
            log.warning("No manifest found — nothing to verify. Run without --verify first.")
            sys.exit(1)
        ok = _verify_all(manifest)
        if ok:
            log.info("All checksums verified OK")
            sys.exit(0)
        else:
            log.error("Verification FAILED")
            sys.exit(1)

    # Determine which datasets to download
    if args.dataset:
        targets = [args.dataset]
    else:
        targets = [f"beir_{n}" for n in BEIR_DATASETS] + ["hotpotqa", "legalbench_rag"]

    for target in targets:
        if target.startswith("beir_"):
            short = target.replace("beir_", "")
            manifest[target] = _download_beir_dataset(short)
        elif target == "hotpotqa":
            manifest["hotpotqa"] = _download_hotpotqa()
        elif target == "legalbench_rag":
            manifest["legalbench_rag"] = _download_legalbench_rag()
        else:
            log.warning("Unknown dataset: %s", target)

    _save_manifest(manifest)
    log.info("Download manifest written to %s", MANIFEST_PATH)

    if args.verify or True:
        log.info("Running verification pass ...")
        _verify_all(manifest)


if __name__ == "__main__":
    main()
