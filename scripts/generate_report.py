"""Generate Markdown + JSON benchmark report from a completed run directory.

Usage:
    python scripts/generate_report.py --run-dir eval/runs/latest
    python scripts/generate_report.py --run-dir eval/runs/2026-04-03_beir_baseline

Per BENCHMARK_SPEC.md CP-B10.
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag.eval.report import generate_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark report")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Path to run directory (default: latest run in eval/runs/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for reports (default: eval/reports/)",
    )
    args = parser.parse_args()

    runs_dir = ROOT / "eval" / "runs"
    reports_dir = ROOT / "eval" / "reports"

    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
    else:
        # Find latest run
        run_dirs = sorted(
            [d for d in runs_dir.iterdir() if d.is_dir() and not d.name.startswith(".")],
            key=lambda d: d.name,
            reverse=True,
        )
        if not run_dirs:
            log.error("No run directories found in %s", runs_dir)
            sys.exit(1)
        run_dir = run_dirs[0]
        log.info("Using latest run: %s", run_dir)

    output_dir = Path(args.output_dir) if args.output_dir else reports_dir
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    if not run_dir.exists():
        log.error("Run directory does not exist: %s", run_dir)
        sys.exit(1)

    log.info("Generating report for run: %s", run_dir.name)
    md_path, json_path = generate_report(run_dir, output_dir)

    log.info("Report generated:")
    log.info("  Markdown: %s", md_path)
    log.info("  JSON:     %s", json_path)


if __name__ == "__main__":
    main()
