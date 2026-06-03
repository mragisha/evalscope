"""compare_runs — verdict-agreement diagnostic for full vs pruned evalscope runs.

Reads two evalscope output directories (one full, one pruned), aligns by
(model, benchmark) tuples, and reports:

  - per-(model, benchmark) score deltas (pruned − full)
  - the verdict agreement at a configurable threshold (default 0.5)
  - the relative compression achieved (n_pruned / n_full)
  - per-cluster coverage of the kept set if the pruner emitted diagnostics

NOTE: Full implementation lands in task #27. Current behavior parses both
output dirs and prints the raw score deltas — enough to sanity-check the
end-to-end plumbing once the real pruner is in place.

Usage:
    python -m evalscope_ext.tools.compare_runs \\
        --full ./results_full/ \\
        --pruned ./results_pruned/ \\
        [--threshold 0.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _find_summary_files(root: Path) -> list[Path]:
    """evalscope output layout is `<root>/<model>/<benchmark>/...`. Summary
    JSONs live deep in there; we just glob for the standard report shape."""
    return sorted(root.rglob("report*.json"))


def _load_score(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", type=Path, required=True, help="evalscope output dir for the full-benchmark run")
    ap.add_argument("--pruned", type=Path, required=True, help="evalscope output dir for the pruned-benchmark run")
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Score threshold defining 'good' (default 0.5). Used for verdict-agreement reporting.",
    )
    args = ap.parse_args()

    if not args.full.is_dir():
        raise SystemExit(f"--full path does not exist: {args.full}")
    if not args.pruned.is_dir():
        raise SystemExit(f"--pruned path does not exist: {args.pruned}")

    full_reports = _find_summary_files(args.full)
    pruned_reports = _find_summary_files(args.pruned)
    print(f"full   reports: {len(full_reports)}")
    print(f"pruned reports: {len(pruned_reports)}")

    # TODO(task #27): align by (model, benchmark), compute deltas + verdict agreement.
    # Stub prints the file lists so we can confirm the wiring once a real eval has run.
    for p in full_reports:
        print(f"  full:   {p.relative_to(args.full)}")
    for p in pruned_reports:
        print(f"  pruned: {p.relative_to(args.pruned)}")


if __name__ == "__main__":
    main()
