"""compare_runs — verdict-agreement diagnostic for full vs pruned evalscope runs.

Reads two evalscope output directories, finds matching (model, benchmark) report
files, and reports the diff that actually matters for the customer use-case:

  - per-(model, benchmark) score delta (pruned − full)
  - per-(model, benchmark) verdict agreement at a configurable threshold
  - compression achieved (n_pruned / n_full)
  - aggregate summary (mean abs delta, verdict-agreement rate, max delta)

evalscope writes one report per (model, benchmark) at
`<output_root>/.../<model_name>/<benchmark_name>.json` (per
`evalscope.api.evaluator.cache.CacheManager.get_report_file`). We discover
those files via rglob, pair them by (model, base_benchmark) where the pruned
benchmark name strips its `_pruned` suffix, and read the top-level `score`
and `num` fields from each.

Usage:
    python -m evalscope_ext.tools.compare_runs \\
        --full ./results_full/ \\
        --pruned ./results_pruned/ \\
        [--threshold 0.5] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator


# Benchmarks our extension ships in pruned form. The CLI will only pair on
# these — other benchmark files in the output dirs are ignored with a note.
_PRUNED_TO_BASE = {
    "live_code_bench_pruned": "live_code_bench",
    "aa_lcr_pruned": "aa_lcr",
}


@dataclass
class ReportSummary:
    path: Path
    model_name: str
    dataset_name: str
    score: float
    num: int


@dataclass
class Pair:
    model: str
    benchmark_base: str
    full: ReportSummary
    pruned: ReportSummary
    threshold: float

    @property
    def delta(self) -> float:
        return self.pruned.score - self.full.score

    @property
    def compression(self) -> float:
        if self.full.num == 0:
            return float("nan")
        return self.pruned.num / self.full.num

    @property
    def verdict_full(self) -> bool:
        return self.full.score >= self.threshold

    @property
    def verdict_pruned(self) -> bool:
        return self.pruned.score >= self.threshold

    @property
    def verdict_agrees(self) -> bool:
        return self.verdict_full == self.verdict_pruned


def _iter_reports(root: Path) -> Iterator[ReportSummary]:
    """Walk `root`, parse any JSON that looks like an evalscope Report."""
    for path in root.rglob("*.json"):
        try:
            data = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        # evalscope Report has these top-level fields
        if not isinstance(data, dict):
            continue
        required = {"model_name", "dataset_name", "score"}
        if not required.issubset(data.keys()):
            continue
        yield ReportSummary(
            path=path,
            model_name=str(data["model_name"]),
            dataset_name=str(data["dataset_name"]),
            score=float(data["score"]),
            num=int(data.get("num", 0)),
        )


def _pair_reports(
    full_reports: list[ReportSummary],
    pruned_reports: list[ReportSummary],
    threshold: float,
) -> tuple[list[Pair], list[ReportSummary], list[ReportSummary]]:
    """Match pruned ↔ full on (model, base_benchmark). Return (pairs, unmatched_full, unmatched_pruned)."""
    full_by_key = {(r.model_name, r.dataset_name): r for r in full_reports}
    pairs: list[Pair] = []
    matched_full: set[tuple[str, str]] = set()
    unmatched_pruned: list[ReportSummary] = []

    for p in pruned_reports:
        base = _PRUNED_TO_BASE.get(p.dataset_name)
        if base is None:
            unmatched_pruned.append(p)
            continue
        full = full_by_key.get((p.model_name, base))
        if full is None:
            unmatched_pruned.append(p)
            continue
        pairs.append(
            Pair(
                model=p.model_name,
                benchmark_base=base,
                full=full,
                pruned=p,
                threshold=threshold,
            )
        )
        matched_full.add((p.model_name, base))

    unmatched_full = [
        r for r in full_reports
        if (r.model_name, r.dataset_name) not in matched_full
    ]
    return pairs, unmatched_full, unmatched_pruned


def _render_human(
    pairs: list[Pair],
    unmatched_full: list[ReportSummary],
    unmatched_pruned: list[ReportSummary],
    threshold: float,
) -> str:
    lines: list[str] = []
    lines.append(f"compare_runs — verdict threshold = {threshold}")
    lines.append("=" * 70)
    if not pairs:
        lines.append("No matching (model, benchmark) pairs found.")
    else:
        header = f"{'model':<22} {'benchmark':<22} {'full':>6} {'pruned':>7} {'Δ':>7} {'n_p/n_f':>10} {'verdict':>10}"
        lines.append(header)
        lines.append("-" * len(header))
        for p in sorted(pairs, key=lambda x: (x.model, x.benchmark_base)):
            verdict_mark = "AGREE" if p.verdict_agrees else "DISAGREE"
            lines.append(
                f"{p.model:<22.22} {p.benchmark_base:<22.22} "
                f"{p.full.score:>6.3f} {p.pruned.score:>7.3f} "
                f"{p.delta:>+7.3f} {p.pruned.num:>4d}/{p.full.num:<5d} "
                f"{verdict_mark:>10}"
            )
        lines.append("-" * len(header))
        n = len(pairs)
        n_agree = sum(1 for p in pairs if p.verdict_agrees)
        max_abs = max(abs(p.delta) for p in pairs)
        mean_abs = sum(abs(p.delta) for p in pairs) / n
        lines.append(
            f"verdict agreement: {n_agree}/{n} ({100 * n_agree / n:.0f}%)   "
            f"mean |Δ|: {mean_abs:.3f}   max |Δ|: {max_abs:.3f}"
        )

    if unmatched_full or unmatched_pruned:
        lines.append("")
        lines.append("Unmatched reports:")
        for r in unmatched_full:
            lines.append(f"  full only:   {r.model_name} / {r.dataset_name}")
        for r in unmatched_pruned:
            lines.append(f"  pruned only: {r.model_name} / {r.dataset_name}")
    return "\n".join(lines)


def _render_json(
    pairs: list[Pair],
    unmatched_full: list[ReportSummary],
    unmatched_pruned: list[ReportSummary],
    threshold: float,
) -> str:
    out = {
        "threshold": threshold,
        "pairs": [
            {
                "model": p.model,
                "benchmark_base": p.benchmark_base,
                "full_score": p.full.score,
                "pruned_score": p.pruned.score,
                "delta": p.delta,
                "n_full": p.full.num,
                "n_pruned": p.pruned.num,
                "compression": p.compression,
                "verdict_full": p.verdict_full,
                "verdict_pruned": p.verdict_pruned,
                "verdict_agrees": p.verdict_agrees,
            }
            for p in pairs
        ],
        "summary": (
            {
                "n_pairs": len(pairs),
                "n_agree": sum(1 for p in pairs if p.verdict_agrees),
                "mean_abs_delta": sum(abs(p.delta) for p in pairs) / len(pairs),
                "max_abs_delta": max(abs(p.delta) for p in pairs),
            }
            if pairs
            else {"n_pairs": 0, "n_agree": 0, "mean_abs_delta": 0.0, "max_abs_delta": 0.0}
        ),
        "unmatched_full": [
            {"model": r.model_name, "dataset": r.dataset_name, "path": str(r.path)}
            for r in unmatched_full
        ],
        "unmatched_pruned": [
            {"model": r.model_name, "dataset": r.dataset_name, "path": str(r.path)}
            for r in unmatched_pruned
        ],
    }
    return json.dumps(out, indent=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full", type=Path, required=True, help="evalscope output dir for the full-benchmark run")
    ap.add_argument("--pruned", type=Path, required=True, help="evalscope output dir for the pruned-benchmark run")
    ap.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Score threshold defining 'good' for verdict agreement (default 0.5).",
    )
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of the human table.")
    args = ap.parse_args(argv)

    if not args.full.is_dir():
        print(f"error: --full path does not exist: {args.full}", file=sys.stderr)
        return 2
    if not args.pruned.is_dir():
        print(f"error: --pruned path does not exist: {args.pruned}", file=sys.stderr)
        return 2

    full_reports = list(_iter_reports(args.full))
    pruned_reports = list(_iter_reports(args.pruned))

    pairs, unmatched_full, unmatched_pruned = _pair_reports(
        full_reports, pruned_reports, args.threshold
    )

    if args.json:
        print(_render_json(pairs, unmatched_full, unmatched_pruned, args.threshold))
    else:
        print(_render_human(pairs, unmatched_full, unmatched_pruned, args.threshold))

    # Exit non-zero if any pair disagrees — useful for CI gating.
    return 0 if all(p.verdict_agrees for p in pairs) else 1


if __name__ == "__main__":
    sys.exit(main())
