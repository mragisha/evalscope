"""Build pooled-difficulty asset JSONs from the shipped Cerebras Evals/ data.

Reads `Evals/Part 1/reviews/<benchmark>__<model>.jsonl` (note: the shipped
files are stream-concatenated JSON, *not* JSONL line-per-record), pools per
sample index across the reference models, and writes
`evalscope_ext/pruning_metadata/<benchmark>.json`.

Usage:
    python -m evalscope_ext.scripts.build_difficulty_assets \\
        --evals-root /path/to/ai-model-quality-challenge/Evals/Part\\ 1

The benchmark name in the output file matches the *evalscope canonical name*
(e.g. `live_code_bench_v5`, `aa_lcr`) so the runtime adapter can look it up
without guessing.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# Mapping from the shipped filename prefix to the canonical benchmark name + score field
SHIPPED_TO_CANONICAL = {
    "live_code_bench_v5": ("live_code_bench_v5", "pass"),
    "aa_lcr": ("aa_lcr", "acc"),
}

FILENAME_RE = re.compile(r"^(?P<bench>[a-z0-9_]+)__(?P<model>.+)\.jsonl$")


def _load_json_stream(path: Path) -> list[dict]:
    """Load a file that is one-or-more concatenated JSON objects (pretty-printed
    or not). The shipped AA-LCR files are pretty-printed JSON-stream; the LCB
    files happen to be one-record-per-line but parse identically as a stream."""
    text = path.read_text()
    dec = json.JSONDecoder()
    pos, n = 0, len(text)
    out: list[dict] = []
    while pos < n:
        while pos < n and text[pos] in " \t\r\n":
            pos += 1
        if pos >= n:
            break
        obj, end = dec.raw_decode(text, pos)
        out.append(obj)
        pos = end
    return out


def _extract_score(rec: dict, field: str) -> float | None:
    val = rec.get("sample_score", {}).get("score", {}).get("value", {}).get(field)
    if val is None:
        return None
    return float(val)


def _build_one(reviews_dir: Path, shipped_prefix: str, score_field: str) -> dict:
    files = sorted(reviews_dir.glob(f"{shipped_prefix}__*.jsonl"))
    if not files:
        raise FileNotFoundError(
            f"No review files matching '{shipped_prefix}__*.jsonl' under {reviews_dir}"
        )

    per_index_scores: dict[int, list[float]] = defaultdict(list)
    models: list[str] = []
    for f in files:
        m = FILENAME_RE.match(f.name)
        if not m:
            continue
        models.append(m.group("model"))
        for rec in _load_json_stream(f):
            idx = rec.get("index")
            score = _extract_score(rec, score_field)
            if idx is None or score is None:
                continue
            per_index_scores[int(idx)].append(score)

    pass_rate = {
        idx: sum(scores) / len(scores) for idx, scores in per_index_scores.items() if scores
    }
    canonical, _ = SHIPPED_TO_CANONICAL[shipped_prefix]
    return {
        "benchmark": canonical,
        "n_models": len(models),
        "reference_models": sorted(models),
        "pass_rate": {str(k): v for k, v in sorted(pass_rate.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--evals-root",
        type=Path,
        required=True,
        help="Path to the challenge's `Evals/Part 1/` directory (contains reviews/).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "pruning_metadata",
        help="Output dir (default: evalscope_ext/pruning_metadata).",
    )
    args = ap.parse_args()

    reviews_dir = args.evals_root / "reviews"
    if not reviews_dir.is_dir():
        raise SystemExit(f"reviews/ not found under {args.evals_root}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for shipped_prefix, (canonical, score_field) in SHIPPED_TO_CANONICAL.items():
        payload = _build_one(reviews_dir, shipped_prefix, score_field)
        out = args.out_dir / f"{canonical}.json"
        out.write_text(json.dumps(payload, indent=2))
        n_idx = len(payload["pass_rate"])
        print(f"wrote {out.relative_to(args.out_dir.parent.parent)} "
              f"({n_idx} samples, {payload['n_models']} ref models)")


if __name__ == "__main__":
    main()
