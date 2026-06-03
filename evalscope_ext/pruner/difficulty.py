"""Pooled per-sample difficulty derived from the shipped reference-model reviews.

The shipped Cerebras challenge data lives under `Evals/Part 1/{predictions,reviews}/`
and includes per-sample pass/fail across three reference models for LCB v5 and AA-LCR.
We pre-compute the pooled pass rate per sample index (offline, via
`evalscope_ext.scripts.build_difficulty_assets`) and ship the result as a static
JSON inside `evalscope_ext/pruning_metadata/`.

At pruning time we only ever read these static assets — the reference-model raw
data never enters the runtime path. This bounds reference-model leakage to the
single dimension of "pooled difficulty" and keeps the unseen-4th-model defense
intact: clustering uses problem content (no model signal at all), and difficulty
stratification uses only the aggregate, not per-model patterns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping


METADATA_DIR = Path(__file__).resolve().parent.parent / "pruning_metadata"


@dataclass(frozen=True)
class PooledDifficulty:
    """Per-index difficulty asset for one benchmark.

    `pass_rate[index]` is the mean pass/accuracy across the reference models for
    that sample. `n_models` records how many reference models contributed (so a
    consumer can downweight low-confidence entries if they want).
    """

    benchmark: str
    pass_rate: Mapping[int, float]
    n_models: int
    reference_models: tuple[str, ...]

    def difficulty_band(self, index: int, n_bands: int = 4) -> int:
        """Bucket a sample's pass rate into one of `n_bands` equal-width bands.

        Band 0 is hardest (lowest pass rate); band `n_bands - 1` is easiest.
        """
        p = self.pass_rate.get(index)
        if p is None:
            return n_bands // 2  # unknown → middle band, neither favored nor penalized
        # clamp + bucket
        p = max(0.0, min(1.0, p))
        band = int(p * n_bands)
        return min(band, n_bands - 1)


def load_pooled_difficulty(benchmark: str) -> PooledDifficulty:
    """Load the static pruning-metadata asset for a benchmark.

    Raises FileNotFoundError if the asset hasn't been built yet — run
    `python -m evalscope_ext.scripts.build_difficulty_assets` first.
    """
    asset_path = METADATA_DIR / f"{benchmark}.json"
    if not asset_path.exists():
        raise FileNotFoundError(
            f"Pruning metadata not found at {asset_path}. "
            f"Build it via `python -m evalscope_ext.scripts.build_difficulty_assets "
            f"--evals-root <path-to-Evals>/Part\\ 1`."
        )
    payload = json.loads(asset_path.read_text())
    return PooledDifficulty(
        benchmark=payload["benchmark"],
        pass_rate={int(k): float(v) for k, v in payload["pass_rate"].items()},
        n_models=int(payload["n_models"]),
        reference_models=tuple(payload["reference_models"]),
    )
