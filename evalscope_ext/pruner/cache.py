"""Deterministic kept-index cache.

A pruner's choice of kept indices is a pure function of (benchmark, strategy,
ratio, dataset_fingerprint). Caching keyed on that tuple means a reviewer rerun
gets bitwise-identical pruned sets — important because evalscope reports
already aggregate across (benchmark, model) and we don't want non-determinism
sneaking into the verdict.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

try:
    from evalscope.constants import DEFAULT_EVALSCOPE_CACHE_DIR
except ImportError:  # pruner is usable standalone for offline scripts + tests
    DEFAULT_EVALSCOPE_CACHE_DIR = str(Path.home() / ".cache" / "evalscope")


class KeptIndexCache:
    """File-backed cache mapping (benchmark, strategy, ratio, fingerprint) → kept indices."""

    def __init__(self, cache_root: Path | None = None):
        root = Path(cache_root) if cache_root else Path(DEFAULT_EVALSCOPE_CACHE_DIR) / "cerebras_pruner"
        root.mkdir(parents=True, exist_ok=True)
        self.root = root

    @staticmethod
    def fingerprint(indices: Iterable[int]) -> str:
        """Stable short hash over the dataset's full index set — guards against silent
        upstream dataset drift (a new LCB v5 release with extra samples shouldn't
        reuse the prior kept set)."""
        s = ",".join(str(i) for i in sorted(indices))
        return hashlib.sha256(s.encode()).hexdigest()[:16]

    def _path(self, benchmark: str, strategy: str, ratio: float, fingerprint: str) -> Path:
        # ratio rounded to 3 decimals to avoid float-key churn
        return self.root / f"{benchmark}__{strategy}__r{round(ratio, 3)}__{fingerprint}.json"

    def get(
        self, benchmark: str, strategy: str, ratio: float, fingerprint: str
    ) -> list[int] | None:
        p = self._path(benchmark, strategy, ratio, fingerprint)
        if not p.exists():
            return None
        return json.loads(p.read_text())["kept_indices"]

    def put(
        self,
        benchmark: str,
        strategy: str,
        ratio: float,
        fingerprint: str,
        kept_indices: list[int],
    ) -> None:
        p = self._path(benchmark, strategy, ratio, fingerprint)
        p.write_text(json.dumps({
            "benchmark": benchmark,
            "strategy": strategy,
            "ratio": ratio,
            "fingerprint": fingerprint,
            "kept_indices": sorted(kept_indices),
        }, indent=2))
