"""Hybrid pruner: cluster for topical coverage + stratify by pooled difficulty.

NOTE: This file currently contains only the public interface and a no-op
placeholder implementation. The real hybrid algorithm lands in task #26.

Design (per orchestrator plan):

  1. Embed each problem's text via sentence-transformers (all-MiniLM-L6-v2).
  2. Cluster embeddings into K topical clusters (KMeans, K = sqrt(N) heuristic).
  3. Within each cluster, bucket by pooled-difficulty band (n_bands = 4).
  4. Apportion the prune-ratio budget across (cluster × band) cells in
     proportion to cell mass, with a minimum of 1 per non-empty cluster (so
     no topic disappears entirely from the kept set).
  5. Inside each cell, pick samples deterministically via per-index hash so
     ties break the same way across re-runs.

The selection only sees:
  - Problem text (clustering)         → no model signal
  - Pooled per-sample pass rate        → bounded reference-model signal
This is what defends the strategy against the "overfits 3 shipped models"
failure mode in the rubric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .difficulty import PooledDifficulty
from .cache import KeptIndexCache


@dataclass(frozen=True)
class PruneResult:
    kept_indices: list[int]
    strategy: str
    ratio: float
    fingerprint: str
    # Diagnostics for compare_runs / handouts. Populated by the real impl.
    cluster_sizes: Mapping[int, int] = field(default_factory=dict)
    cluster_kept: Mapping[int, int] = field(default_factory=dict)


class HybridPruner:
    """Cluster + difficulty-stratify pruner. See module docstring."""

    def __init__(
        self,
        n_clusters: int | None = None,
        n_difficulty_bands: int = 4,
        embedding_model: str = "all-MiniLM-L6-v2",
        cache: KeptIndexCache | None = None,
    ):
        self.n_clusters = n_clusters
        self.n_difficulty_bands = n_difficulty_bands
        self.embedding_model = embedding_model
        self.cache = cache or KeptIndexCache()

    def select(
        self,
        benchmark: str,
        problem_texts: Mapping[int, str],
        difficulty: PooledDifficulty,
        ratio: float,
    ) -> PruneResult:
        """Return the kept-index set for the given dataset.

        Implementation arrives in task #26. For now this returns all indices,
        which is a no-op pruner (useful only for end-to-end plumbing tests).
        """
        all_indices = sorted(problem_texts.keys())
        fp = self.cache.fingerprint(all_indices)

        cached = self.cache.get(benchmark, "hybrid", ratio, fp)
        if cached is not None:
            return PruneResult(
                kept_indices=cached,
                strategy="hybrid",
                ratio=ratio,
                fingerprint=fp,
            )

        # TODO(task #26): replace with real cluster + stratify implementation.
        # Current behavior: keep everything, so the adapter is wired and runnable
        # but the prune_ratio knob is inert until #26 lands.
        kept = list(all_indices)

        self.cache.put(benchmark, "hybrid", ratio, fp, kept)
        return PruneResult(
            kept_indices=kept,
            strategy="hybrid",
            ratio=ratio,
            fingerprint=fp,
        )


def prune_dataset(
    benchmark: str,
    problem_texts: Mapping[int, str],
    difficulty: PooledDifficulty,
    ratio: float,
    strategy: str = "hybrid",
) -> PruneResult:
    """Public entry point used by the *_pruned adapters."""
    if strategy != "hybrid":
        raise ValueError(
            f"Unknown pruning_strategy={strategy!r}. Only 'hybrid' is implemented."
        )
    return HybridPruner().select(benchmark, problem_texts, difficulty, ratio)
