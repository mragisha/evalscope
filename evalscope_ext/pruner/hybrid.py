"""Hybrid pruner: cluster for topical coverage + stratify by pooled difficulty.

Pipeline (deterministic):

  1. Embed each problem's text via sentence-transformers (`all-MiniLM-L6-v2`).
  2. KMeans cluster the embeddings (K ≈ sqrt(N) by default).
  3. Bucket each sample by (cluster_id, difficulty_band) into cells.
  4. Allocate the keep budget: floor of 1 per non-empty cluster (so no topic
     disappears), then distribute the remainder across clusters in proportion
     to weighted cluster mass.
  5. Within each cluster, split its quota across difficulty bands in proportion
     to (band_size × band_weight) — the band weights upweight the *mixed*
     bands (1/3 and 2/3 pass) where the reference models disagreed, because
     those are the samples that actually separate strong from weak models.
     Saturated bands (all-pass / all-fail) get less budget per unit of mass.
  6. Within each (cluster, band) cell, pick the quota deterministically via
     a stable salted hash on the sample index.

The only place reference-model data enters this pipeline is the difficulty
band lookup. Clustering uses problem text alone. That's the boundary that
defends the strategy on an unseen 4th model.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from .cache import KeptIndexCache
from .difficulty import PooledDifficulty

# Band ordering matches PooledDifficulty.difficulty_band:
#   0 = hardest (all reference models failed)
#   1 = hard    (most failed; mixed band)
#   2 = medium  (most passed; mixed band)
#   3 = easiest (all reference models passed)
# Mixed bands are 1.5× weight — they carry the discriminative signal.
# All-pass and all-fail samples are saturated, less signal per kept sample.
_DEFAULT_BAND_WEIGHTS: tuple[float, ...] = (1.0, 1.5, 1.5, 0.5)

# Characters of each problem fed to the embedder. Captures the problem
# statement (LCB) and the question stem + first context fragment (AA-LCR).
# The transformer further truncates to its max_seq_length (256 tokens).
_DEFAULT_TEXT_CHARS = 1024


@dataclass(frozen=True)
class PruneResult:
    kept_indices: list[int]
    strategy: str
    ratio: float
    fingerprint: str
    cluster_sizes: Mapping[int, int] = field(default_factory=dict)
    cluster_kept: Mapping[int, int] = field(default_factory=dict)


def _stable_hash(index: int, salt: str) -> int:
    """Deterministic per-index hash for within-cell tiebreaking.

    Salting on (benchmark, strategy, ratio, dataset fingerprint) means
    different runs over the same dataset still produce identical orderings
    for identical inputs, but a re-run with a tweaked ratio doesn't simply
    take the same prefix (which would defeat the rebalancing).
    """
    s = f"{salt}|{index}".encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big")


def _largest_remainder(
    raw: Mapping[int, float], target: int, cap: Mapping[int, int]
) -> dict[int, int]:
    """Apportion `target` integer units across keys in proportion to `raw`,
    respecting per-key max from `cap`. Standard largest-remainder method.

    Deterministic: ties on the fractional remainder are broken by sorting
    on the key itself.
    """
    floors = {k: min(int(v), cap[k]) for k, v in raw.items()}
    used = sum(floors.values())
    remainders = sorted(
        ((raw[k] - floors[k], k) for k in raw if floors[k] < cap[k]),
        key=lambda t: (-t[0], t[1]),
    )
    out = dict(floors)
    needed = target - used
    for _, k in remainders:
        if needed <= 0:
            break
        if out[k] < cap[k]:
            out[k] += 1
            needed -= 1
    return out


class HybridPruner:
    """Cluster (topic) × stratify (difficulty) pruner. See module docstring."""

    def __init__(
        self,
        n_clusters: int | None = None,
        n_difficulty_bands: int = 4,
        band_weights: Sequence[float] = _DEFAULT_BAND_WEIGHTS,
        embedding_model: str = "all-MiniLM-L6-v2",
        text_chars: int = _DEFAULT_TEXT_CHARS,
        random_seed: int = 0,
        cache: KeptIndexCache | None = None,
    ):
        self.n_clusters = n_clusters
        self.n_difficulty_bands = n_difficulty_bands
        if len(band_weights) != n_difficulty_bands:
            raise ValueError(
                f"band_weights length {len(band_weights)} != n_difficulty_bands {n_difficulty_bands}"
            )
        self.band_weights = tuple(band_weights)
        self.embedding_model = embedding_model
        self.text_chars = text_chars
        self.random_seed = random_seed
        self.cache = cache or KeptIndexCache()
        self._embedder = None

    def _embed(self, texts: list[str]):
        from sentence_transformers import SentenceTransformer

        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model)
        return self._embedder.encode(
            [t[: self.text_chars] for t in texts],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

    def _cluster(self, embeddings):
        from sklearn.cluster import KMeans

        n = len(embeddings)
        k = self.n_clusters or max(2, math.ceil(math.sqrt(n)))
        k = min(k, n)
        km = KMeans(n_clusters=k, random_state=self.random_seed, n_init=10)
        return km.fit_predict(embeddings)

    def select(
        self,
        benchmark: str,
        problem_texts: Mapping[int, str],
        difficulty: PooledDifficulty,
        ratio: float,
    ) -> PruneResult:
        all_indices = sorted(problem_texts.keys())
        n = len(all_indices)
        fp = self.cache.fingerprint(all_indices)

        cached = self.cache.get(benchmark, "hybrid", ratio, fp)
        if cached is not None:
            return PruneResult(
                kept_indices=cached, strategy="hybrid", ratio=ratio, fingerprint=fp
            )

        if n == 0:
            return PruneResult(kept_indices=[], strategy="hybrid", ratio=ratio, fingerprint=fp)

        texts = [problem_texts[i] for i in all_indices]
        embeddings = self._embed(texts)
        cluster_labels = self._cluster(embeddings)

        salt = f"{benchmark}|hybrid|{round(ratio, 3)}|{fp}"

        cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        cluster_sizes: dict[int, int] = defaultdict(int)
        for idx, cluster in zip(all_indices, cluster_labels):
            c = int(cluster)
            cluster_sizes[c] += 1
            band = difficulty.difficulty_band(idx, n_bands=self.n_difficulty_bands)
            cells[(c, band)].append(idx)

        n_clusters_actual = len(cluster_sizes)
        target_budget = min(n, max(n_clusters_actual, math.ceil(n * ratio)))

        cell_weights: dict[tuple[int, int], float] = {}
        cluster_total_weight: dict[int, float] = defaultdict(float)
        for (c, band), members in cells.items():
            w = len(members) * self.band_weights[band]
            cell_weights[(c, band)] = w
            cluster_total_weight[c] += w

        cluster_floor = {c: 1 for c in cluster_sizes}
        floor_total = sum(cluster_floor.values())
        remaining = target_budget - floor_total
        total_weight = sum(cluster_total_weight.values())

        if total_weight > 0 and remaining > 0:
            raw = {
                c: cluster_floor[c]
                + remaining * (cluster_total_weight[c] / total_weight)
                for c in cluster_sizes
            }
        else:
            raw = {c: float(cluster_floor[c]) for c in cluster_sizes}

        cluster_quota = _largest_remainder(raw, target=target_budget, cap=cluster_sizes)

        cell_quota: dict[tuple[int, int], int] = {}
        for c in cluster_sizes:
            cluster_cells = {
                b: cell_weights[(c, b)]
                for b in range(self.n_difficulty_bands)
                if (c, b) in cells
            }
            if not cluster_cells:
                continue
            cap = {b: len(cells[(c, b)]) for b in cluster_cells}
            total_c = sum(cluster_cells.values())
            if total_c > 0:
                raw_b = {
                    b: cluster_quota[c] * (cluster_cells[b] / total_c)
                    for b in cluster_cells
                }
            else:
                raw_b = {b: float(cluster_quota[c]) / len(cluster_cells) for b in cluster_cells}
            band_quota = _largest_remainder(raw_b, target=cluster_quota[c], cap=cap)
            for b, q in band_quota.items():
                cell_quota[(c, b)] = q

        kept: list[int] = []
        cluster_kept: dict[int, int] = defaultdict(int)
        for (c, band), members in cells.items():
            q = cell_quota.get((c, band), 0)
            if q <= 0:
                continue
            sorted_members = sorted(members, key=lambda i: _stable_hash(i, salt))
            picked = sorted_members[:q]
            kept.extend(picked)
            cluster_kept[c] += len(picked)

        kept.sort()

        result = PruneResult(
            kept_indices=kept,
            strategy="hybrid",
            ratio=ratio,
            fingerprint=fp,
            cluster_sizes=dict(cluster_sizes),
            cluster_kept=dict(cluster_kept),
        )
        self.cache.put(benchmark, "hybrid", ratio, fp, kept)
        return result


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
