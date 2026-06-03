# flake8: noqa: E501
"""LiveCodeBench v5, pruned for fast customer go/no-go signal.

Wraps the upstream `live_code_bench` adapter; loads the full dataset, then
applies the Cerebras hybrid pruner (`evalscope_ext.pruner.prune_dataset`) and
returns only the kept samples.

The full upstream evaluation pipeline (sandboxed execution, pass@k, etc.) is
unchanged — pruning happens before the eval loop sees a sample.
"""

from __future__ import annotations

from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.live_code_bench.live_code_bench_adapter import (
    LiveCodeBenchAdapter,
)
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

from evalscope_ext.pruner import load_pooled_difficulty, prune_dataset

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name="live_code_bench_pruned",
        pretty_name="Live-Code-Bench (Cerebras pruned)",
        tags=[Tags.CODING],
        description="""
## Overview

LiveCodeBench v5 evaluated on a hybrid-pruned subset (cluster + difficulty-stratify).
Produced as part of the Cerebras `evalscope_ext` extension. The full
LiveCodeBench v5 contract (sandboxed grading, `pass@k`, date filters) is
preserved; only the sample set is reduced.

Subset selection uses problem-text clustering (no model signal) and pooled
per-sample difficulty derived offline from a fixed set of reference models
(see `evalscope_ext/pruning_metadata/live_code_bench_v5.json`).

## When to use this

- Quick customer go/no-go signal on coding capability.
- CI smoke runs where the full 315-sample LCB v5 run is too expensive.

For a comprehensive evaluation, use the upstream `live_code_bench`.
""",
        dataset_id="evalscope/livecodebench_code_generation_lite_parquet",
        subset_list=["release_v5"],
        metric_list=["acc"],
        aggregation="mean_and_pass_at_k",
        eval_split="test",
        prompt_template=(
            "### Question:\n{question_content}\n\n{format_prompt} ### Answer: "
            "(use the provided format with backticks)\n\n"
        ),
        review_timeout=6,
        extra_params={
            "pruning_strategy": {
                "type": "str",
                "description": "Pruning strategy to apply. Currently only 'hybrid' is supported.",
                "value": "hybrid",
            },
            "prune_ratio": {
                "type": "float",
                "description": "Fraction of samples to keep (0.0–1.0). Default 0.1 (keep 10%).",
                "value": 0.1,
            },
            "start_date": {
                "type": "str | null",
                "description": "Filter problems starting from this date (YYYY-MM-DD). Null keeps all.",
                "value": None,
            },
            "end_date": {
                "type": "str | null",
                "description": "Filter problems up to this date (YYYY-MM-DD). Null keeps all.",
                "value": None,
            },
        },
        sandbox_config={
            "image": "python:3.11-slim",
            "tools_config": {"shell_executor": {}, "python_executor": {}},
        },
    )
)
class LiveCodeBenchPrunedAdapter(LiveCodeBenchAdapter):
    """Subclasses the upstream LCB adapter; adds a post-load pruning hook."""

    # Canonical benchmark name in pruning_metadata — pinned to the v5 release we ship.
    _DIFFICULTY_BENCHMARK = "live_code_bench_v5"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pruning_strategy: str = self.extra_params.get("pruning_strategy", "hybrid")
        self.prune_ratio: float = float(self.extra_params.get("prune_ratio", 0.1))

    def load(self) -> Dict[str, Any]:
        """Load full dataset, then drop everything outside the pruner's kept-index set.

        We rely on the parent loader for the actual fetch + per-record `Sample`
        construction, so the dataset format is identical to upstream — we only
        filter.
        """
        dataset = super().load()
        kept = self._compute_kept_set(dataset)

        for subset_name, samples in list(dataset.items()):
            dataset[subset_name] = [s for s in samples if self._sample_index(s) in kept]
            logger.info(
                f"[live_code_bench_pruned] subset={subset_name}: kept "
                f"{len(dataset[subset_name])} / {len(samples)} samples "
                f"(ratio={self.prune_ratio}, strategy={self.pruning_strategy})"
            )
        return dataset

    @staticmethod
    def _sample_index(sample) -> int:
        """Extract a stable per-sample index. evalscope `Sample` objects expose
        the source row's index via `metadata['index']` when present, otherwise
        fall back to the order they were loaded in."""
        meta = getattr(sample, "metadata", {}) or {}
        if "index" in meta:
            return int(meta["index"])
        if "id" in meta:
            try:
                return int(meta["id"])
            except (TypeError, ValueError):
                pass
        # Last-resort fallback. The real pruner should never need this path
        # because the canonical LCB loader carries indices through.
        return id(sample)

    def _compute_kept_set(self, dataset: Dict[str, Any]) -> set[int]:
        difficulty = load_pooled_difficulty(self._DIFFICULTY_BENCHMARK)
        # The pruner needs problem text per index. evalscope `Sample.input` is
        # a list of ChatMessage; for LCB the first user message contains the
        # full formatted problem.
        problem_texts: dict[int, str] = {}
        for samples in dataset.values():
            for s in samples:
                idx = self._sample_index(s)
                problem_texts[idx] = self._problem_text(s)
        result = prune_dataset(
            benchmark=self._DIFFICULTY_BENCHMARK,
            problem_texts=problem_texts,
            difficulty=difficulty,
            ratio=self.prune_ratio,
            strategy=self.pruning_strategy,
        )
        logger.info(
            f"[live_code_bench_pruned] pruner picked "
            f"{len(result.kept_indices)} / {len(problem_texts)} indices "
            f"(fingerprint={result.fingerprint})"
        )
        return set(result.kept_indices)

    @staticmethod
    def _problem_text(sample) -> str:
        msgs = getattr(sample, "input", None) or []
        parts: list[str] = []
        for m in msgs:
            c = getattr(m, "content", None)
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                for chunk in c:
                    t = getattr(chunk, "text", None) or (chunk.get("text") if isinstance(chunk, dict) else None)
                    if t:
                        parts.append(t)
        return "\n".join(parts)
