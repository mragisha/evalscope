# flake8: noqa: E501
"""AA-LCR pruned for fast customer go/no-go signal.

Wraps the upstream `aa_lcr` adapter; loads the full dataset, then applies the
Cerebras hybrid pruner and returns only the kept samples.

Note on judge noise: AA-LCR is LLM-judged, so the per-sample `acc` field used
to compute pooled difficulty carries judge variance. The hybrid pruner's
difficulty stratification absorbs some of this (by bucketing into bands
rather than treating the rate as a continuous signal), but Handout A should
flag this as an assumption.
"""

from __future__ import annotations

from typing import Any, Dict

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.aa_lcr.aa_lcr_adapter import AALCRAdapter
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

from evalscope_ext.pruner import load_pooled_difficulty, prune_dataset

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name="aa_lcr_pruned",
        pretty_name="AA-LCR (Cerebras pruned)",
        tags=[Tags.KNOWLEDGE, Tags.REASONING, Tags.LONG_CONTEXT],
        description="""
## Overview

AA-LCR evaluated on a hybrid-pruned subset (cluster + difficulty-stratify).
Produced as part of the Cerebras `evalscope_ext` extension. The full AA-LCR
contract (multi-document long-context retrieval, LLM-judge scoring) is
preserved; only the sample set is reduced.

Subset selection uses question-text clustering and pooled per-sample
difficulty from a fixed set of reference models — see
`evalscope_ext/pruning_metadata/aa_lcr.json`.

## When to use this

- Quick customer go/no-go signal on long-context reasoning capability.
- CI smoke runs where the full 100-sample AA-LCR run is too expensive.

For comprehensive evaluation, use the upstream `aa_lcr`.
""",
        dataset_id="evalscope/AA-LCR",
        metric_list=["acc"],
        few_shot_num=0,
        train_split=None,
        eval_split="test",
        prompt_template="",  # inherited from parent at runtime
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
            "text_dir": {
                "type": "str | null",
                "description": "Local directory containing extracted AA-LCR text files; if null will auto-download.",
                "value": None,
            },
        },
    )
)
class AALCRPrunedAdapter(AALCRAdapter):
    _DIFFICULTY_BENCHMARK = "aa_lcr"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pruning_strategy: str = self.extra_params.get("pruning_strategy", "hybrid")
        self.prune_ratio: float = float(self.extra_params.get("prune_ratio", 0.1))

    def load(self) -> Dict[str, Any]:
        dataset = super().load()
        kept = self._compute_kept_set(dataset)

        for subset_name, samples in list(dataset.items()):
            dataset[subset_name] = [s for s in samples if self._sample_index(s) in kept]
            logger.info(
                f"[aa_lcr_pruned] subset={subset_name}: kept "
                f"{len(dataset[subset_name])} / {len(samples)} samples "
                f"(ratio={self.prune_ratio}, strategy={self.pruning_strategy})"
            )
        return dataset

    @staticmethod
    def _sample_index(sample) -> int:
        meta = getattr(sample, "metadata", {}) or {}
        if "index" in meta:
            return int(meta["index"])
        if "id" in meta:
            try:
                return int(meta["id"])
            except (TypeError, ValueError):
                pass
        return id(sample)

    def _compute_kept_set(self, dataset: Dict[str, Any]) -> set[int]:
        difficulty = load_pooled_difficulty(self._DIFFICULTY_BENCHMARK)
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
            f"[aa_lcr_pruned] pruner picked "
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
