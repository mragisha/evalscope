# Cerebras `evalscope_ext` — benchmark pruning for fast customer go/no-go signal

This branch of `modelscope/evalscope` adds a pruning extension that produces
small, defensible subsets of LiveCodeBench v5 and AA-LCR. The goal is a
~10× faster customer go/no-go answer than running the full benchmarks while
preserving the verdict the full run would have given.

## Pinned upstream commit

This branch is rebased on:

```
modelscope/evalscope @ a7a412cec31205a84e8d6b383e27ee9e650e1920   (main, 2026-06-03)
```

The framework's APIs are evolving — re-target to a newer SHA at your own risk.

## What's in this branch

| Path | What it is |
|---|---|
| `evalscope/benchmarks/live_code_bench_pruned/` | New benchmark `live_code_bench_pruned`, subclasses upstream LCB and applies the pruner. |
| `evalscope/benchmarks/aa_lcr_pruned/` | New benchmark `aa_lcr_pruned`, subclasses upstream AA-LCR and applies the pruner. |
| `evalscope_ext/` | New top-level package: pruner, pruning-metadata assets, CLI tools, build scripts. |
| `requirements/cerebras_pruner.txt` | Optional deps for the pruner (sentence-transformers, scikit-learn). |

## Install

```bash
pip install -e ".[cerebras_pruner]"
```

The `cerebras_pruner` extra brings in `sentence-transformers` (≈80 MB model
downloaded on first use) and `scikit-learn`.

## Run contract

```bash
# Full reference run
evalscope eval --model <model> --datasets live_code_bench \
    --output ./results_full/

# Pruned run
evalscope eval --model <model> --datasets live_code_bench_pruned \
    --dataset-args '{"live_code_bench_pruned": {"pruning_strategy": "hybrid", "prune_ratio": 0.1}}' \
    --output ./results_pruned/

# Diagnostic: verdict agreement + score deltas
python -m evalscope_ext.tools.compare_runs \
    --full ./results_full/ --pruned ./results_pruned/
```

`pruning_strategy` is fixed at `"hybrid"` in this branch. `prune_ratio` is a
keep-fraction (0.1 = keep 10%).

## How the pruner works (one paragraph)

For each benchmark we cluster problems by topic (sentence-transformers
embeddings on the problem text → KMeans), then within each cluster bucket
by pooled per-sample difficulty (pass rate across a fixed set of reference
models, shipped as a static asset under `evalscope_ext/pruning_metadata/`).
The keep budget is apportioned across (cluster × band) cells in proportion
to cell mass, with a minimum of 1 per non-empty cluster so no topic
disappears. Selection within a cell is deterministic.

The only place reference-model data influences the selection is the pooled
difficulty band. Clustering uses problem content only. This is what defends
the strategy on a 4th unseen model — see Handout A in the challenge repo for
the full validation argument.

## Rebuilding the pruning-metadata assets

The shipped assets under `evalscope_ext/pruning_metadata/` were built once
from the Cerebras challenge `Evals/Part 1/` directory. To rebuild from a
different reference set:

```bash
python -m evalscope_ext.scripts.build_difficulty_assets \
    --evals-root /path/to/Evals/Part\ 1
```

## What's missing (in-progress)

This is a scaffolded branch — the real hybrid algorithm in
`evalscope_ext/pruner/hybrid.py` is a no-op pass-through pending task #26.
The adapters, registration, run contract, and metadata pipeline are wired
end-to-end and will exercise the real pruner the moment it lands.
