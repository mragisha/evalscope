"""evalscope_ext — Cerebras pruning extension for evalscope.

Ships two paired benchmark variants (`live_code_bench_pruned`, `aa_lcr_pruned`)
that wrap their upstream counterparts and emit a deterministic kept-index subset
using a hybrid cluster + difficulty-stratify strategy.

Run contract:

    evalscope eval --model <model> --datasets live_code_bench_pruned \\
        --dataset-args '{"pruning_strategy": "hybrid", "prune_ratio": 0.1}' \\
        --output ./results_pruned/

    python -m evalscope_ext.tools.compare_runs \\
        --full ./results_full/ --pruned ./results_pruned/
"""

__version__ = "0.1.0"
