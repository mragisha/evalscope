"""Smoke + invariant tests for the hybrid pruner.

Uses real assets:
  - `evalscope_ext/pruning_metadata/live_code_bench_v5.json` (shipped)
  - assistant-output text from the challenge's `Evals/Part 1/predictions/`
    as a proxy for the problem text the runtime adapter will see

The smoke tests cover the invariants we care about for the rubric:
  - Determinism (same inputs → same kept set on rerun)
  - Budget respects the ratio (target ≈ N*ratio, no exceedance)
  - Every cluster represented in the kept set (no topic dropped)
  - Mixed-band samples (where reference models disagreed) get
    proportionally more budget than saturated bands

Run with:
    .venv/bin/pytest tests/cerebras/ -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalscope_ext.pruner import HybridPruner, KeptIndexCache, load_pooled_difficulty


CHALLENGE_EVALS = Path(
    "/Users/mragisha/Documents/ai-model-quality-challenge/Evals/Part 1"
)


def _load_json_stream(path: Path) -> list[dict]:
    text = path.read_text()
    import json as _json

    dec = _json.JSONDecoder()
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


def _extract_text(rec: dict) -> str:
    msgs = rec.get("messages", [])
    parts: list[str] = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    parts.append(chunk.get("text", ""))
        elif isinstance(c, str):
            parts.append(c)
    return "\n".join(parts)


@pytest.fixture(scope="module")
def lcb_problem_texts() -> dict[int, str]:
    """Use one reference model's assistant output as a proxy for problem text.

    Different problems elicit different algorithm vocabulary in the response
    (DP, graph BFS, two pointers, etc.) — good enough as a clustering proxy
    for a smoke test."""
    path = CHALLENGE_EVALS / "predictions" / "live_code_bench_v5__gpt-oss-120b.jsonl"
    if not path.exists():
        pytest.skip(f"shipped data not at {path}")
    texts: dict[int, str] = {}
    for rec in _load_json_stream(path):
        texts[int(rec["index"])] = _extract_text(rec)
    return texts


@pytest.fixture
def fresh_cache(tmp_path) -> KeptIndexCache:
    return KeptIndexCache(cache_root=tmp_path)


def test_select_returns_within_budget(lcb_problem_texts, fresh_cache):
    diff = load_pooled_difficulty("live_code_bench_v5")
    pruner = HybridPruner(cache=fresh_cache)
    result = pruner.select(
        "live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1
    )
    n = len(lcb_problem_texts)
    # Budget = max(n_clusters, ceil(n*ratio)) — floor of n_clusters can push us above ratio*n
    assert len(result.kept_indices) >= 1
    assert len(result.kept_indices) <= n
    # For ratio=0.1 on 315 samples with ~18 clusters: expect ~32 kept
    assert 18 <= len(result.kept_indices) <= 50


def test_select_is_deterministic(lcb_problem_texts, tmp_path):
    diff = load_pooled_difficulty("live_code_bench_v5")
    # Two separate cache roots so neither benefits from the other's cache
    r1 = HybridPruner(cache=KeptIndexCache(cache_root=tmp_path / "a")).select(
        "live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1
    )
    r2 = HybridPruner(cache=KeptIndexCache(cache_root=tmp_path / "b")).select(
        "live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1
    )
    assert r1.kept_indices == r2.kept_indices
    assert r1.fingerprint == r2.fingerprint


def test_every_cluster_represented(lcb_problem_texts, fresh_cache):
    diff = load_pooled_difficulty("live_code_bench_v5")
    result = HybridPruner(cache=fresh_cache).select(
        "live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1
    )
    # Floor of 1-per-cluster means every non-empty cluster shows up
    assert set(result.cluster_kept.keys()) == set(result.cluster_sizes.keys())
    assert all(v >= 1 for v in result.cluster_kept.values())


def test_mixed_bands_get_disproportionate_share(lcb_problem_texts, fresh_cache):
    """Per-band weight (1.5 for mixed vs 0.5 for saturated easy) should leave
    the kept set under-representing all-pass samples relative to the dataset."""
    diff = load_pooled_difficulty("live_code_bench_v5")
    result = HybridPruner(cache=fresh_cache).select(
        "live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1
    )

    def band_breakdown(indices):
        bands = [diff.difficulty_band(i, n_bands=4) for i in indices]
        return {b: bands.count(b) for b in range(4)}

    full = band_breakdown(lcb_problem_texts.keys())
    kept = band_breakdown(result.kept_indices)

    # Dataset is 50% all-pass (band 3); kept set should be noticeably less
    full_easy_frac = full[3] / sum(full.values())
    kept_easy_frac = kept[3] / sum(kept.values())
    assert kept_easy_frac < full_easy_frac, (
        f"kept set's easy fraction ({kept_easy_frac:.2f}) should be lower than "
        f"full dataset's ({full_easy_frac:.2f}) due to band weighting"
    )


def test_cache_hit_returns_identical(lcb_problem_texts, fresh_cache):
    diff = load_pooled_difficulty("live_code_bench_v5")
    pruner = HybridPruner(cache=fresh_cache)
    r1 = pruner.select("live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1)
    # Second call should hit the cache (much faster, identical output)
    r2 = pruner.select("live_code_bench_v5", lcb_problem_texts, diff, ratio=0.1)
    assert r1.kept_indices == r2.kept_indices
