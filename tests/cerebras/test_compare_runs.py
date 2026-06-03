"""Smoke tests for the compare_runs CLI.

Constructs minimal evalscope-shaped report JSONs in two tmp dirs (full +
pruned), invokes the CLI in-process, and asserts the rendered output +
exit code match what we'd expect.

No real `evalscope eval` invocation needed — the CLI only consumes the
serialized Report top-level fields, which are stable in the framework.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalscope_ext.tools.compare_runs import main


def _write_report(
    root: Path,
    model: str,
    benchmark: str,
    score: float,
    num: int,
) -> Path:
    """Mimic evalscope's `<root>/<some-run-id>/reports/<model>/<benchmark>.json` layout."""
    p = root / "run123" / "reports" / model / f"{benchmark}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "name": f"{model}-{benchmark}",
                "dataset_name": benchmark,
                "model_name": model,
                "score": score,
                "num": num,
                "metrics": [],
            },
            indent=2,
        )
    )
    return p


def test_perfect_agreement(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    _write_report(full, "gpt-oss-120b", "live_code_bench", score=0.71, num=315)
    _write_report(pruned, "gpt-oss-120b", "live_code_bench_pruned", score=0.69, num=32)

    rc = main(["--full", str(full), "--pruned", str(pruned)])

    out = capsys.readouterr().out
    assert rc == 0
    assert "AGREE" in out
    assert "verdict agreement: 1/1 (100%)" in out
    assert "32/315" in out


def test_disagreement_returns_nonzero(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    _write_report(full, "weak-model", "live_code_bench", score=0.48, num=315)
    _write_report(pruned, "weak-model", "live_code_bench_pruned", score=0.55, num=32)

    rc = main(["--full", str(full), "--pruned", str(pruned), "--threshold", "0.5"])

    out = capsys.readouterr().out
    assert rc == 1  # disagreement → nonzero exit for CI gating
    assert "DISAGREE" in out


def test_aa_lcr_pairing(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    _write_report(full, "kimi-k2.5", "aa_lcr", score=0.60, num=100)
    _write_report(pruned, "kimi-k2.5", "aa_lcr_pruned", score=0.58, num=10)

    rc = main(["--full", str(full), "--pruned", str(pruned)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "aa_lcr" in out
    assert "10/100" in out


def test_multiple_models_summary(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    for model, sf, sp in [("m1", 0.71, 0.69), ("m2", 0.55, 0.53), ("m3", 0.81, 0.78)]:
        _write_report(full, model, "live_code_bench", score=sf, num=315)
        _write_report(pruned, model, "live_code_bench_pruned", score=sp, num=32)

    rc = main(["--full", str(full), "--pruned", str(pruned)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verdict agreement: 3/3 (100%)" in out


def test_unmatched_reports_listed(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    _write_report(full, "model-X", "live_code_bench", score=0.71, num=315)
    # Pruned-side has a benchmark name we don't ship a pair for
    _write_report(pruned, "model-X", "some_other_pruned", score=0.7, num=10)

    rc = main(["--full", str(full), "--pruned", str(pruned)])
    out = capsys.readouterr().out
    # No pairs → no disagreement → rc 0
    assert "No matching" in out
    assert "full only:   model-X / live_code_bench" in out
    assert "pruned only: model-X / some_other_pruned" in out


def test_json_output(tmp_path, capsys):
    full = tmp_path / "full"
    pruned = tmp_path / "pruned"
    _write_report(full, "m1", "live_code_bench", score=0.71, num=315)
    _write_report(pruned, "m1", "live_code_bench_pruned", score=0.69, num=32)

    main(["--full", str(full), "--pruned", str(pruned), "--json"])
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed["summary"]["n_pairs"] == 1
    assert parsed["summary"]["n_agree"] == 1
    assert parsed["pairs"][0]["delta"] == pytest.approx(-0.02, abs=1e-9)
    assert parsed["pairs"][0]["compression"] == pytest.approx(32 / 315, abs=1e-9)
