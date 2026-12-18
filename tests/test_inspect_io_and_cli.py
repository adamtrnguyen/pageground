"""End-to-end tests writing and reading real Inspect AI `.eval` archives plus CLI output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalLog, EvalSample, EvalSpec, write_eval_log
from inspect_ai.model import ModelUsage
from inspect_ai.scorer import Score
from typer.testing import CliRunner

from pageground_bench.cli import app
from pageground_bench.inspect_io import compare_eval_logs, summarize_eval_log


def _make_log(path: Path, *, model: str, outcomes: list[tuple[str, int, str, float, float]]) -> Path:
    samples = [
        EvalSample(
            id=sid,
            epoch=epoch,
            input=f"prompt {sid}",
            target="",
            scores={"acc": Score(value=val, metadata={"confidence": conf})},
            working_time=secs,
            model_usage={
                model: ModelUsage(
                    input_tokens=500,
                    output_tokens=100,
                    total_tokens=600,
                    input_tokens_cache_read=250,
                    total_cost=0.002,
                )
            },
        )
        for sid, epoch, val, secs, conf in outcomes
    ]
    log = EvalLog(
        status="success",
        eval=EvalSpec(
            task="pageground/factcheck",
            model=model,
            created="2026-12-18T09:00:00Z",
            dataset=EvalDataset(),
            config=EvalConfig(),
        ),
        samples=samples,
    )
    write_eval_log(log, str(path))
    return path


def test_real_inspect_eval_roundtrip_summary_compare_and_cli(tmp_path: Path) -> None:
    base_path = _make_log(
        tmp_path / "baseline.eval",
        model="vllm/qwen3-4b-base",
        outcomes=[
            ("c1", 1, "C", 1.2, 0.90),
            ("c1", 2, "I", 1.4, 0.80),
            ("c2", 1, "I", 1.5, 0.70),
            ("c2", 2, "I", 1.3, 0.60),
            ("c3", 1, "C", 1.0, 0.95),
            ("c3", 2, "C", 1.1, 0.95),
        ],
    )
    cand_path = _make_log(
        tmp_path / "candidate.eval",
        model="vllm/qwen3-4b-rlvr",
        outcomes=[
            ("c1", 1, "C", 0.9, 0.90),
            ("c1", 2, "C", 1.0, 0.90),
            ("c2", 1, "C", 1.1, 0.85),
            ("c2", 2, "C", 1.0, 0.85),
            ("c3", 1, "C", 0.8, 0.95),
            ("c3", 2, "C", 0.9, 0.95),
        ],
    )

    rep = summarize_eval_log(base_path)
    assert rep.task == "pageground/factcheck"
    assert rep.repeats.repeats == 2
    assert rep.repeats.cases == 3
    assert rep.repeats.pass_at_1 == pytest.approx(0.5)
    assert rep.repeats.pass_pow_k == pytest.approx(1 / 3, abs=1e-4)
    assert rep.calibration is not None
    assert rep.calibration.n == 6
    assert rep.operational.cache_hit_rate == pytest.approx(250 / 750, abs=1e-4)

    diff = compare_eval_logs(base_path, cand_path, n_resamples=500, seed=7)
    assert diff.shared_cases == 3
    assert diff.fixed_ids == ("c1", "c2")
    assert diff.newly_wrong_ids == ()
    assert diff.paired_bootstrap.delta == pytest.approx(0.5)

    runner = CliRunner()
    res_sum = runner.invoke(app, ["summary", str(base_path), "--json"])
    assert res_sum.exit_code == 0
    parsed = json.loads(res_sum.stdout)
    assert parsed["task"] == "pageground/factcheck"

    res_sum_md = runner.invoke(app, ["summary", str(base_path)])
    assert res_sum_md.exit_code == 0
    assert "Reliability Summary" in res_sum_md.stdout
    assert "Calibration ECE / Brier" in res_sum_md.stdout

    res_cmp = runner.invoke(app, ["compare", str(base_path), str(cand_path)])
    assert res_cmp.exit_code == 0
    assert "Exact McNemar" in res_cmp.stdout
    assert "c1, c2" in res_cmp.stdout

    res_cmp_json = runner.invoke(app, ["compare", str(base_path), str(cand_path), "--json"])
    assert res_cmp_json.exit_code == 0
    cmp_parsed = json.loads(res_cmp_json.stdout)
    assert cmp_parsed["shared_cases"] == 3
    assert cmp_parsed["fixed_ids"] == ["c1", "c2"]
