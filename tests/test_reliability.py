"""Numerical and invariant tests for Wilson, Clopper-Pearson, McNemar, calibration, and Pareto."""

from __future__ import annotations

import pytest

from pageground_core.reliability import (
    ParetoPoint,
    clopper_pearson_upper,
    evaluate_calibration,
    mcnemar_exact,
    paired_bootstrap_delta,
    pareto_frontier,
    summarize_repeats,
    wilson_ci,
)


def test_wilson_and_clopper_pearson_bounds() -> None:
    ci = wilson_ci(18, 20)
    assert ci.estimate == pytest.approx(0.9)
    assert ci.low is not None
    assert ci.high is not None
    assert 0.65 < ci.low < 0.9 < ci.high < 0.99

    # 0 failures in 15 trials still has exact one-sided 95% upper bound ~0.181036.
    u95 = clopper_pearson_upper(0, 15, confidence=0.95)
    assert u95 == pytest.approx(0.181036, abs=1e-4)
    assert clopper_pearson_upper(15, 15) == 1.0


def test_mcnemar_paired_bootstrap_and_repeats() -> None:
    a = [True, False, False, False, False, False, False, False, False, False]
    b = [True, True, True, True, True, True, True, True, False, False]
    mc = mcnemar_exact(a, b)
    assert mc.n10 == 0
    assert mc.n01 == 7
    assert mc.p_value < 0.02

    boot = paired_bootstrap_delta([float(x) for x in a], [float(x) for x in b], seed=7)
    assert boot.delta == pytest.approx(0.7)
    assert boot.ci_low is not None
    assert boot.ci_low > 0.3

    rep = summarize_repeats([[True, True, True], [True, False, True], [False, False, False]], repeats=3)
    assert rep.pass_at_1 == pytest.approx(5 / 9, abs=1e-4)
    assert rep.pass_pow_k == pytest.approx(1 / 3, abs=1e-4)
    assert rep.majority_accuracy == pytest.approx(2 / 3, abs=1e-4)


def test_calibration_and_pareto_frontier() -> None:
    # Monotonic rank-preserving failure: one negative outscores one positive -> nonzero FPR@95%TPR.
    probs = [0.95, 0.90, 0.85, 0.40, 0.60, 0.10, 0.05]
    labels = [True, True, True, True, False, False, False]
    rep = evaluate_calibration(probs, labels)
    assert rep.auroc == pytest.approx(11 / 12, abs=1e-3)
    assert rep.fpr_at_95_tpr == pytest.approx(1 / 3, abs=1e-3)
    assert rep.recall_at_5_fpr == pytest.approx(0.75, abs=1e-3)

    pts = [
        ParetoPoint("qwen-4b-base", cost_x=0.40, quality_y=0.42),
        ParetoPoint("qwen-4b-dominated", cost_x=0.80, quality_y=0.40),
        ParetoPoint("qwen-9b-rlvr", cost_x=1.10, quality_y=0.79),
        ParetoPoint("opus-5.5", cost_x=18.00, quality_y=0.91),
    ]
    front = pareto_frontier(pts)
    assert [p.label for p in front] == ["qwen-4b-base", "qwen-9b-rlvr", "opus-5.5"]
