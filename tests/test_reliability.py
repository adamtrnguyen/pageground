"""Numerical and invariant tests for Wilson, Clopper-Pearson, bootstrap, McNemar, calibration, SGR, and Pareto."""

from __future__ import annotations

import statistics

import pytest

from pageground_core.reliability import (
    ParetoPoint,
    bootstrap_ci,
    clopper_pearson_upper,
    evaluate_calibration,
    exact_two_sided_sign_test,
    mcnemar_exact,
    mondrian_sgr_bounds,
    paired_bootstrap_delta,
    pareto_frontier,
    parse_confidence,
    summarize_calibration,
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


def test_bootstrap_ci_and_sign_test() -> None:
    bci = bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0], statistics.fmean, n_resamples=500, seed=42)
    assert bci.estimate == pytest.approx(0.6)
    assert bci.low is not None
    assert bci.high is not None
    assert bci.low < 0.6 < bci.high

    empty_bci = bootstrap_ci([], statistics.fmean)
    assert empty_bci.n == 0
    assert empty_bci.estimate is None

    assert exact_two_sided_sign_test(0, 0) == 1.0
    assert exact_two_sided_sign_test(0, 7) == pytest.approx(2 * (0.5**7), abs=1e-5)
    assert exact_two_sided_sign_test(5, 5) == 1.0


def test_summarize_calibration_and_mondrian_sgr_bounds() -> None:
    assert parse_confidence("high") == (0.90, "high")
    assert parse_confidence(0.75) == (0.75, "")
    assert parse_confidence(True) is None
    assert parse_confidence(1.5) is None

    cat = summarize_calibration([("high", True), ("high", True), ("low", False), ("medium", True)])
    assert cat.n == 4
    assert cat.brier_score is not None
    assert cat.ece is not None
    assert [b.label for b in cat.bins] == ["high", "medium", "low"]

    num = summarize_calibration([(0.95, True), (0.85, True), (0.15, False), (0.05, False)], n_bins=5)
    assert num.n == 4
    assert num.ece is not None
    assert num.ece < 0.15

    bounds = mondrian_sgr_bounds(
        slices=["books", "books", "books", "papers", "papers"],
        accepted=[True, True, False, True, True],
        is_error=[False, False, True, False, True],
    )
    by_slice = {b.slice_name: b for b in bounds}
    assert by_slice["books"].n_accepted == 2
    assert by_slice["books"].n_errors == 0
    assert by_slice["books"].risk_upper_bound is not None
    assert by_slice["books"].risk_upper_bound > 0.70
    assert by_slice["papers"].empirical_risk == pytest.approx(0.5)
