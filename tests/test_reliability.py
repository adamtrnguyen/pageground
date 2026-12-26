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


def _naive_calibrate_corpus(
    rows: list[object],
    *,
    target_risk: float,
    confidence: float,
    fallback_accept: float = 0.65,
    fallback_reject: float = 0.25,
) -> tuple[float, float, int, int, float | None, float | None]:
    from pageground_core.abstention import CalibrationObservation

    typed = [r for r in rows if isinstance(r, CalibrationObservation)]
    cands = sorted({round(r.score, 6) for r in typed})
    chosen_thr: float | None = None
    chosen_b = None
    for thr in cands:
        b = mondrian_sgr_bounds(
            [r.corpus for r in typed],
            [r.score >= thr for r in typed],
            [not r.sufficient for r in typed],
            confidence=confidence,
        )[0]
        if b.risk_upper_bound is not None and b.risk_upper_bound <= target_risk:
            chosen_thr, chosen_b = thr, b
            break
    if chosen_thr is None or chosen_b is None:
        chosen_b = mondrian_sgr_bounds(
            [r.corpus for r in typed],
            [r.score >= fallback_accept for r in typed],
            [not r.sufficient for r in typed],
            confidence=confidence,
        )[0]
        chosen_thr = min(1.0, max(fallback_accept, max(cands) + 1e-6) if cands else fallback_accept)
    neg = sorted(r.score for r in typed if not r.sufficient)
    rej = (
        max(0.0, min(fallback_reject, chosen_thr - 1e-3))
        if not neg
        else max(0.0, min(chosen_thr - 1e-3, neg[len(neg) // 2]))
    )
    return (
        round(chosen_thr, 6),
        round(rej, 6),
        chosen_b.n_accepted,
        chosen_b.n_errors,
        chosen_b.empirical_risk,
        chosen_b.risk_upper_bound,
    )


def test_calibrate_mondrian_gate_exact_parity() -> None:
    import random

    from pageground_core.abstention import CalibrationObservation, calibrate_mondrian_gate

    rng = random.Random(123)
    # Include unrounded >6-decimal scores where round(score, 6) > score, ties, and multi-corpus slices.
    obs: list[CalibrationObservation] = [
        CalibrationObservation("books", 0.5000006, True),
        CalibrationObservation("books", 0.5000004, False),
    ]
    for _ in range(120):
        sc = rng.random()
        obs.extend(
            (
                CalibrationObservation("books", sc, sc > 0.45 or rng.random() < 0.1),
                CalibrationObservation("papers", sc, sc > 0.75),
            )
        )

    by_corpus: dict[str, list[object]] = {}
    for item in obs:
        by_corpus.setdefault(item.corpus, []).append(item)

    for target_risk, conf in ((0.05, 0.95), (0.20, 0.95), (0.01, 0.95), (0.15, 0.40)):
        got = calibrate_mondrian_gate(obs, target_risk=target_risk, confidence=conf)
        for corpus, rows in sorted(by_corpus.items()):
            expected = _naive_calibrate_corpus(rows, target_risk=target_risk, confidence=conf)
            entry = got.by_corpus[corpus]
            actual = (
                entry.accept_threshold,
                entry.reject_threshold,
                entry.bound.n_accepted,
                entry.bound.n_errors,
                entry.bound.empirical_risk,
                entry.bound.risk_upper_bound,
            )
            assert actual == expected, f"mismatch for {corpus} target={target_risk} conf={conf}"


def test_evaluate_calibration_exact_parity() -> None:
    import math
    import random

    rng = random.Random(456)
    probs = [0.0, 0.5, 0.5, 1.0, *(rng.random() for _ in range(200))]
    labels = [p > 0.55 if i % 5 else (p < 0.4) for i, p in enumerate(probs)]
    got_ev = evaluate_calibration(probs, labels, target_tpr=0.95, max_fpr=0.05)

    pos = sorted(p for p, y in zip(probs, labels, strict=True) if y)
    neg = sorted(p for p, y in zip(probs, labels, strict=True) if not y)
    needed = max(1, math.ceil(0.95 * len(pos)))
    ref_thr = pos[max(0, len(pos) - needed)]
    ref_fpr = sum(1 for p in neg if p >= ref_thr) / len(neg)
    ref_rec = 0.0
    for cand in sorted(set(probs), reverse=True):
        if sum(1 for p in neg if p >= cand) / len(neg) <= 0.05:
            ref_rec = max(ref_rec, sum(1 for p in pos if p >= cand) / len(pos))
    assert got_ev.threshold_at_95_tpr == round(ref_thr, 4)
    assert got_ev.fpr_at_95_tpr == round(ref_fpr, 4)
    assert got_ev.recall_at_5_fpr == round(ref_rec, 4)

    # P2 bonus: NaN probabilities must not crash int(p * num_bins) in _compute_ece.
    nan_ev = evaluate_calibration([0.9, float("nan"), 0.1], [True, True, False])
    assert nan_ev.n == 3
