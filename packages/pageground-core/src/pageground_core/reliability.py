"""Pure-stdlib statistical rigor, calibration metrics, and 2D Pareto frontier computation."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Final

_NORMAL = statistics.NormalDist()
_BISECT_ITERS: Final[int] = 70
_DIGITS: Final[int] = 6


@dataclass(frozen=True)
class ProportionCI:
    estimate: float | None
    low: float | None
    high: float | None
    k: int
    n: int
    confidence: float = 0.95

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class McNemarResult:
    n10: int
    n01: int
    both_ok: int
    both_bad: int
    p_value: float
    mid_p_value: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairedBootstrapResult:
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    ni_lower_bound: float | None
    confidence: float = 0.95

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RepeatSummary:
    repeats: int
    cases: int
    pass_at_1: float | None
    pass_pow_k: float | None
    majority_accuracy: float | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    n_present: int
    n_absent: int
    auroc: float
    ece: float
    brier: float
    fpr_at_95_tpr: float
    recall_at_5_fpr: float
    threshold_at_95_tpr: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoPoint:
    """One model/system operating point for 2D `(cost_or_latency ↓, quality ↑)` Pareto plots."""

    label: str
    cost_x: float
    quality_y: float
    stage: str = ""
    ci_low: float | None = None
    ci_high: float | None = None
    pass_pow_k: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot take quantile of empty sequence")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


def wilson_ci(k: int, n: int, *, confidence: float = 0.95) -> ProportionCI:
    """Two-sided Wilson score interval for binomial proportion `k / n`."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts k={k}, n={n}")
    if n == 0:
        return ProportionCI(None, None, None, k=0, n=0, confidence=confidence)
    z = _NORMAL.inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return ProportionCI(
        estimate=round(p, _DIGITS),
        low=round(max(0.0, center - half), _DIGITS),
        high=round(min(1.0, center + half), _DIGITS),
        k=k,
        n=n,
        confidence=confidence,
    )


def _log_binom_pmf(j: int, n: int, p: float) -> float:
    return (
        math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * math.log(p) + (n - j) * math.log(1.0 - p)
    )


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_terms = [_log_binom_pmf(j, n, p) for j in range(k + 1)]
    top = max(log_terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in log_terms))


def clopper_pearson_upper(k: int, n: int, *, confidence: float = 0.95) -> float | None:
    """Exact one-sided Clopper-Pearson upper bound on true failure rate given `k` failures in `n` trials."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial counts k={k}, n={n}")
    if n == 0:
        return None
    if k == n:
        return 1.0
    alpha = 1.0 - confidence
    if k == 0:
        return round(1.0 - (alpha ** (1.0 / n)), _DIGITS)
    lo, hi = 0.0, 1.0
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, _DIGITS)


def mcnemar_exact(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> McNemarResult:
    """Exact two-sided McNemar test (+ mid-p) on paired binary outcomes."""
    if len(a_ok) != len(b_ok):
        raise ValueError("paired sequences must have equal length")
    n10 = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if a and not b)
    n01 = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if (not a) and b)
    both_ok = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if a and b)
    both_bad = sum(1 for a, b in zip(a_ok, b_ok, strict=True) if (not a) and (not b))
    n_d = n10 + n01
    if n_d == 0:
        return McNemarResult(0, 0, both_ok, both_bad, 1.0, 1.0)
    m = min(n10, n01)
    log_half = -n_d * math.log(2.0)

    def _log_term(j: int) -> float:
        return math.lgamma(n_d + 1) - math.lgamma(j + 1) - math.lgamma(n_d - j + 1) + log_half

    log_terms = [_log_term(j) for j in range(m + 1)]
    top = max(log_terms)
    tail = math.exp(top) * sum(math.exp(t - top) for t in log_terms)
    exact_p = min(1.0, 2.0 * tail)
    mid_p = 1.0 if n10 == n01 else min(1.0, max(0.0, exact_p - math.exp(_log_term(m))))
    return McNemarResult(n10, n01, both_ok, both_bad, round(exact_p, _DIGITS), round(mid_p, _DIGITS))


def paired_bootstrap_delta(
    a_scores: Sequence[float],
    b_scores: Sequence[float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Deterministic paired bootstrap on `Delta = mean(B) - mean(A)`."""
    if len(a_scores) != len(b_scores):
        raise ValueError("paired sequences must have equal length")
    n = len(a_scores)
    if n == 0:
        return PairedBootstrapResult(None, None, None, None, confidence)
    diffs = [float(b) - float(a) for a, b in zip(a_scores, b_scores, strict=True)]
    point = statistics.fmean(diffs)
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical bootstrap
    draws = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    alpha = 1.0 - confidence
    return PairedBootstrapResult(
        delta=round(point, _DIGITS),
        ci_low=round(quantile(draws, alpha / 2.0), _DIGITS),
        ci_high=round(quantile(draws, 1.0 - alpha / 2.0), _DIGITS),
        ni_lower_bound=round(quantile(draws, alpha), _DIGITS),
        confidence=confidence,
    )


def summarize_repeats(ok_matrix: Sequence[Sequence[bool]], *, repeats: int) -> RepeatSummary:
    """Compute `pass@1`, `pass^k`, and strict majority accuracy across `k` epochs."""
    n = len(ok_matrix)
    if n == 0 or repeats < 1:
        return RepeatSummary(repeats=repeats, cases=0, pass_at_1=None, pass_pow_k=None, majority_accuracy=None)
    all_flags = [flag for row in ok_matrix for flag in row]
    pass_at_1 = statistics.fmean(1.0 if flag else 0.0 for flag in all_flags)
    pass_pow_k = statistics.fmean(1.0 if (len(row) == repeats and all(row)) else 0.0 for row in ok_matrix)
    maj = statistics.fmean(1.0 if sum(row) > (repeats / 2.0) else 0.0 for row in ok_matrix)
    return RepeatSummary(
        repeats=repeats,
        cases=n,
        pass_at_1=round(pass_at_1, _DIGITS),
        pass_pow_k=round(pass_pow_k, _DIGITS),
        majority_accuracy=round(maj, _DIGITS),
    )


def compute_auroc(probs: Sequence[float], labels: Sequence[bool]) -> float:
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = sorted(range(len(probs)), key=lambda i: probs[i])
    ranks = [0.0] * len(probs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and probs[order[j + 1]] == probs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[idx] for idx, y in enumerate(labels) if y)
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def evaluate_calibration(
    probs: Sequence[float],
    labels: Sequence[bool],
    *,
    num_bins: int = 10,
    target_tpr: float = 0.95,
    max_fpr: float = 0.05,
) -> CalibrationReport:
    """Compute AUROC, ECE, Brier, FPR@95%TPR, and Recall@5%FPR for retrieval abstention."""
    n = len(probs)
    if n == 0 or n != len(labels):
        raise ValueError("probs and labels must be non-empty and equal length")
    y_float = [1.0 if y else 0.0 for y in labels]
    brier = sum((p - y) ** 2 for p, y in zip(probs, y_float, strict=True)) / n
    ece = 0.0
    for b in range(num_bins):
        lo, hi = b / num_bins, (b + 1) / num_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi or (b == num_bins - 1 and p == 1.0))]
        if not idxs:
            continue
        acc = sum(y_float[i] for i in idxs) / len(idxs)
        conf = sum(probs[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)

    pos = sorted(p for p, y in zip(probs, labels, strict=True) if y)
    neg = sorted(p for p, y in zip(probs, labels, strict=True) if not y)
    if pos and neg:
        needed = max(1, math.ceil(target_tpr * len(pos)))
        thresh_95 = pos[max(0, len(pos) - needed)]
        fpr_95 = sum(1 for p in neg if p >= thresh_95) / len(neg)

        # Highest recall achievable while keeping false positive rate <= max_fpr.
        best_recall = 0.0
        for cand in sorted(set(probs), reverse=True):
            cand_fpr = sum(1 for p in neg if p >= cand) / len(neg)
            if cand_fpr <= max_fpr:
                best_recall = max(best_recall, sum(1 for p in pos if p >= cand) / len(pos))
    else:
        thresh_95, fpr_95, best_recall = 0.5, 0.0, 0.0

    n_present = len(pos)
    return CalibrationReport(
        n=n,
        n_present=n_present,
        n_absent=n - n_present,
        auroc=round(compute_auroc(probs, labels), 4),
        ece=round(ece, 4),
        brier=round(brier, 4),
        fpr_at_95_tpr=round(fpr_95, 4),
        recall_at_5_fpr=round(best_recall, 4),
        threshold_at_95_tpr=round(thresh_95, 4),
    )


def pareto_frontier(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Return non-dominated points minimizing `cost_x` and maximizing `quality_y`, sorted by `cost_x`."""
    ordered = sorted(points, key=lambda p: (p.cost_x, -p.quality_y, p.label))
    frontier: list[ParetoPoint] = []
    best_y = -math.inf
    for pt in ordered:
        if pt.quality_y > best_y:
            frontier.append(pt)
            best_y = pt.quality_y
    return frontier
