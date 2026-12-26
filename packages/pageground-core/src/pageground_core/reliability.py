"""Pure-stdlib statistical rigor, calibration, Mondrian SGR bounds, and 2D Pareto frontier computation."""

from __future__ import annotations

import bisect
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Final, TypeVar

_T = TypeVar("_T")

_NORMAL = statistics.NormalDist()
_BISECT_ITERS: Final[int] = 70
_DIGITS: Final[int] = 6
DEFAULT_CONFIDENCE_PROBS: Final[Mapping[str, float]] = {
    "high": 0.90,
    "medium": 0.65,
    "low": 0.35,
}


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
class BootstrapCI:
    estimate: float | None
    low: float | None
    high: float | None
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
class CalibrationBin:
    label: str
    count: int
    mean_confidence: float
    accuracy: float
    abs_gap: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSummary:
    n: int
    brier_score: float | None
    ece: float | None
    mean_confidence: float | None
    accuracy: float | None
    overconfidence: float | None
    bins: tuple[CalibrationBin, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "brier_score": self.brier_score,
            "ece": self.ece,
            "mean_confidence": self.mean_confidence,
            "accuracy": self.accuracy,
            "overconfidence": self.overconfidence,
            "bins": [b.to_dict() for b in self.bins],
        }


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
class MondrianSliceBound:
    """Exact Clopper-Pearson Selective Guarantee Risk (SGR) upper bound for one corpus/domain slice."""

    slice_name: str
    n_accepted: int
    n_errors: int
    empirical_risk: float | None
    risk_upper_bound: float | None
    confidence: float = 0.95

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
    lo_val = float(sorted_vals[lo])
    hi_val = float(sorted_vals[hi])
    if lo == hi or lo_val == hi_val:
        return lo_val
    frac = pos - lo
    delta = hi_val - lo_val
    interp = (lo_val * (1.0 - frac) + hi_val * frac) if math.isinf(delta) else (lo_val + frac * delta)
    return min(hi_val, max(lo_val, interp))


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


def binom_cdf(k: int, n: int, p: float) -> float:
    """Exact binomial cumulative distribution `P(X <= k)` for `X ~ Binomial(n, p)`."""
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
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return round(hi, _DIGITS)


def bootstrap_ci(
    items: Sequence[_T],
    stat_fn: Callable[[Sequence[_T]], float],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapCI:
    """Deterministic percentile bootstrap CI over independent evaluation units."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    n = len(items)
    if n == 0:
        return BootstrapCI(None, None, None, n=0, confidence=confidence)
    point = float(stat_fn(items))
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical bootstrap
    draws = sorted(float(stat_fn([items[rng.randrange(n)] for _ in range(n)])) for _ in range(n_resamples))
    alpha = 1.0 - confidence
    return BootstrapCI(
        estimate=round(point, _DIGITS),
        low=round(quantile(draws, alpha / 2.0), _DIGITS),
        high=round(quantile(draws, 1.0 - alpha / 2.0), _DIGITS),
        n=n,
        confidence=confidence,
    )


def _binomial_half_tail(m: int, n_d: int) -> tuple[float, float]:
    log_half = -n_d * math.log(2.0)

    def _log_term(j: int) -> float:
        return math.lgamma(n_d + 1) - math.lgamma(j + 1) - math.lgamma(n_d - j + 1) + log_half

    log_terms = [_log_term(j) for j in range(m + 1)]
    top = max(log_terms)
    tail = math.exp(top) * sum(math.exp(t - top) for t in log_terms)
    return tail, math.exp(log_terms[-1])


def exact_two_sided_sign_test(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial sign test over non-tied pairwise outcomes."""
    if wins_a < 0 or wins_b < 0:
        raise ValueError(f"win counts must be non-negative: wins_a={wins_a}, wins_b={wins_b}")
    n_d = wins_a + wins_b
    if n_d == 0:
        return 1.0
    tail, _ = _binomial_half_tail(min(wins_a, wins_b), n_d)
    return round(min(1.0, 2.0 * tail), _DIGITS)


def _count_paired_outcomes(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> tuple[int, int, int, int]:
    n10 = n01 = both_ok = both_bad = 0
    for a, b in zip(a_ok, b_ok, strict=True):
        if a and b:
            both_ok += 1
        elif a:
            n10 += 1
        elif b:
            n01 += 1
        else:
            both_bad += 1
    return n10, n01, both_ok, both_bad


def mcnemar_exact(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> McNemarResult:
    """Exact two-sided McNemar test (+ mid-p) on paired binary outcomes."""
    if len(a_ok) != len(b_ok):
        raise ValueError("paired sequences must have equal length")
    n10, n01, both_ok, both_bad = _count_paired_outcomes(a_ok, b_ok)
    n_d = n10 + n01
    if n_d == 0:
        return McNemarResult(0, 0, both_ok, both_bad, 1.0, 1.0)
    tail, pmf_m = _binomial_half_tail(min(n10, n01), n_d)
    exact_p = min(1.0, 2.0 * tail)
    mid_p = 1.0 if n10 == n01 else min(1.0, max(0.0, exact_p - pmf_m))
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


def _compute_ece(probs: Sequence[float], y_float: Sequence[float], num_bins: int) -> float:
    n = len(probs)
    counts = [0] * num_bins
    sum_p = [0.0] * num_bins
    sum_y = [0.0] * num_bins
    for p, y in zip(probs, y_float, strict=True):
        if not (0.0 <= p <= 1.0):
            continue
        b = num_bins - 1 if p == 1.0 else min(num_bins - 1, int(p * num_bins))
        while b > 0 and p < b / num_bins:
            b -= 1
        while b + 1 < num_bins and p >= (b + 1) / num_bins:
            b += 1
        counts[b] += 1
        sum_p[b] += p
        sum_y[b] += y
    ece = 0.0
    for count, sp, sy in zip(counts, sum_p, sum_y, strict=True):
        if count:
            ece += (count / n) * abs((sy / count) - (sp / count))
    return ece


def _operating_point_metrics(
    probs: Sequence[float],
    pos: Sequence[float],
    neg: Sequence[float],
    *,
    target_tpr: float,
    max_fpr: float,
) -> tuple[float, float, float]:
    n_pos = len(pos)
    n_neg = len(neg)
    if not n_pos or not n_neg:
        return 0.5, 0.0, 0.0
    needed = max(1, math.ceil(target_tpr * n_pos))
    thresh_95 = pos[max(0, n_pos - needed)]
    fpr_95 = (n_neg - bisect.bisect_left(neg, thresh_95)) / n_neg

    best_recall = 0.0
    for cand in sorted(set(probs), reverse=True):
        fpr = (n_neg - bisect.bisect_left(neg, cand)) / n_neg
        if fpr > max_fpr:
            break
        recall = (n_pos - bisect.bisect_left(pos, cand)) / n_pos
        if recall > best_recall:
            best_recall = recall
    return thresh_95, fpr_95, best_recall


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
    ece = _compute_ece(probs, y_float, num_bins)

    pos = sorted(p for p, y in zip(probs, labels, strict=True) if y)
    neg = sorted(p for p, y in zip(probs, labels, strict=True) if not y)
    thresh_95, fpr_95, best_recall = _operating_point_metrics(probs, pos, neg, target_tpr=target_tpr, max_fpr=max_fpr)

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


def parse_confidence(
    raw: str | float | int | None,
    *,
    label_probs: Mapping[str, float] = DEFAULT_CONFIDENCE_PROBS,
) -> tuple[float, str] | None:
    """Parse categorical (`high`/`medium`/`low`) or numeric `[0, 1]` confidence."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int | float):
        val = float(raw)
        return (val, "") if math.isfinite(val) and 0.0 <= val <= 1.0 else None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned in label_probs:
        prob = float(label_probs[cleaned])
        return (prob, cleaned) if math.isfinite(prob) and 0.0 <= prob <= 1.0 else None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return (val, "") if math.isfinite(val) and 0.0 <= val <= 1.0 else None


def _make_calibration_bin(label: str, pairs: Sequence[tuple[float, float]]) -> CalibrationBin:
    mean_c = statistics.fmean(p for p, _ in pairs)
    acc = statistics.fmean(y for _, y in pairs)
    return CalibrationBin(
        label=label,
        count=len(pairs),
        mean_confidence=round(mean_c, _DIGITS),
        accuracy=round(acc, _DIGITS),
        abs_gap=round(abs(acc - mean_c), _DIGITS),
    )


def _build_categorical_bins(
    parsed: Sequence[tuple[float, str, float]],
    label_probs: Mapping[str, float],
) -> tuple[CalibrationBin, ...]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for prob, label, y in parsed:
        grouped.setdefault(label, []).append((prob, y))
    ordered = sorted(grouped, key=lambda lbl: (-label_probs.get(lbl, 0.0), lbl))
    return tuple(_make_calibration_bin(label, grouped[label]) for label in ordered)


def _build_numeric_bins(
    parsed: Sequence[tuple[float, str, float]],
    n_bins: int,
) -> tuple[CalibrationBin, ...]:
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for prob, _, y in parsed:
        buckets[min(n_bins - 1, int(prob * n_bins))].append((prob, y))
    width = 1.0 / n_bins
    return tuple(
        _make_calibration_bin(f"[{idx * width:.2f},{(idx + 1) * width:.2f}]", pairs)
        for idx, pairs in enumerate(buckets)
        if pairs
    )


def _build_calibration_bins(
    parsed: Sequence[tuple[float, str, float]],
    *,
    n_bins: int,
    label_probs: Mapping[str, float],
) -> tuple[CalibrationBin, ...]:
    if all(label for _, label, _ in parsed):
        return _build_categorical_bins(parsed, label_probs)
    return _build_numeric_bins(parsed, n_bins)


def summarize_calibration(
    observations: Sequence[tuple[str | float | int | None, bool]],
    *,
    n_bins: int = 5,
    label_probs: Mapping[str, float] = DEFAULT_CONFIDENCE_PROBS,
) -> CalibrationSummary:
    """Compute Brier score, Expected Calibration Error (ECE), overconfidence, and reliability bins."""
    parsed: list[tuple[float, str, float]] = []
    for raw_conf, is_correct in observations:
        maybe = parse_confidence(raw_conf, label_probs=label_probs)
        if maybe is not None:
            prob, label = maybe
            parsed.append((prob, label, 1.0 if is_correct else 0.0))
    n = len(parsed)
    if n == 0:
        return CalibrationSummary(0, None, None, None, None, None, ())
    brier = statistics.fmean((p - y) ** 2 for p, _, y in parsed)
    mean_conf = statistics.fmean(p for p, _, _ in parsed)
    acc = statistics.fmean(y for _, _, y in parsed)
    bins = _build_calibration_bins(parsed, n_bins=n_bins, label_probs=label_probs)
    ece = sum((b.count / n) * b.abs_gap for b in bins)
    return CalibrationSummary(
        n=n,
        brier_score=round(brier, _DIGITS),
        ece=round(ece, _DIGITS),
        mean_confidence=round(mean_conf, _DIGITS),
        accuracy=round(acc, _DIGITS),
        overconfidence=round(mean_conf - acc, _DIGITS),
        bins=bins,
    )


def mondrian_sgr_bounds(
    slices: Sequence[str],
    accepted: Sequence[bool],
    is_error: Sequence[bool],
    *,
    confidence: float = 0.95,
) -> list[MondrianSliceBound]:
    """Compute per-slice exact Clopper-Pearson Selective Guarantee Risk (SGR) upper bounds."""
    if not (len(slices) == len(accepted) == len(is_error)):
        raise ValueError("slices, accepted, and is_error must have identical length")
    grouped: dict[str, list[bool]] = defaultdict(list)
    for sl, acc, err in zip(slices, accepted, is_error, strict=True):
        if acc:
            grouped[sl].append(err)
        else:
            grouped.setdefault(sl, [])

    out: list[MondrianSliceBound] = []
    for sl in sorted(grouped):
        errs = grouped[sl]
        n_acc = len(errs)
        n_err = sum(1 for e in errs if e)
        out.append(
            MondrianSliceBound(
                slice_name=sl,
                n_accepted=n_acc,
                n_errors=n_err,
                empirical_risk=round(n_err / n_acc, _DIGITS) if n_acc else None,
                risk_upper_bound=clopper_pearson_upper(n_err, n_acc, confidence=confidence),
                confidence=confidence,
            )
        )
    return out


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
