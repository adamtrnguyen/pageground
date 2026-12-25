"""Domain-agnostic, position-swapped, metadata-stripped pairwise LLM-as-judge evaluator."""

from __future__ import annotations

import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pageground_core.reliability import ProportionCI, exact_two_sided_sign_test, wilson_ci

PassWinner = Literal["first", "second", "tie"]
PairWinner = Literal["A", "B", "tie"]

_METADATA_LINE_RE = re.compile(
    r"^\s*(?:model|runner|worker|run_id|turns|cost_usd|wall_seconds|score|generated\s+by|file(?:name)?)\s*[:=].*$",
    re.IGNORECASE | re.MULTILINE,
)
_PATH_TOKEN_RE = re.compile(r"(?:/(?:Users|Volumes|home|tmp|var|private)/[^\s,;\"']+)")
_RUN_STAMP_RE = re.compile(r"\b20\d{6}T\d{6}Z-[A-Za-z0-9._-]+\b")


def strip_harness_metadata(text: str) -> str:
    """Remove runner/worker headers, filesystem paths, and run stamps before blind judging."""
    cleaned = _METADATA_LINE_RE.sub("", text)
    cleaned = _PATH_TOKEN_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _RUN_STAMP_RE.sub("[REDACTED_RUN]", cleaned)
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    return "\n".join(lines).strip()


@dataclass(frozen=True)
class PairwisePromptInput:
    """Single blind presentation of two anonymized candidate outputs `(first, second)`."""

    case_id: str
    prompt_context: str
    output_first: str
    output_second: str
    order_label: Literal["AB", "BA"] = "AB"


@dataclass(frozen=True)
class SinglePassJudgment:
    """Raw judge decision and optional rubric dimension scores from one pass."""

    winner: PassWinner
    scores_first: Mapping[str, float] = field(default_factory=dict)
    scores_second: Mapping[str, float] = field(default_factory=dict)
    rationale: str = ""


PairwiseJudgeFn = Callable[[PairwisePromptInput], SinglePassJudgment]


@dataclass(frozen=True)
class PairwiseInput:
    """One shared evaluation case comparing candidate A vs. candidate B."""

    case_id: str
    prompt_context: str
    output_a: str
    output_b: str
    gate_pass_a: bool = True
    gate_pass_b: bool = True


@dataclass(frozen=True)
class PairwiseCaseVerdict:
    """Position-swapped consensus judgment for one shared case."""

    case_id: str
    winner: PairWinner
    ab_winner: PairWinner
    ba_winner: PairWinner
    position_flipped: bool
    short_circuited: bool
    scores_a: Mapping[str, float]
    scores_b: Mapping[str, float]
    rationale_ab: str = ""
    rationale_ba: str = ""


@dataclass(frozen=True)
class PairwiseSummary:
    """Aggregate debiased pairwise comparison summary with Wilson CIs & exact sign-test p."""

    n_cases: int
    wins_a: int
    wins_b: int
    ties: int
    position_flips: int
    short_circuited: int
    win_rate_b_ex_ties: ProportionCI
    flip_rate: ProportionCI
    sign_test_p_value: float
    mean_scores_a: Mapping[str, float]
    mean_scores_b: Mapping[str, float]


def _map_pass_winner(winner: PassWinner, *, swapped: bool) -> PairWinner:
    if winner == "tie":
        return "tie"
    if not swapped:
        return "A" if winner == "first" else "B"
    return "B" if winner == "first" else "A"


def _average_maps(first: Mapping[str, float], second: Mapping[str, float]) -> dict[str, float]:
    dims = sorted(set(first) | set(second))
    out: dict[str, float] = {}
    for dim in dims:
        vals = [float(m[dim]) for m in (first, second) if dim in m]
        if vals:
            out[dim] = round(statistics.fmean(vals), 4)
    return out


def evaluate_pair(
    pair: PairwiseInput,
    judge_fn: PairwiseJudgeFn,
    *,
    short_circuit_gate: bool = True,
) -> PairwiseCaseVerdict:
    """Compare `(A, B)` in both presentation orders; any position-bias flip collapses to `tie`."""
    if short_circuit_gate and (not pair.gate_pass_a or not pair.gate_pass_b):
        if pair.gate_pass_a and not pair.gate_pass_b:
            sc_winner: PairWinner = "A"
            note = "short-circuit: A passed deterministic gate while B failed"
        elif pair.gate_pass_b and not pair.gate_pass_a:
            sc_winner = "B"
            note = "short-circuit: B passed deterministic gate while A failed"
        else:
            sc_winner = "tie"
            note = "short-circuit: both A and B failed deterministic gate"
        return PairwiseCaseVerdict(
            case_id=pair.case_id,
            winner=sc_winner,
            ab_winner=sc_winner,
            ba_winner=sc_winner,
            position_flipped=False,
            short_circuited=True,
            scores_a={},
            scores_b={},
            rationale_ab=note,
            rationale_ba=note,
        )

    clean_a = strip_harness_metadata(pair.output_a)
    clean_b = strip_harness_metadata(pair.output_b)
    ab_raw = judge_fn(PairwisePromptInput(pair.case_id, pair.prompt_context, clean_a, clean_b, "AB"))
    ba_raw = judge_fn(PairwisePromptInput(pair.case_id, pair.prompt_context, clean_b, clean_a, "BA"))

    ab_w = _map_pass_winner(ab_raw.winner, swapped=False)
    ba_w = _map_pass_winner(ba_raw.winner, swapped=True)
    flipped = ab_w != ba_w
    consensus: PairWinner = ab_w if not flipped else "tie"

    return PairwiseCaseVerdict(
        case_id=pair.case_id,
        winner=consensus,
        ab_winner=ab_w,
        ba_winner=ba_w,
        position_flipped=flipped,
        short_circuited=False,
        scores_a=_average_maps(ab_raw.scores_first, ba_raw.scores_second),
        scores_b=_average_maps(ab_raw.scores_second, ba_raw.scores_first),
        rationale_ab=ab_raw.rationale,
        rationale_ba=ba_raw.rationale,
    )


def _mean_dimension_scores(
    score_maps: Sequence[Mapping[str, float]],
    all_dims: Sequence[str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for dim in all_dims:
        vals = [scores[dim] for scores in score_maps if dim in scores]
        if vals:
            out[dim] = round(statistics.fmean(vals), 4)
    return out


def summarize_pairwise(verdicts: Sequence[PairwiseCaseVerdict]) -> PairwiseSummary:
    """Aggregate debiased pairwise verdicts into win rates, flip rate, and exact sign test."""
    n = len(verdicts)
    wins_a = sum(1 for v in verdicts if v.winner == "A")
    wins_b = sum(1 for v in verdicts if v.winner == "B")
    ties = sum(1 for v in verdicts if v.winner == "tie")
    flips = sum(1 for v in verdicts if v.position_flipped)
    short_circ = sum(1 for v in verdicts if v.short_circuited)
    judged = n - short_circ

    all_dims = sorted({d for v in verdicts for d in (*v.scores_a, *v.scores_b)})
    mean_a = _mean_dimension_scores([v.scores_a for v in verdicts], all_dims)
    mean_b = _mean_dimension_scores([v.scores_b for v in verdicts], all_dims)

    return PairwiseSummary(
        n_cases=n,
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        position_flips=flips,
        short_circuited=short_circ,
        win_rate_b_ex_ties=wilson_ci(wins_b, wins_a + wins_b),
        flip_rate=wilson_ci(flips, judged),
        sign_test_p_value=exact_two_sided_sign_test(wins_a, wins_b),
        mean_scores_a=mean_a,
        mean_scores_b=mean_b,
    )
