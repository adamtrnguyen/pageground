"""Native Inspect AI `.eval` log reader, single-run summary, and paired A-vs-B comparison."""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from inspect_ai.log import EvalLog, EvalSample, read_eval_log

from pageground_core.reliability import (
    CalibrationSummary,
    McNemarResult,
    PairedBootstrapResult,
    ProportionCI,
    RepeatSummary,
    clopper_pearson_upper,
    mcnemar_exact,
    paired_bootstrap_delta,
    quantile,
    summarize_calibration,
    summarize_repeats,
    wilson_ci,
)


@dataclass(frozen=True)
class SampleRecord:
    """Normalized outcome for one `(sample_id, epoch)` execution from an Inspect `.eval` archive."""

    sample_id: str
    epoch: int
    score: float
    passed: bool
    has_error: bool
    seconds: float
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: float
    confidence: str | float | int | None = None


@dataclass(frozen=True)
class OperationalMetrics:
    total_executions: int
    error_rate: ProportionCI
    error_upper_95: float | None
    seconds_mean: float | None
    seconds_p50: float | None
    seconds_p90: float | None
    input_tokens_per_1k: float
    output_tokens_per_1k: float
    cache_hit_rate: float
    cost_usd_total: float
    cost_usd_per_1k: float

    def to_dict(self) -> dict[str, object]:
        return {
            "total_executions": self.total_executions,
            "error_rate": self.error_rate.to_dict(),
            "error_upper_95": self.error_upper_95,
            "seconds_mean": self.seconds_mean,
            "seconds_p50": self.seconds_p50,
            "seconds_p90": self.seconds_p90,
            "input_tokens_per_1k": self.input_tokens_per_1k,
            "output_tokens_per_1k": self.output_tokens_per_1k,
            "cache_hit_rate": self.cache_hit_rate,
            "cost_usd_total": self.cost_usd_total,
            "cost_usd_per_1k": self.cost_usd_per_1k,
        }


@dataclass(frozen=True)
class RunReport:
    """Complete statistical & operational reliability summary of one Inspect `.eval` log."""

    log_path: str
    task: str
    model: str
    scorer: str
    status: str
    mean_score: float | None
    pass_rate_ci: ProportionCI
    failure_upper_95: float | None
    repeats: RepeatSummary
    operational: OperationalMetrics
    calibration: CalibrationSummary | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "log_path": self.log_path,
            "task": self.task,
            "model": self.model,
            "scorer": self.scorer,
            "status": self.status,
            "mean_score": self.mean_score,
            "pass_rate_ci": self.pass_rate_ci.to_dict(),
            "failure_upper_95": self.failure_upper_95,
            "repeats": self.repeats.to_dict(),
            "operational": self.operational.to_dict(),
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
        }


@dataclass(frozen=True)
class CompareReport:
    """Paired A-vs-B statistical comparison over two Inspect `.eval` logs."""

    baseline: RunReport
    candidate: RunReport
    shared_cases: int
    mcnemar: McNemarResult
    paired_bootstrap: PairedBootstrapResult
    fixed_ids: tuple[str, ...]
    newly_wrong_ids: tuple[str, ...]
    latency_p50_delta_s: float | None
    cost_per_1k_delta_usd: float

    def to_dict(self) -> dict[str, object]:
        return {
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "shared_cases": self.shared_cases,
            "mcnemar": self.mcnemar.to_dict(),
            "paired_bootstrap": self.paired_bootstrap.to_dict(),
            "fixed_ids": list(self.fixed_ids),
            "newly_wrong_ids": list(self.newly_wrong_ids),
            "latency_p50_delta_s": self.latency_p50_delta_s,
            "cost_per_1k_delta_usd": self.cost_per_1k_delta_usd,
        }


_SCORE_LABELS: dict[str, float] = {
    "C": 1.0,
    "CORRECT": 1.0,
    "TRUE": 1.0,
    "PASS": 1.0,
    "YES": 1.0,
    "P": 0.5,
    "PARTIAL": 0.5,
    "I": 0.0,
    "INCORRECT": 0.0,
    "FALSE": 0.0,
    "FAIL": 0.0,
    "NO": 0.0,
}


def _coerce_score_str(raw: str) -> float:
    cleaned = raw.strip().upper()
    if cleaned in _SCORE_LABELS:
        return _SCORE_LABELS[cleaned]
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _coerce_score_float(raw: object) -> float:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, int | float):
        return float(raw)
    if isinstance(raw, str):
        return _coerce_score_str(raw)
    if isinstance(raw, Mapping) and raw:
        return statistics.fmean(_coerce_score_float(v) for v in raw.values())
    return 0.0


def _pick_scorer_name(samples: Sequence[EvalSample], requested: str | None) -> str:
    if requested:
        return requested
    for sample in samples:
        if sample.scores:
            return next(iter(sample.scores.keys()))
    return "default"


def _sample_usage(sample: EvalSample) -> tuple[int, int, int, int, float]:
    in_tok = out_tok = cr_tok = cw_tok = 0
    cost = 0.0
    for usage in (sample.model_usage or {}).values():
        in_tok += int(usage.input_tokens or 0)
        out_tok += int(usage.output_tokens or 0)
        cr_tok += int(usage.input_tokens_cache_read or 0)
        cw_tok += int(usage.input_tokens_cache_write or 0)
        cost += float(usage.total_cost or 0.0)
    return in_tok, out_tok, cr_tok, cw_tok, cost


def _extract_confidence(sample: EvalSample, scorer_name: str, key: str) -> str | float | int | None:
    score_obj = (sample.scores or {}).get(scorer_name)
    for container in (score_obj.metadata if score_obj else None, sample.metadata):
        if isinstance(container, Mapping) and key in container:
            val = container[key]
            if isinstance(val, str | int | float) and not isinstance(val, bool):
                return val
    return None


def _sample_to_record(
    sample: EvalSample,
    *,
    chosen: str,
    pass_threshold: float,
    confidence_key: str,
) -> SampleRecord:
    has_error = sample.error is not None
    score_obj = (sample.scores or {}).get(chosen)
    score_val = 0.0 if (has_error or score_obj is None) else _coerce_score_float(score_obj.value)
    meta_passed = (
        score_obj.metadata.get("passed") if score_obj is not None and isinstance(score_obj.metadata, Mapping) else None
    )
    if has_error:
        passed = False
    elif isinstance(meta_passed, bool):
        passed = meta_passed
    else:
        passed = score_val >= pass_threshold

    in_tok, out_tok, cr_tok, cw_tok, cost = _sample_usage(sample)
    secs = float(sample.working_time if sample.working_time is not None else (sample.total_time or 0.0))
    return SampleRecord(
        sample_id=str(sample.id),
        epoch=int(sample.epoch or 1),
        score=score_val,
        passed=passed,
        has_error=has_error,
        seconds=secs,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cr_tok,
        cache_write_tokens=cw_tok,
        cost_usd=cost,
        confidence=_extract_confidence(sample, chosen, confidence_key),
    )


def load_samples_from_eval_log(
    log_or_path: EvalLog | str | Path,
    *,
    scorer_name: str | None = None,
    pass_threshold: float = 1.0,
    confidence_key: str = "confidence",
) -> tuple[EvalLog, str, list[SampleRecord]]:
    """Read an Inspect AI `.eval` archive into normalized `SampleRecord` rows."""
    log = log_or_path if isinstance(log_or_path, EvalLog) else read_eval_log(str(log_or_path))
    raw_samples = list(log.samples or [])
    chosen = _pick_scorer_name(raw_samples, scorer_name)
    records = [
        _sample_to_record(sample, chosen=chosen, pass_threshold=pass_threshold, confidence_key=confidence_key)
        for sample in raw_samples
    ]
    return log, chosen, records


def _summarize_operational(records: Sequence[SampleRecord]) -> OperationalMetrics:
    total = len(records)
    errors = sum(1 for r in records if r.has_error)
    secs = sorted(r.seconds for r in records)
    in_tok = sum(r.input_tokens for r in records)
    out_tok = sum(r.output_tokens for r in records)
    cr_tok = sum(r.cache_read_tokens for r in records)
    cw_tok = sum(r.cache_write_tokens for r in records)
    cost_total = sum(r.cost_usd for r in records)
    scale = 1000.0 / total if total else 0.0
    billed_in = in_tok + cw_tok
    cache_hit = cr_tok / max(1, billed_in + cr_tok)
    return OperationalMetrics(
        total_executions=total,
        error_rate=wilson_ci(errors, total),
        error_upper_95=clopper_pearson_upper(errors, total),
        seconds_mean=round(statistics.fmean(secs), 3) if secs else None,
        seconds_p50=round(quantile(secs, 0.50), 3) if secs else None,
        seconds_p90=round(quantile(secs, 0.90), 3) if secs else None,
        input_tokens_per_1k=round(in_tok * scale, 1),
        output_tokens_per_1k=round(out_tok * scale, 1),
        cache_hit_rate=round(cache_hit, 4),
        cost_usd_total=round(cost_total, 6),
        cost_usd_per_1k=round(cost_total * scale, 4),
    )


def _build_run_report(
    log: EvalLog,
    log_or_path: EvalLog | str | Path,
    chosen: str,
    records: Sequence[SampleRecord],
) -> RunReport:
    by_case: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in records:
        by_case[r.sample_id].append(r)

    repeats_k = max((len(v) for v in by_case.values()), default=1)
    ok_matrix = [[r.passed for r in sorted(grp, key=lambda x: x.epoch)] for grp in by_case.values()]
    n_exec = len(records)
    n_pass = sum(1 for r in records if r.passed)
    n_fail = n_exec - n_pass

    conf_obs = [(r.confidence, r.passed) for r in records if r.confidence is not None]
    cal = summarize_calibration(conf_obs) if conf_obs else None

    return RunReport(
        log_path=str(log_or_path) if not isinstance(log_or_path, EvalLog) else (log.location or "<memory>"),
        task=str(log.eval.task or "unknown"),
        model=str(log.eval.model or "unknown"),
        scorer=chosen,
        status=str(log.status or "unknown"),
        mean_score=round(statistics.fmean(r.score for r in records), 6) if records else None,
        pass_rate_ci=wilson_ci(n_pass, n_exec),
        failure_upper_95=clopper_pearson_upper(n_fail, n_exec),
        repeats=summarize_repeats(ok_matrix, repeats=repeats_k),
        operational=_summarize_operational(records),
        calibration=cal,
    )


def summarize_eval_log(
    log_or_path: EvalLog | str | Path,
    *,
    scorer_name: str | None = None,
    pass_threshold: float = 1.0,
    confidence_key: str = "confidence",
) -> RunReport:
    """Compute a complete statistical, repeatability, calibration, and operational report for one `.eval` log."""
    log, chosen, records = load_samples_from_eval_log(
        log_or_path,
        scorer_name=scorer_name,
        pass_threshold=pass_threshold,
        confidence_key=confidence_key,
    )
    return _build_run_report(log, log_or_path, chosen, records)


def _group_records_by_id(records: Sequence[SampleRecord]) -> dict[str, list[SampleRecord]]:
    grouped: dict[str, list[SampleRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.sample_id].append(rec)
    return grouped


def _paired_case_vectors(
    shared: Sequence[str],
    base_by_id: Mapping[str, Sequence[SampleRecord]],
    cand_by_id: Mapping[str, Sequence[SampleRecord]],
) -> tuple[list[float], list[float], list[bool], list[bool], tuple[str, ...], tuple[str, ...]]:
    a_scores = [statistics.fmean(r.score for r in base_by_id[sid]) for sid in shared]
    b_scores = [statistics.fmean(r.score for r in cand_by_id[sid]) for sid in shared]
    a_ok = [all(r.passed for r in base_by_id[sid]) for sid in shared]
    b_ok = [all(r.passed for r in cand_by_id[sid]) for sid in shared]
    fixed = tuple(sid for sid, ok_a, ok_b in zip(shared, a_ok, b_ok, strict=True) if (not ok_a) and ok_b)
    newly_wrong = tuple(sid for sid, ok_a, ok_b in zip(shared, a_ok, b_ok, strict=True) if ok_a and (not ok_b))
    return a_scores, b_scores, a_ok, b_ok, fixed, newly_wrong


def compare_eval_logs(
    baseline_log: EvalLog | str | Path,
    candidate_log: EvalLog | str | Path,
    *,
    scorer_name: str | None = None,
    pass_threshold: float = 1.0,
    n_resamples: int = 2000,
    seed: int = 0,
) -> CompareReport:
    """Run paired McNemar, paired bootstrap, and sample-diff analysis on two Inspect `.eval` logs."""
    base_eval, base_chosen, base_rows = load_samples_from_eval_log(
        baseline_log, scorer_name=scorer_name, pass_threshold=pass_threshold
    )
    cand_eval, cand_chosen, cand_rows = load_samples_from_eval_log(
        candidate_log, scorer_name=scorer_name, pass_threshold=pass_threshold
    )
    base_rep = _build_run_report(base_eval, baseline_log, base_chosen, base_rows)
    cand_rep = _build_run_report(cand_eval, candidate_log, cand_chosen, cand_rows)

    base_by_id = _group_records_by_id(base_rows)
    cand_by_id = _group_records_by_id(cand_rows)
    shared = sorted(set(base_by_id) & set(cand_by_id))
    a_scores, b_scores, a_ok, b_ok, fixed, newly_wrong = _paired_case_vectors(shared, base_by_id, cand_by_id)

    p50_a = base_rep.operational.seconds_p50
    p50_b = cand_rep.operational.seconds_p50
    lat_delta = round(p50_b - p50_a, 3) if (p50_a is not None and p50_b is not None) else None
    cost_delta = round(cand_rep.operational.cost_usd_per_1k - base_rep.operational.cost_usd_per_1k, 4)

    return CompareReport(
        baseline=base_rep,
        candidate=cand_rep,
        shared_cases=len(shared),
        mcnemar=mcnemar_exact(a_ok, b_ok),
        paired_bootstrap=paired_bootstrap_delta(a_scores, b_scores, n_resamples=n_resamples, seed=seed),
        fixed_ids=fixed,
        newly_wrong_ids=newly_wrong,
        latency_p50_delta_s=lat_delta,
        cost_per_1k_delta_usd=cost_delta,
    )
