"""Markdown renderers for Inspect AI reliability summaries, paired diffs, and Pareto tables."""

from __future__ import annotations

from collections.abc import Sequence

from pageground_bench.inspect_io import CompareReport, RunReport
from pageground_core.reliability import ParetoPoint


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.1f}%"


def _fmt_sec(val: float | None) -> str:
    return "—" if val is None else f"{val}s"


def render_summary_markdown(report: RunReport) -> str:
    ci = report.pass_rate_ci
    op = report.operational
    rep = report.repeats
    lines = [
        f"### Reliability Summary — `{report.task}` (`{report.model}`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Scorer | `{report.scorer}` |",
        f"| Cases × Epochs | {rep.cases} × {rep.repeats} ({op.total_executions} executions) |",
        f"| pass@1 (95% Wilson CI) | {_fmt_pct(ci.estimate)} [{_fmt_pct(ci.low)}, {_fmt_pct(ci.high)}] |",
        f"| pass^{rep.repeats} | {_fmt_pct(rep.pass_pow_k)} |",
        f"| Majority Accuracy | {_fmt_pct(rep.majority_accuracy)} |",
        f"| Failure Rate Clopper-Pearson U95 | ≤ {_fmt_pct(report.failure_upper_95)} |",
        f"| Error Rate (U95) | {_fmt_pct(op.error_rate.estimate)} (≤ {_fmt_pct(op.error_upper_95)}) |",
        f"| Latency p50 / p90 (s) | {_fmt_sec(op.seconds_p50)} / {_fmt_sec(op.seconds_p90)} |",
        f"| Cost / 1k · Cache Hit | ${op.cost_usd_per_1k:.4f} · {_fmt_pct(op.cache_hit_rate)} |",
    ]
    cal = report.calibration
    if cal is not None and cal.n > 0 and cal.ece is not None and cal.brier_score is not None:
        lines.append(f"| Calibration ECE / Brier (n={cal.n}) | {cal.ece:.4f} / {cal.brier_score:.4f} |")
    return "\n".join(lines)


def render_compare_markdown(diff: CompareReport) -> str:
    pb = diff.paired_bootstrap
    mc = diff.mcnemar
    lines = [
        f"### Paired Comparison — `{diff.baseline.model}` → `{diff.candidate.model}` (`{diff.baseline.task}`)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Shared Cases | {diff.shared_cases} |",
        f"| Paired Bootstrap Δ (95% CI) | {pb.delta:+.4f} [{pb.ci_low:+.4f}, {pb.ci_high:+.4f}] |"
        if pb.delta is not None and pb.ci_low is not None and pb.ci_high is not None
        else "| Paired Bootstrap Δ (95% CI) | — |",
        f"| Non-Inferiority Bound (Δ_0.05) | {pb.ni_lower_bound:+.4f} |"
        if pb.ni_lower_bound is not None
        else "| Non-Inferiority Bound (Δ_0.05) | — |",
        f"| Exact McNemar p / mid-p | {mc.p_value:.4f} / {mc.mid_p_value:.4f} (fixed={mc.n01}, regressed={mc.n10}) |",
        f"| Latency p50 Δ (s) | {diff.latency_p50_delta_s:+.3f}s |"
        if diff.latency_p50_delta_s is not None
        else "| Latency p50 Δ (s) | — |",
        f"| Cost / 1k Δ (USD) | ${diff.cost_per_1k_delta_usd:+.4f} |",
    ]
    if diff.fixed_ids:
        lines.append(f"\n**Fixed ({len(diff.fixed_ids)}):** {', '.join(diff.fixed_ids[:20])}")
    if diff.newly_wrong_ids:
        lines.append(f"**Newly Wrong ({len(diff.newly_wrong_ids)}):** {', '.join(diff.newly_wrong_ids[:20])}")
    return "\n".join(lines)


def render_pareto_markdown(frontier: Sequence[ParetoPoint]) -> str:
    lines = [
        "| Model / Arm | Stage | Cost/Latency (↓) | Quality (↑) | pass^k |",
        "|---|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {pt.label} | {pt.stage or '-'} | {pt.cost_x:.4f} | {pt.quality_y:.4f} | {_fmt_pct(pt.pass_pow_k)} |"
        for pt in frontier
    )
    return "\n".join(lines)
