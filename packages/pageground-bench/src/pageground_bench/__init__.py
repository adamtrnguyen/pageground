"""Inspect AI tasks, `.eval` reliability reporting, Pareto CLI, and Hugging Face publisher for PageGround."""

from pageground_bench.inspect_io import (
    CompareReport,
    OperationalMetrics,
    RunReport,
    SampleRecord,
    compare_eval_logs,
    load_samples_from_eval_log,
    summarize_eval_log,
)
from pageground_bench.report import (
    render_compare_markdown,
    render_pareto_markdown,
    render_summary_markdown,
)
from pageground_bench.tasks import (
    SUITES,
    abstention,
    coverage,
    factcheck,
    section,
    syntopical,
)

__all__ = [
    "SUITES",
    "CompareReport",
    "OperationalMetrics",
    "RunReport",
    "SampleRecord",
    "abstention",
    "compare_eval_logs",
    "coverage",
    "factcheck",
    "load_samples_from_eval_log",
    "render_compare_markdown",
    "render_pareto_markdown",
    "render_summary_markdown",
    "section",
    "summarize_eval_log",
    "syntopical",
]
