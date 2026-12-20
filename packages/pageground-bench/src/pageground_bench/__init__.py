"""Inspect AI tasks, `.eval` reliability reporting, Pareto CLI, and Hugging Face publisher for PageGround."""

from pageground_bench.chart2 import (
    ArmMetrics,
    Chart2Report,
    ItemDiagnostic,
    build_contrastive_stage2_verifier,
    render_chart2_markdown,
    render_chart2_svg,
    run_chart2_scaffold,
    write_chart2_preview,
)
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
from pageground_bench.scaffold import (
    ScaffoldItemAudit,
    ScaffoldVerificationReport,
    render_suite_review_markdown,
    verify_scaffold,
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
    "ArmMetrics",
    "Chart2Report",
    "CompareReport",
    "ItemDiagnostic",
    "OperationalMetrics",
    "RunReport",
    "SampleRecord",
    "ScaffoldItemAudit",
    "ScaffoldVerificationReport",
    "abstention",
    "build_contrastive_stage2_verifier",
    "compare_eval_logs",
    "coverage",
    "factcheck",
    "load_samples_from_eval_log",
    "render_chart2_markdown",
    "render_chart2_svg",
    "render_compare_markdown",
    "render_pareto_markdown",
    "render_suite_review_markdown",
    "render_summary_markdown",
    "run_chart2_scaffold",
    "section",
    "summarize_eval_log",
    "syntopical",
    "verify_scaffold",
    "write_chart2_preview",
]
