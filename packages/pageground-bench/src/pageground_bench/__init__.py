"""Inspect AI tasks, `.eval` reliability reporting, Pareto CLI, and Hugging Face publisher for PageGround."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_CHART2_EXPORTS = frozenset(
    {
        "ArmMetrics",
        "Chart2Report",
        "ItemDiagnostic",
        "build_contrastive_stage2_verifier",
        "render_chart2_markdown",
        "render_chart2_svg",
        "run_chart2_scaffold",
        "write_chart2_preview",
    }
)
_INSPECT_EXPORTS = frozenset(
    {
        "CompareReport",
        "OperationalMetrics",
        "RunReport",
        "SampleRecord",
        "compare_eval_logs",
        "load_samples_from_eval_log",
        "summarize_eval_log",
    }
)
_REPORT_EXPORTS = frozenset(
    {
        "render_compare_markdown",
        "render_pareto_markdown",
        "render_summary_markdown",
    }
)
_SCAFFOLD_EXPORTS = frozenset(
    {
        "ScaffoldItemAudit",
        "ScaffoldVerificationReport",
        "render_suite_review_markdown",
        "verify_scaffold",
    }
)
_TASKS_EXPORTS = frozenset(
    {
        "SUITES",
        "abstention",
        "coverage",
        "factcheck",
        "section",
        "syntopical",
    }
)


def __getattr__(name: str) -> Any:
    if name == "SUITES":
        from pageground_core.schema import SUITES

        return SUITES
    if name in _TASKS_EXPORTS:
        from pageground_bench import tasks

        return getattr(tasks, name)
    if name in _INSPECT_EXPORTS:
        from pageground_bench import inspect_io

        return getattr(inspect_io, name)
    if name in _CHART2_EXPORTS:
        from pageground_bench import chart2

        return getattr(chart2, name)
    if name in _SCAFFOLD_EXPORTS:
        from pageground_bench import scaffold

        return getattr(scaffold, name)
    if name in _REPORT_EXPORTS:
        from pageground_bench import report

        return getattr(report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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
