"""Inspect AI entrypoint registry (`[project.entry-points.inspect_ai]`)."""

from pageground_bench.tasks import (
    abstention,
    coverage,
    factcheck,
    section,
    syntopical,
)

__all__ = [
    "abstention",
    "coverage",
    "factcheck",
    "section",
    "syntopical",
]
