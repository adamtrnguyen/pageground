"""Typer CLI for PageGround benchmark inspection, `.eval` reliability reports, Pareto export, and HF staging."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from pageground_bench.hf_publish import publish_hf_artifacts
from pageground_bench.inspect_io import compare_eval_logs, summarize_eval_log
from pageground_bench.report import (
    render_compare_markdown,
    render_pareto_markdown,
    render_summary_markdown,
)
from pageground_bench.tasks import SUITES, default_bundle_path
from pageground_core.reliability import ParetoPoint, pareto_frontier
from pageground_core.schema import load_sample_bundle

app = typer.Typer(help="PageGround benchmark, Inspect `.eval` reliability, Pareto frontier, and HF staging CLI.")


@app.command("list")
def list_tasks() -> None:
    """List all registered Inspect AI tasks in `pageground_bench`."""
    for suite in SUITES:
        typer.echo(f"pageground_bench/{suite}")


@app.command("validate-corpus")
def validate_corpus(
    path: Path | None = typer.Option(None, "--path", help="Corpus JSON bundle to license-check."),
) -> None:
    """Fail-closed SPDX open-license check over a corpus bundle."""
    bundle = load_sample_bundle(path or default_bundle_path())
    typer.echo(
        f"OK: {len(bundle.documents)} open-license docs, {len(bundle.pages)} verbatim pages, {len(bundle.tasks)} tasks"
    )


@app.command("summary")
def cmd_summary(
    log_path: Path = typer.Argument(..., help="Path to an Inspect AI `.eval` log file."),
    scorer: str | None = typer.Option(None, "--scorer", help="Explicit scorer key (defaults to first scorer)."),
    threshold: float = typer.Option(1.0, "--threshold", help="Minimum numeric score considered a pass."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON instead of Markdown."),
) -> None:
    """Summarize one Inspect `.eval` archive with Wilson CIs, Clopper-Pearson U95, pass^k, and latency/cost."""
    report = summarize_eval_log(log_path, scorer_name=scorer, pass_threshold=threshold)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        return
    typer.echo(render_summary_markdown(report))


@app.command("compare")
def cmd_compare(
    baseline: Path = typer.Argument(..., help="Baseline `.eval` log path (A)."),
    candidate: Path = typer.Argument(..., help="Candidate `.eval` log path (B)."),
    scorer: str | None = typer.Option(None, "--scorer", help="Explicit scorer key."),
    threshold: float = typer.Option(1.0, "--threshold", help="Minimum numeric score considered a pass."),
    resamples: int = typer.Option(2000, "--resamples", help="Deterministic bootstrap resamples."),
    seed: int = typer.Option(0, "--seed", help="Bootstrap PRNG seed."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON instead of Markdown."),
) -> None:
    """Compare two Inspect `.eval` logs with exact McNemar, paired bootstrap CI, and sample ID diffs."""
    diff = compare_eval_logs(
        baseline,
        candidate,
        scorer_name=scorer,
        pass_threshold=threshold,
        n_resamples=resamples,
        seed=seed,
    )
    if as_json:
        typer.echo(json.dumps(diff.to_dict(), indent=2))
        return
    typer.echo(render_compare_markdown(diff))


@app.command("pareto")
def compute_pareto(
    points_json: Path = typer.Argument(..., help="JSON list of {label, cost_x, quality_y, stage} points."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON instead of Markdown."),
) -> None:
    """Extract the 2D `(cost/latency ↓, quality ↑)` non-dominated Pareto frontier."""
    raw = json.loads(points_json.read_text(encoding="utf-8"))
    points = [
        ParetoPoint(
            label=str(p["label"]),
            cost_x=float(p["cost_x"]),
            quality_y=float(p["quality_y"]),
            stage=str(p.get("stage", "")),
            ci_low=float(p["ci_low"]) if p.get("ci_low") is not None else None,
            ci_high=float(p["ci_high"]) if p.get("ci_high") is not None else None,
            pass_pow_k=float(p["pass_pow_k"]) if p.get("pass_pow_k") is not None else None,
        )
        for p in raw
    ]
    frontier = pareto_frontier(points)
    if as_json:
        typer.echo(json.dumps([p.to_dict() for p in frontier], indent=2))
        return
    typer.echo(render_pareto_markdown(frontier))


@app.command("publish-hf")
def publish_hf(
    namespace: str = typer.Option("adamtrnguyen", "--namespace", help="Target Hugging Face user or org."),
    apply: bool = typer.Option(False, "--apply", help="Create/upload repos on HF Hub (defaults to local dry-run)."),
    repo_root: Path | None = typer.Option(None, "--repo-root", help="Root of the pageground repository."),
) -> None:
    """Validate licenses & cards, stage HF folders, and optionally push to Hugging Face Hub."""
    lines = publish_hf_artifacts(repo_root or Path.cwd(), namespace=namespace, apply=apply)
    for line in lines:
        typer.echo(line)


def main() -> None:
    app()
