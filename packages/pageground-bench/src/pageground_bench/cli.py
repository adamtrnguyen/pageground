"""Typer CLI for PageGround benchmark inspection, corpus validation, Pareto export, and HF staging."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from pageground_bench.hf_publish import publish_hf_artifacts
from pageground_bench.tasks import SUITES, default_bundle_path
from pageground_core.reliability import ParetoPoint, pareto_frontier
from pageground_core.schema import load_sample_bundle

app = typer.Typer(help="PageGround benchmark, Pareto frontier, and Hugging Face staging CLI.")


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
    typer.echo("| Model / Arm | Stage | Cost/Latency (↓) | Provenance Score (↑) |")
    typer.echo("|---|---|---:|---:|")
    for pt in frontier:
        typer.echo(f"| {pt.label} | {pt.stage or '-'} | {pt.cost_x:.4f} | {pt.quality_y:.4f} |")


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
