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
from pageground_core.corpus import CorpusSource, export_corpus_bundle, export_corpus_parquet
from pageground_core.reliability import ParetoPoint, pareto_frontier
from pageground_core.schema import load_sample_bundle
from pageground_core.sources import ArxivCcBySource, OpenStaxSource, PinnedDocsSource, PlannedTarget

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


def _select_corpus_sources(source: str, *, limit: int) -> tuple[list[CorpusSource], list[PlannedTarget]]:
    key = source.strip().lower()
    if key not in {"openstax", "arxiv", "docs", "all"}:
        raise typer.BadParameter("must be one of: openstax, arxiv, docs, all", param_hint="--source")
    selected: list[CorpusSource] = []
    planned: list[PlannedTarget] = []
    if key in {"openstax", "all"}:
        src_books = OpenStaxSource(limit=limit)
        selected.append(src_books)
        planned.extend(src_books.planned_targets())
    if key in {"arxiv", "all"}:
        src_arxiv = ArxivCcBySource(limit=limit, max_results=max(limit * 4, 20))
        selected.append(src_arxiv)
        planned.extend(src_arxiv.planned_targets())
    if key in {"docs", "all"}:
        src_docs = PinnedDocsSource(limit=limit)
        selected.append(src_docs)
        planned.extend(src_docs.planned_targets())
    return selected, planned


@app.command("build-corpus")
def build_corpus(
    source: str = typer.Option("all", "--source", help="Open-license source: openstax, arxiv, docs, or all."),
    out_dir: Path = typer.Option(Path("corpus_out"), "--out-dir", help="Output directory for corpus tables."),
    limit: int = typer.Option(5, "--limit", min=1, help="Maximum documents per source."),
    output_format: str = typer.Option("parquet", "--format", help="Export format: parquet or jsonl."),
    dry_run: bool = typer.Option(
        True,
        "--dry-run/--no-dry-run",
        help="Print planned open-license targets without hitting the network (default: dry-run).",
    ),
) -> None:
    """Build an open-license `pageground-corpus` bundle (dry-run by default)."""
    fmt = output_format.strip().lower()
    if fmt not in {"parquet", "jsonl"}:
        raise typer.BadParameter("must be one of: parquet, jsonl", param_hint="--format")
    sources, planned = _select_corpus_sources(source, limit=limit)
    if dry_run:
        typer.echo(f"[DRY-RUN] {len(planned)} planned target(s) across {len(sources)} source(s) -> {out_dir} ({fmt}):")
        for tgt in planned:
            typer.echo(f"  - [{tgt.source}] {tgt.target_id} ({tgt.license}): {tgt.title} -> {tgt.url}")
        return
    counts = export_corpus_parquet(sources, out_dir) if fmt == "parquet" else export_corpus_bundle(sources, out_dir)
    typer.echo(
        f"Built {fmt} corpus in {out_dir}: "
        f"{counts['documents']} docs, {counts['pages']} pages, "
        f"{counts['sections']} sections, {counts['chunks']} chunks"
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
