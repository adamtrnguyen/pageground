"""Typer CLI for PageGround benchmark inspection, reproducible corpus builds, `.eval` reports, and HF staging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

from pageground_bench.paths import default_bundle_path
from pageground_core.schema import SUITES

if TYPE_CHECKING:
    from pageground_core.sources import (
        CorpusBuildReceipt,
        FetchBytesFn,
        ManifestTarget,
        OutputFormat,
        ProfileKind,
    )

_PROFILES: dict[str, ProfileKind] = {"smoke": "smoke", "full": "full"}
_FORMATS: dict[str, OutputFormat] = {"parquet": "parquet", "jsonl": "jsonl"}


def _parse_profile(raw: str) -> ProfileKind:
    cleaned = raw.strip().lower()
    if cleaned not in _PROFILES:
        raise typer.BadParameter("must be one of: smoke, full", param_hint="--profile")
    return _PROFILES[cleaned]


def _parse_format(raw: str) -> OutputFormat:
    cleaned = raw.strip().lower()
    if cleaned not in _FORMATS:
        raise typer.BadParameter("must be one of: parquet, jsonl", param_hint="--format")
    return _FORMATS[cleaned]


def _parse_source(raw: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned not in {"openstax", "arxiv", "docs", "all"}:
        raise typer.BadParameter("must be one of: openstax, arxiv, docs, all", param_hint="--source")
    return cleaned


def _run_validate_corpus(target: Path) -> None:
    if target.is_dir() or target.name in {"build_manifest.json", "manifest.json"}:
        from pageground_core.corpus import verify_built_corpus

        report = verify_built_corpus(target)
        licenses = ", ".join(report.licenses) if report.licenses else "none"
        typer.echo(
            f"OK: verified {report.format} corpus ({report.document_count} docs, "
            f"{report.page_count} pages, {report.section_count} sections, {report.chunk_count} chunks; "
            f"{len(report.verified_files)} files SHA-256 OK; licenses={licenses}; "
            f"sha256={report.manifest_sha256[:12]})"
        )
        return
    if target.suffix.lower() == ".toml":
        from pageground_core.sources import load_corpus_manifest

        manifest = load_corpus_manifest(target)
        licenses = ", ".join(sorted({t.spdx_license for t in manifest.targets}))
        typer.echo(
            f"OK: manifest {manifest.manifest_id} has {len(manifest.targets)} SPDX-valid targets "
            f"(licenses={licenses}; sha256={manifest.sha256[:12]})"
        )
        return
    from pageground_core.schema import load_sample_bundle

    bundle = load_sample_bundle(target)
    typer.echo(
        f"OK: {len(bundle.documents)} open-license docs, {len(bundle.pages)} verbatim pages, {len(bundle.tasks)} tasks"
    )


def _echo_dry_run_plan(
    manifest_id: str,
    manifest_sha256: str,
    profile: ProfileKind,
    selected: tuple[ManifestTarget, ...],
    *,
    out_dir: Path,
    cache_dir: Path,
    output_format: OutputFormat,
    build_index: bool,
) -> None:
    source_kinds = sorted({t.source_kind for t in selected})
    typer.echo(
        f"[DRY-RUN] manifest={manifest_id} (sha256={manifest_sha256[:12]}) "
        f"profile={profile} {len(selected)} target(s) across {len(source_kinds)} source(s) "
        f"-> {out_dir} ({output_format}, cache={cache_dir}):"
    )
    for tgt in selected:
        lock_note = f" sha256={tgt.normalized_sha256[:12]}" if tgt.normalized_sha256 else ""
        typer.echo(
            f"  - [{tgt.source_kind}] {tgt.target_id} ({tgt.spdx_license}, tier={tgt.tier}{lock_note}): "
            f"{tgt.title} -> {tgt.url}"
        )
    if build_index:
        typer.echo("  [index] would build frozen LanceDB table at <out-dir>/index.lance (requires lancedb)")
    else:
        typer.echo("  [index] omitted (pass --build-index with optional lancedb extra to build LanceDB)")


def _echo_build_receipt(receipt: CorpusBuildReceipt) -> None:
    typer.echo(
        f"Built {receipt.output_format} corpus ({receipt.manifest_id}, profile={receipt.profile}) "
        f"in {receipt.out_dir}: {receipt.counts['documents']} docs, {receipt.counts['pages']} pages, "
        f"{receipt.counts['sections']} sections, {receipt.counts['chunks']} chunks "
        f"(cache hits={receipt.cache_hits}, misses={receipt.cache_misses}; "
        f"build_sha256={receipt.build_sha256[:12]})"
    )
    typer.echo(f"Receipt: {receipt.build_manifest_path}")
    if receipt.locked_manifest_path is not None:
        typer.echo(f"Locked manifest: {receipt.locked_manifest_path}")
    if receipt.lancedb_index.get("built"):
        typer.echo(f"LanceDB index: {receipt.lancedb_index['db_path']} (fts={receipt.lancedb_index['fts_index']})")
    else:
        typer.echo(f"LanceDB index: {receipt.lancedb_index.get('reason', 'omitted')}")


def _execute_build_corpus(
    *,
    profile: str,
    manifest: Path | None,
    source: str,
    out_dir: Path,
    cache_dir: Path,
    limit: int | None,
    output_format: str,
    dry_run: bool,
    lock_checksums: bool,
    build_index: bool,
    workers: int | None,
    fetch_bytes: FetchBytesFn | None,
    lancedb_module: Any | None,
) -> None:
    import os

    from pageground_core.schema import LicenseViolationError
    from pageground_core.sources import ChecksumMismatchError, build_corpus_from_manifest, load_corpus_manifest

    prof = _parse_profile(profile)
    fmt = _parse_format(output_format)
    src = _parse_source(source)
    resolved_workers = workers if workers is not None else (1 if prof == "smoke" else min(os.cpu_count() or 1, 6))

    try:
        loaded_manifest = load_corpus_manifest(manifest)
        selected = loaded_manifest.select(profile=prof, source=src, limit=limit)
    except (LicenseViolationError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if dry_run:
        _echo_dry_run_plan(
            loaded_manifest.manifest_id,
            loaded_manifest.sha256,
            prof,
            selected,
            out_dir=out_dir,
            cache_dir=cache_dir,
            output_format=fmt,
            build_index=build_index,
        )
        return

    try:
        receipt = build_corpus_from_manifest(
            manifest=loaded_manifest,
            profile=prof,
            source=src,
            limit=limit,
            out_dir=out_dir,
            cache_dir=cache_dir,
            output_format=fmt,
            build_index=build_index,
            lock_checksums=lock_checksums,
            max_workers=resolved_workers,
            fetch_bytes=fetch_bytes,
            lancedb_module=lancedb_module,
        )
    except (LicenseViolationError, ChecksumMismatchError, ImportError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _echo_build_receipt(receipt)


def list_tasks() -> None:
    """List all registered Inspect AI tasks in `pageground_bench`."""
    for suite in SUITES:
        typer.echo(f"pageground_bench/{suite}")


def validate_corpus(
    path: Path | None = typer.Option(
        None,
        "--path",
        help="Built corpus directory, `build_manifest.json`, `manifest.toml`, or JSON sample bundle to verify.",
    ),
) -> None:
    """Fail-closed SPDX open-license and SHA-256 checksum verification over a corpus bundle, build, or manifest."""
    from pageground_core.schema import LicenseViolationError
    from pageground_core.sources import ChecksumMismatchError

    try:
        _run_validate_corpus(path or default_bundle_path())
    except (LicenseViolationError, ChecksumMismatchError, ValueError, FileNotFoundError) as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def cmd_summary(
    log_path: Path = typer.Argument(..., help="Path to an Inspect AI `.eval` log file."),
    scorer: str | None = typer.Option(None, "--scorer", help="Explicit scorer key (defaults to first scorer)."),
    threshold: float = typer.Option(1.0, "--threshold", help="Minimum numeric score considered a pass."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON instead of Markdown."),
) -> None:
    """Summarize one Inspect `.eval` archive with Wilson CIs, Clopper-Pearson U95, pass^k, and latency/cost."""
    from pageground_bench.inspect_io import summarize_eval_log
    from pageground_bench.report import render_summary_markdown

    report = summarize_eval_log(log_path, scorer_name=scorer, pass_threshold=threshold)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        return
    typer.echo(render_summary_markdown(report))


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
    from pageground_bench.inspect_io import compare_eval_logs
    from pageground_bench.report import render_compare_markdown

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


def compute_pareto(
    points_json: Path = typer.Argument(..., help="JSON list of {label, cost_x, quality_y, stage} points."),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON instead of Markdown."),
) -> None:
    """Extract the 2D `(cost/latency ↓, quality ↑)` non-dominated Pareto frontier."""
    from pageground_bench.report import render_pareto_markdown
    from pageground_core.reliability import ParetoPoint, pareto_frontier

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


def publish_hf(
    namespace: str = typer.Option("adamtrnguyen", "--namespace", help="Target Hugging Face user or org."),
    apply: bool = typer.Option(False, "--apply", help="Create/upload repos on HF Hub (defaults to local dry-run)."),
    repo_root: Path | None = typer.Option(None, "--repo-root", help="Root of the pageground repository."),
    corpus_dir: Path | None = typer.Option(
        None, "--corpus-dir", help="Optional built Parquet corpus directory to verify and stage instead of smoke JSONL."
    ),
    tasks_path: Path | None = typer.Option(
        None, "--tasks-path", help="Optional task manifest JSON/JSONL to stage (dry-run only if human_verified=false)."
    ),
) -> None:
    """Validate licenses & cards, stage HF folders, and optionally push to Hugging Face Hub."""
    from pageground_bench.hf_publish import publish_hf_artifacts

    lines = publish_hf_artifacts(
        repo_root or Path.cwd(),
        namespace=namespace,
        apply=apply,
        corpus_dir=corpus_dir,
        tasks_path=tasks_path,
    )
    for line in lines:
        typer.echo(line)


def cmd_verify_scaffold(
    scaffold_path: Path = typer.Option(
        Path("data/scaffold/open_corpus_scaffold.json"),
        "--scaffold-path",
        help="Path to the candidate open-corpus scaffold JSON manifest.",
    ),
    corpus_dir: Path = typer.Option(
        Path("build/pageground-corpus"),
        "--corpus-dir",
        help="Built Parquet open-license corpus directory.",
    ),
    review_out: Path | None = typer.Option(
        Path("build/preview/suite_review.md"),
        "--review-out",
        help="Output path for the human-audit Markdown review sheet.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit machine-readable JSON summary."),
) -> None:
    """Verify every positive quote, oracle score, and negative hole in the open-corpus scaffold."""
    from pageground_bench.scaffold import render_suite_review_markdown, verify_scaffold

    report = verify_scaffold(scaffold_path, corpus_dir)
    if review_out is not None:
        review_out.parent.mkdir(parents=True, exist_ok=True)
        review_out.write_text(render_suite_review_markdown(report), encoding="utf-8")
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
    else:
        typer.echo(
            f"Scaffold ({report.status}, human_verified={report.human_verified}): "
            f"{report.total_tasks} tasks, quotes={report.quotes_verified}/{report.quotes_total}, "
            f"oracle={report.oracle_passed}/{report.total_tasks}, "
            f"holes={report.negative_holes_verified}/{report.negative_holes_total}, "
            f"decontam={report.holdout_decontam_sha256[:12]}"
        )
        if review_out is not None:
            typer.echo(f"Review sheet: {review_out}")
    if not report.ok:
        for err in report.errors:
            typer.echo(f"ERROR: {err}", err=True)
        raise typer.Exit(code=1)


def cmd_chart2_scaffold(
    corpus_dir: Path = typer.Option(
        Path("build/pageground-corpus"),
        "--corpus-dir",
        help="Built Parquet open-license corpus directory.",
    ),
    scaffold_path: Path = typer.Option(
        Path("data/scaffold/open_corpus_scaffold.json"),
        "--scaffold-path",
        help="Candidate open-corpus scaffold manifest.",
    ),
    out_dir: Path = typer.Option(
        Path("build/preview"),
        "--out-dir",
        help="Directory for gitignored local preview artifacts (`chart2_preview.{json,svg,md}`).",
    ),
    target_risk: float = typer.Option(0.20, "--target-risk", help="Mondrian SGR target upper-bound risk."),
    confidence: float = typer.Option(0.95, "--confidence", help="Clopper-Pearson confidence level."),
    as_json: bool = typer.Option(False, "--json", help="Emit summary JSON to stdout."),
) -> None:
    """Evaluate Chart 2 calibrated abstention arms locally over the open-license corpus scaffold."""
    from pageground_bench.chart2 import run_chart2_scaffold, write_chart2_preview

    report = run_chart2_scaffold(corpus_dir, scaffold_path, target_risk=target_risk, confidence=confidence)
    json_p, svg_p, md_p = write_chart2_preview(report, out_dir)
    if as_json:
        typer.echo(json.dumps(report.to_dict(), indent=2))
        return
    typer.echo(
        f"Chart 2 scaffold ({report.status}, human_verified={report.human_verified}): "
        f"n={report.n_total} ({report.n_present} present / {report.n_absent} holes)"
    )
    for arm in report.cv_arms:
        c = arm.calibration
        u95 = f"{arm.accepted_risk_u95:.4f}" if arm.accepted_risk_u95 is not None else "n/a"
        typer.echo(
            f"  - {arm.arm_name:22s} AUROC={c.auroc:.4f} FPR@95={c.fpr_at_95_tpr:.4f} "
            f"R@5={c.recall_at_5_fpr:.4f} ECE={c.ece:.4f} Brier={c.brier:.4f} U95={u95}"
        )
    typer.echo(f"Previews: {json_p}, {svg_p}, {md_p}")


def create_app(
    *,
    fetch_bytes: FetchBytesFn | None = None,
    lancedb_module: Any | None = None,
) -> typer.Typer:
    """Create the `pageground-bench` Typer CLI with optional injectable fetcher/LanceDB for offline tests."""
    cli = typer.Typer(
        help="PageGround benchmark, reproducible corpus builder, Inspect `.eval` reliability, and HF staging CLI."
    )
    cli.command("list")(list_tasks)
    cli.command("validate-corpus")(validate_corpus)
    cli.command("summary")(cmd_summary)
    cli.command("compare")(cmd_compare)
    cli.command("pareto")(compute_pareto)
    cli.command("publish-hf")(publish_hf)
    cli.command("verify-scaffold")(cmd_verify_scaffold)
    cli.command("chart2-scaffold")(cmd_chart2_scaffold)

    @cli.command("build-corpus")
    def build_corpus(
        profile: str = typer.Option("full", "--profile", help="Target profile: smoke (fast subset) or full."),
        manifest: Path | None = typer.Option(
            None,
            "--manifest",
            help="Path to a pinned TOML corpus manifest (defaults to bundled `manifest.toml`).",
        ),
        source: str = typer.Option(
            "all",
            "--source",
            help="Open-license source filter: openstax, arxiv, docs, or all.",
        ),
        out_dir: Path = typer.Option(
            Path("build/pageground-corpus"),
            "--out-dir",
            help="Output directory for corpus tables and `build_manifest.json`.",
        ),
        cache_dir: Path = typer.Option(
            Path(".cache/pageground-corpus"),
            "--cache-dir",
            help="Local download cache directory with SHA-256 verification.",
        ),
        limit: int | None = typer.Option(
            None,
            "--limit",
            min=1,
            help="Optional maximum number of documents per source (defaults to all targets in profile).",
        ),
        output_format: str = typer.Option("parquet", "--format", help="Export format: parquet or jsonl."),
        dry_run: bool = typer.Option(
            True,
            "--dry-run/--no-dry-run",
            help="Print planned open-license targets without hitting the network (default: dry-run).",
        ),
        lock_checksums: bool = typer.Option(
            False,
            "--lock-checksums",
            help="Emit `<out-dir>/corpus_manifest.lock.toml` with verified SHA-256 checksums for fetched targets.",
        ),
        build_index: bool = typer.Option(
            False,
            "--build-index",
            help="Build an optional frozen LanceDB table at `<out-dir>/index.lance` (requires `lancedb` extra).",
        ),
        workers: int | None = typer.Option(
            None,
            "--workers",
            min=1,
            help="Optional worker process count for PDF/HTML extraction (defaults to auto for full, 1 for smoke).",
        ),
    ) -> None:
        """Build a reproducible open-license `pageground-corpus` bundle (dry-run by default)."""
        _execute_build_corpus(
            profile=profile,
            manifest=manifest,
            source=source,
            out_dir=out_dir,
            cache_dir=cache_dir,
            limit=limit,
            output_format=output_format,
            dry_run=dry_run,
            lock_checksums=lock_checksums,
            build_index=build_index,
            workers=workers,
            fetch_bytes=fetch_bytes,
            lancedb_module=lancedb_module,
        )

    return cli


app = create_app()


def main() -> None:
    app()
