"""Tests for SPDX open-license gating, holdout decontamination, Inspect AI registry, and HF dry-run."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pageground_bench import _registry
from pageground_bench.cli import app
from pageground_bench.hf_publish import publish_hf_artifacts
from pageground_core.corpus import (
    CorpusSource,
    assert_no_holdout_leakage,
    build_decontam_manifest,
    export_corpus_bundle,
)
from pageground_core.schema import (
    BenchTask,
    DocumentRecord,
    LicenseViolationError,
    PageRecord,
    SectionRecord,
    validate_open_license,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeSource(CorpusSource):
    @property
    def source_name(self) -> str:
        return "fake-cc-by"

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        doc = DocumentRecord(
            document_id="cc-doc-1",
            corpus="books",
            title="Open Stats Textbook",
            license="CC-BY-4.0",
            source_url="https://example.org/stats",
        )
        pages = [PageRecord("cc-doc-1", 1, "Posterior predictive checks compare realized and replicated data.")]
        yield doc, pages, []


def test_open_license_gate_fails_closed() -> None:
    assert validate_open_license("CC-BY-4.0") == "CC-BY-4.0"
    with pytest.raises(LicenseViolationError):
        DocumentRecord(
            document_id="pirated-book",
            corpus="books",
            title="Proprietary Textbook",
            license="All-Rights-Reserved",
            source_url="https://example.org/nope",
        )


def test_holdout_decontamination_and_corpus_export(tmp_path: Path) -> None:
    tasks = [
        BenchTask("h1", "abstention", "holdout", "Exact Holdout Prompt?", {"absent": True}),
        BenchTask("d1", "abstention", "dev", "Dev Prompt", {"absent": True}),
    ]
    manifest = build_decontam_manifest(tasks)
    assert_no_holdout_leakage(["Brand new training prompt"], manifest)
    with pytest.raises(ValueError, match="decontamination"):
        assert_no_holdout_leakage(["  exact   holdout prompt? "], manifest)

    counts = export_corpus_bundle([_FakeSource()], tmp_path)
    assert counts["documents"] == 1
    assert counts["pages"] == 1
    assert counts["chunks"] == 1


def test_inspect_registry_and_cli_and_hf_dry_run(tmp_path: Path) -> None:
    for task_fn in (
        _registry.abstention,
        _registry.coverage,
        _registry.factcheck,
        _registry.section,
        _registry.syntopical,
    ):
        built = task_fn()
        assert len(built.dataset) >= 1

    runner = CliRunner()
    res_list = runner.invoke(app, ["list"])
    assert res_list.exit_code == 0
    assert "pageground_bench/syntopical" in res_list.stdout

    res_val = runner.invoke(app, ["validate-corpus"])
    assert res_val.exit_code == 0
    assert "open-license docs" in res_val.stdout

    pts_file = tmp_path / "pts.json"
    pts_file.write_text(
        json.dumps(
            [
                {"label": "small", "cost_x": 0.5, "quality_y": 0.6},
                {"label": "dominated", "cost_x": 1.0, "quality_y": 0.5},
                {"label": "frontier", "cost_x": 10.0, "quality_y": 0.9},
            ]
        ),
        encoding="utf-8",
    )
    res_pareto = runner.invoke(app, ["pareto", str(pts_file), "--json"])
    assert res_pareto.exit_code == 0
    front = json.loads(res_pareto.stdout)
    assert [row["label"] for row in front] == ["small", "frontier"]

    dry_lines = publish_hf_artifacts(REPO_ROOT, namespace="adamtrnguyen", apply=False, staging_root=tmp_path / "stage")
    assert len(dry_lines) == 3
    assert all(line.startswith("[DRY-RUN] ready ") for line in dry_lines)
    assert (tmp_path / "stage" / "adamtrnguyen__pageground-corpus" / "data" / "pages.jsonl").is_file()
    assert (tmp_path / "stage" / "adamtrnguyen__pageground-bench" / "data" / "dev.jsonl").is_file()
    assert (tmp_path / "stage" / "adamtrnguyen__pageground-openenv" / "index.html").is_file()
    assert (tmp_path / "stage" / "adamtrnguyen__pageground-openenv" / "Dockerfile").is_file()
    assert (tmp_path / "stage" / "adamtrnguyen__pageground-openenv" / "uv.lock").is_file()
    space_readme = (tmp_path / "stage" / "adamtrnguyen__pageground-openenv" / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in space_readme
