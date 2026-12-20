"""Safe, idempotent Hugging Face Hub staging & publishing (dry-run by default)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pageground_core.corpus import chunk_page, verify_built_corpus
from pageground_core.schema import CorpusBundle, load_sample_bundle, load_tasks_file, validate_open_license

RepoType = Literal["dataset", "space", "model"]

_SPACE_COPY_FILES: tuple[tuple[str, str], ...] = (
    ("docs/site/index.html", "index.html"),
    ("docker/Dockerfile.env", "Dockerfile"),
    ("pyproject.toml", "pyproject.toml"),
    ("uv.lock", "uv.lock"),
    ("data/sample/mini_corpus.json", "data/sample/mini_corpus.json"),
)
_SPACE_COPY_DIRS: tuple[str, ...] = (
    "packages/pageground-core",
    "packages/pageground-bench",
    "packages/pageground-env",
)


@dataclass(frozen=True)
class HfPublishTarget:
    """One public Hugging Face Hub repository staged from local files."""

    repo_id: str
    repo_type: RepoType
    card_path: Path
    kind: Literal["corpus", "bench", "openenv"]
    space_sdk: str | None = None


def plan_hf_targets(repo_root: Path, *, namespace: str) -> tuple[HfPublishTarget, ...]:
    """Build the deterministic HF Hub target plan for `pageground` artifacts."""
    ns = namespace.strip()
    if not ns:
        raise ValueError("Hugging Face namespace must be non-empty")
    return (
        HfPublishTarget(
            repo_id=f"{ns}/pageground-corpus",
            repo_type="dataset",
            card_path=repo_root / "hf" / "corpus" / "README.md",
            kind="corpus",
        ),
        HfPublishTarget(
            repo_id=f"{ns}/pageground-bench",
            repo_type="dataset",
            card_path=repo_root / "hf" / "bench" / "README.md",
            kind="bench",
        ),
        HfPublishTarget(
            repo_id=f"{ns}/pageground-openenv",
            repo_type="space",
            card_path=repo_root / "hf" / "openenv" / "README.md",
            kind="openenv",
            space_sdk="static",
        ),
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _stage_corpus_data(bundle: CorpusBundle, dest: Path) -> int:
    docs_by_id = {d.document_id: d for d in bundle.documents}
    doc_rows = [asdict(d) for d in bundle.documents]
    page_rows = [asdict(p) for p in bundle.pages]
    chunk_rows: list[dict[str, object]] = []
    for p in bundle.pages:
        corpus = docs_by_id[p.document_id].corpus if p.document_id in docs_by_id else "docs"
        chunk_rows.extend(asdict(ch) for ch in chunk_page(p, corpus=corpus))

    _write_jsonl(dest / "data" / "documents.jsonl", doc_rows)
    _write_jsonl(dest / "data" / "pages.jsonl", page_rows)
    _write_jsonl(dest / "data" / "chunks.jsonl", chunk_rows)
    return 3


def _stage_corpus_parquet(corpus_dir: Path, dest: Path) -> int:
    report = verify_built_corpus(corpus_dir)
    data_dir = dest / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for filename in report.verified_files:
        shutil.copy2(corpus_dir / filename, data_dir / filename)
        copied += 1
    for manifest_name in ("manifest.json", "build_manifest.json", "corpus_manifest.lock.toml"):
        src = corpus_dir / manifest_name
        if src.is_file():
            shutil.copy2(src, dest / manifest_name)
            copied += 1
    return copied


def _stage_bench_data(bundle: CorpusBundle, dest: Path) -> int:
    task_rows = [
        {
            "task_id": t.task_id,
            "suite": t.suite,
            "split": t.split,
            "prompt": t.prompt,
            "expected_json": json.dumps(dict(t.expected), ensure_ascii=False, sort_keys=True),
        }
        for t in bundle.tasks
    ]
    _write_jsonl(dest / "data" / "dev.jsonl", task_rows)
    return 1


def _stage_bench_tasks_file(tasks_path: Path, dest: Path, *, apply: bool) -> int:
    tasks = load_tasks_file(tasks_path)
    unverified = [
        t.task_id
        for t in tasks
        if t.metadata.get("human_verified") is False or t.metadata.get("status") == "draft_scaffold"
    ]
    if unverified and apply:
        raise ValueError(
            f"refusing to upload {len(unverified)} unverified draft_scaffold task(s) from {tasks_path} "
            "(human_verified=false); audit and promote splits before --apply"
        )
    by_split: dict[str, list[dict[str, object]]] = {}
    for t in tasks:
        split_name = "scaffold_draft" if unverified else t.split
        by_split.setdefault(split_name, []).append(
            {
                "task_id": t.task_id,
                "suite": t.suite,
                "split": t.split,
                "prompt": t.prompt,
                "expected_json": json.dumps(dict(t.expected), ensure_ascii=False, sort_keys=True),
                "human_verified": bool(t.metadata.get("human_verified", True)),
                "status": str(t.metadata.get("status", "frozen")),
            }
        )
    for split_name, rows in sorted(by_split.items()):
        _write_jsonl(dest / "data" / f"{split_name}.jsonl", rows)
    return len(by_split)


def _ignore_build_junk(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in {"__pycache__", ".pytest_cache", ".ruff_cache"} or n.endswith(".pyc")}


def _stage_openenv_space(repo_root: Path, dest: Path) -> int:
    copied = 0
    for rel_src, rel_dst in _SPACE_COPY_FILES:
        src = repo_root / rel_src
        if not src.is_file():
            raise FileNotFoundError(f"missing Space build input: {src}")
        out = dest / rel_dst
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        copied += 1
    for rel_dir in _SPACE_COPY_DIRS:
        src_dir = repo_root / rel_dir
        if not src_dir.is_dir():
            raise FileNotFoundError(f"missing Space package directory: {src_dir}")
        shutil.copytree(src_dir, dest / rel_dir, ignore=_ignore_build_junk, dirs_exist_ok=True)
        copied += 1
    return copied


def stage_target_dir(
    repo_root: Path,
    bundle: CorpusBundle,
    target: HfPublishTarget,
    staging_root: Path,
    *,
    corpus_dir: Path | None = None,
    tasks_path: Path | None = None,
    apply: bool = False,
) -> tuple[Path, int]:
    """Build a self-contained staging folder for TARGET and return `(dest, item_count)`."""
    if not target.card_path.is_file():
        raise FileNotFoundError(f"missing HF card for {target.repo_id}: {target.card_path}")
    dest = staging_root / target.repo_id.replace("/", "__")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target.card_path, dest / "README.md")

    if target.kind == "corpus":
        extra = _stage_corpus_parquet(corpus_dir, dest) if corpus_dir is not None else _stage_corpus_data(bundle, dest)
    elif target.kind == "bench":
        extra = (
            _stage_bench_tasks_file(tasks_path, dest, apply=apply)
            if tasks_path is not None
            else _stage_bench_data(bundle, dest)
        )
    else:
        extra = _stage_openenv_space(repo_root, dest)
    return dest, 1 + extra


def publish_hf_artifacts(
    repo_root: Path,
    *,
    namespace: str,
    apply: bool = False,
    staging_root: Path | None = None,
    corpus_dir: Path | None = None,
    tasks_path: Path | None = None,
) -> list[str]:
    """Validate SPDX licenses & cards, stage self-contained HF folders, and optionally push."""
    bundle = load_sample_bundle(repo_root / "data" / "sample" / "mini_corpus.json")
    for doc in bundle.documents:
        validate_open_license(doc.license, document_id=doc.document_id)

    targets = plan_hf_targets(repo_root, namespace=namespace)
    stage_dir = staging_root or (repo_root / "hf_staging")
    staged = [
        stage_target_dir(
            repo_root,
            bundle,
            t,
            stage_dir,
            corpus_dir=corpus_dir,
            tasks_path=tasks_path,
            apply=apply,
        )
        for t in targets
    ]

    if not apply:
        return [
            f"[DRY-RUN] ready {t.repo_type}:{t.repo_id} ({count} staged items)"
            for t, (_dir, count) in zip(targets, staged, strict=True)
        ]

    from huggingface_hub import HfApi  # lazy import so dry-runs stay fast & offline

    api = HfApi()
    results: list[str] = []
    for target, (local_dir, _count) in zip(targets, staged, strict=True):
        api.create_repo(
            repo_id=target.repo_id,
            repo_type=target.repo_type,
            space_sdk=target.space_sdk,
            exist_ok=True,
        )
        api.upload_folder(
            repo_id=target.repo_id,
            repo_type=target.repo_type,
            folder_path=str(local_dir),
            commit_message=f"Publish v0.1.0-alpha scaffold for {target.repo_id}",
        )
        results.append(f"[UPLOADED] {target.repo_type}:{target.repo_id}")
    return results
