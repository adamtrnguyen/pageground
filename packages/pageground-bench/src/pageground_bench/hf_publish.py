"""Safe, idempotent Hugging Face Hub staging & publishing (`--dry-run` default)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pageground_core.schema import load_sample_bundle, validate_open_license

RepoType = Literal["dataset", "space", "model"]


@dataclass(frozen=True)
class HfPublishTarget:
    """One public Hugging Face Hub repository staged from local files."""

    repo_id: str
    repo_type: RepoType
    card_path: Path
    extra_files: tuple[tuple[Path, str], ...] = ()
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
            extra_files=((repo_root / "data" / "sample" / "mini_corpus.json", "sample/mini_corpus.json"),),
        ),
        HfPublishTarget(
            repo_id=f"{ns}/pageground-bench",
            repo_type="dataset",
            card_path=repo_root / "hf" / "bench" / "README.md",
        ),
        HfPublishTarget(
            repo_id=f"{ns}/pageground-openenv",
            repo_type="space",
            card_path=repo_root / "hf" / "openenv" / "README.md",
            extra_files=((repo_root / "docker" / "Dockerfile.env", "Dockerfile"),),
            space_sdk="docker",
        ),
    )


def validate_publish_targets(repo_root: Path, targets: tuple[HfPublishTarget, ...]) -> list[str]:
    """Verify every card, extra file, and corpus license gate passes before touching the network."""
    bundle = load_sample_bundle(repo_root / "data" / "sample" / "mini_corpus.json")
    for doc in bundle.documents:
        validate_open_license(doc.license, document_id=doc.document_id)

    summary: list[str] = []
    for target in targets:
        if not target.card_path.is_file():
            raise FileNotFoundError(f"missing HF card for {target.repo_id}: {target.card_path}")
        for src, _dst in target.extra_files:
            if not src.is_file():
                raise FileNotFoundError(f"missing staged artifact for {target.repo_id}: {src}")
        summary.append(f"{target.repo_type}:{target.repo_id} ({1 + len(target.extra_files)} files)")
    return summary


def stage_target_dir(target: HfPublishTarget, staging_root: Path) -> Path:
    dest = staging_root / target.repo_id.replace("/", "__")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target.card_path, dest / "README.md")
    for src, rel_dst in target.extra_files:
        out_file = dest / rel_dst
        out_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out_file)
    return dest


def publish_hf_artifacts(
    repo_root: Path,
    *,
    namespace: str,
    apply: bool = False,
    staging_root: Path | None = None,
) -> list[str]:
    """Validate and optionally push PageGround repositories to Hugging Face Hub."""
    targets = plan_hf_targets(repo_root, namespace=namespace)
    checked = validate_publish_targets(repo_root, targets)
    stage_dir = staging_root or (repo_root / "hf_staging")

    staged_paths = [stage_target_dir(t, stage_dir) for t in targets]
    if not apply:
        return [f"[DRY-RUN] ready {line}" for line in checked]

    from huggingface_hub import HfApi  # lazy import so dry-runs stay fast & offline

    api = HfApi()
    results: list[str] = []
    for target, local_dir in zip(targets, staged_paths, strict=True):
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
            commit_message=f"Sync {target.repo_id} from pageground",
        )
        results.append(f"[UPLOADED] {target.repo_type}:{target.repo_id}")
    return results
