"""Lightweight path helpers shared by `pageground_bench.cli` and `pageground_bench.tasks`."""

from __future__ import annotations

import os
from pathlib import Path


def default_bundle_path() -> Path:
    """Resolve the default sample corpus bundle JSON path without importing Inspect AI."""
    env_path = os.environ.get("PAGEGROUND_DATA_PATH")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "data" / "sample" / "mini_corpus.json"
