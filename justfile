set shell := ["bash", "-euo", "pipefail", "-c"]

default:
    @just --list

# Run the full local QA gate (lint, format, types, architecture layers, spelling, tests)
qa:
    uv run --no-sync ruff check packages tests
    uv run --no-sync ruff format --check packages tests
    uv run --no-sync ty check packages tests
    uv run --no-sync lint-imports
    uv run --no-sync codespell packages tests hf docker README.md
    uv run --no-sync pytest

# Apply auto-fixes and formatting
fix:
    uv run --no-sync ruff check --fix packages tests
    uv run --no-sync ruff format packages tests

# Verify Inspect AI entrypoints resolve cleanly
check-inspect:
    uv run --no-sync pageground-bench list

# Rebuild the full pinned open-license corpus (cached downloads + deterministic Parquet + build_manifest.json)
build-corpus out_dir="build/pageground-corpus" cache_dir=".cache/pageground-corpus":
    uv run --no-sync pageground-bench build-corpus --profile full --out-dir {{out_dir}} --cache-dir {{cache_dir}} --no-dry-run

# Fast 4-document smoke corpus rebuild across OpenStax, arXiv CC-BY, and pinned docs/RFCs
build-corpus-smoke out_dir="build/pageground-corpus-smoke" cache_dir=".cache/pageground-corpus":
    uv run --no-sync pageground-bench build-corpus --profile smoke --out-dir {{out_dir}} --cache-dir {{cache_dir}} --no-dry-run

# Dry-run Hugging Face Hub publishing (never uploads without --apply)
hf-dry-run namespace="adamtrnguyen":
    uv run --no-sync pageground-bench publish-hf --namespace {{namespace}}

# Build OpenEnv container locally (requires running Docker/OrbStack daemon)
docker-build tag="pageground-env:dev":
    docker build -f docker/Dockerfile.env -t {{tag}} .

# Serve OpenEnv locally on Hugging Face Space default port 7860
serve-env port="7860":
    uv run --no-sync pageground-env serve --host 127.0.0.1 --port {{port}}
