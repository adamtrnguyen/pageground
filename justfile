# Quality assurance, testing, corpus build, and serving tooling for pageground.

set shell := ["bash", "-euo", "pipefail", "-c"]

default: qa

# Worktree-safe uv invocation: borrow main repo's .venv when running inside a git worktree
# without its own .venv, putting the worktree's workspace package sources first on PYTHONPATH.
_repo_root := shell('d=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true); if [ -n "$d" ]; then dirname "$d"; else pwd; fi')
_in_worktree_venv := if path_exists(".venv/bin/python") == "true" { "false" } else if path_exists(_repo_root + "/.venv/bin/python") == "true" { "true" } else { "false" }
venv_dir := if _in_worktree_venv == "true" { _repo_root + "/.venv" } else { ".venv" }
_src_paths := justfile_directory() + "/packages/pageground-core/src:" + justfile_directory() + "/packages/pageground-bench/src:" + justfile_directory() + "/packages/pageground-env/src:" + justfile_directory() + "/packages/pageground-serve/src"
uv_run := if _in_worktree_venv == "true" { "UV_PROJECT_ENVIRONMENT=" + venv_dir + " PYTHONPATH=" + _src_paths + ":${PYTHONPATH:-} uv run --no-sync" } else if path_exists(".venv/bin/python") == "true" { "uv run --no-sync" } else { "uv run" }

# --- QA (quality assurance) -------------------------------------------------------

# Every offline QA gate runs concurrently and every failure is named in deterministic order.
[group('quality assurance')]
[doc("QA: run every offline gate concurrently and replay output in deterministic order")]
qa:
    #!/usr/bin/env bash
    set -uo pipefail
    names=(lint fmt-check types layers complexity deps dead spell secrets test)
    logs=$(mktemp -d "${TMPDIR:-/tmp}/pageground-qa.XXXXXX")
    trap 'rm -rf "$logs"' EXIT
    echo "== qa: ${#names[@]} checks, concurrent (${names[*]}); output replayed in that order =="
    pids=()
    for name in "${names[@]}"; do
        just "$name" >"$logs/$name.out" 2>&1 &
        pids+=("$!")
    done
    failed=""
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || failed="$failed ${names[$i]}"
    done
    for name in "${names[@]}"; do
        cat "$logs/$name.out"
        echo ""
    done
    if [ -n "$failed" ]; then
        echo "QA FAILED:$failed"
        exit 1
    fi
    echo "QA passed: ${names[*]}."

[group('quality assurance')]
[doc("Supply-chain CVE audit of production Python dependencies (online, standalone from offline qa)")]
qa-sec *args:
    @echo "== uv audit (prod) =="
    uv audit --locked --no-dev {{args}}

[group('quality assurance')]
[doc("Branch + statement coverage over all workspace packages (enforces pyproject.toml fail_under)")]
coverage *args:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "== pytest --cov =="
    cov_file=$(mktemp "${TMPDIR:-/tmp}/pageground-cov.XXXXXX")
    trap 'rm -f "$cov_file"' EXIT
    COVERAGE_FILE="$cov_file" {{uv_run}} pytest -q --tb=short --cov --cov-report=term-missing:skip-covered tests {{args}}

[group('quality assurance')]
[doc("ruff lint check over packages/ and tests/")]
lint:
    @echo "== ruff check =="
    {{uv_run}} ruff check packages tests

[group('quality assurance')]
[doc("ruff format --check over packages/ and tests/ (fix with `just fmt`)")]
fmt-check:
    @echo "== ruff format --check =="
    {{uv_run}} ruff format --check packages tests

[group('quality assurance')]
[doc("Format packages/ and tests/ in place with ruff")]
fmt:
    {{uv_run}} ruff format packages tests

[group('quality assurance')]
[doc("Apply ruff auto-fixes and formatting in place")]
fix:
    {{uv_run}} ruff check --fix packages tests
    {{uv_run}} ruff format packages tests

[group('quality assurance')]
[doc("ty strict type check over packages/ and tests/")]
types:
    @echo "== ty check =="
    {{uv_run}} ty check packages tests --python {{venv_dir}}

[group('quality assurance')]
[doc("import-linter architecture, purity, and single-HTTP-door contracts")]
layers:
    @echo "== import-linter =="
    {{uv_run}} lint-imports .importlinter

[group('quality assurance')]
[doc("complexipy cognitive complexity ceiling (<= 15) over packages/")]
complexity:
    @echo "== complexipy =="
    {{uv_run}} complexipy packages --max-complexity-allowed 15 --failed

[group('quality assurance')]
[doc("deptry dependency hygiene (DEP001-DEP004) across all 4 workspace packages")]
deps:
    @echo "== deptry =="
    {{uv_run}} deptry packages/pageground-core/src --config packages/pageground-core/pyproject.toml
    {{uv_run}} deptry packages/pageground-bench/src --config packages/pageground-bench/pyproject.toml
    {{uv_run}} deptry packages/pageground-env/src --config packages/pageground-env/pyproject.toml
    {{uv_run}} deptry packages/pageground-serve/src --config packages/pageground-serve/pyproject.toml

[group('quality assurance')]
[doc("vulture dead-code scan over packages/ and tests/")]
dead:
    @echo "== vulture =="
    {{uv_run}} vulture && echo "no dead Python"

[group('quality assurance')]
[doc("codespell typo check over packages/, tests/, hf/, docker/, and README.md")]
spell:
    @echo "== codespell =="
    {{uv_run}} codespell packages tests hf docker README.md

[group('quality assurance')]
[doc("gitleaks offline secret scan over the working tree (.gitleaks.toml)")]
secrets:
    @echo "== gitleaks =="
    gitleaks dir --no-banner --config .gitleaks.toml .

[group('quality assurance')]
[doc("Install prek git hooks (pre-commit and pre-push)")]
hooks-install:
    prek install -f

[group('test')]
[doc("Offline pytest suite (socket-blocked, random order, short tracebacks)")]
test *args:
    @echo "== pytest =="
    {{uv_run}} pytest -q --tb=short {{args}}

[group('test')]
[doc("Swarm-safe fast check: ruff + ty + targeted pytest with --no-sync")]
check-fast *tests:
    @echo "== check-fast =="
    {{uv_run}} ruff check packages tests
    {{uv_run}} ty check packages tests --python {{venv_dir}}
    @if [ -n "{{tests}}" ]; then \
        {{uv_run}} pytest -q --tb=short {{tests}}; \
    else \
        {{uv_run}} pytest -q --tb=short tests; \
    fi

# --- operations -------------------------------------------------------------------

[group('ops')]
[doc("Verify Inspect AI entrypoints resolve cleanly")]
check-inspect:
    {{uv_run}} pageground-bench list

[group('ops')]
[doc("Rebuild the full pinned open-license corpus (cached downloads + deterministic Parquet + build_manifest.json)")]
build-corpus out_dir="build/pageground-corpus" cache_dir=".cache/pageground-corpus":
    {{uv_run}} pageground-bench build-corpus --profile full --out-dir {{out_dir}} --cache-dir {{cache_dir}} --no-dry-run

[group('ops')]
[doc("Fast 4-document smoke corpus rebuild across OpenStax, arXiv CC-BY, and pinned docs/RFCs")]
build-corpus-smoke out_dir="build/pageground-corpus-smoke" cache_dir=".cache/pageground-corpus":
    {{uv_run}} pageground-bench build-corpus --profile smoke --out-dir {{out_dir}} --cache-dir {{cache_dir}} --no-dry-run

[group('ops')]
[doc("Dry-run Hugging Face Hub publishing (never uploads without --apply)")]
hf-dry-run namespace="adamtrnguyen":
    {{uv_run}} pageground-bench publish-hf --namespace {{namespace}}

[group('ops')]
[doc("Build OpenEnv container locally (requires running Docker/OrbStack daemon)")]
docker-build tag="pageground-env:dev":
    docker build -f docker/Dockerfile.env -t {{tag}} .

[group('ops')]
[doc("Serve OpenEnv locally on Hugging Face Space default port 7860")]
serve-env port="7860":
    {{uv_run}} pageground-env serve --host 127.0.0.1 --port {{port}}
