# PageGround

**Page-grounded agentic RAG benchmarks, deterministic provenance verifiers, tiered write-through OpenEnv RL environments, and small-model → frontier Pareto curves.**

Most open agentic RAG benchmarks (`Search-R1`, `HotpotQA`, Wikipedia chunk-QA) return flat text snippets and score short string overlap. Real long-document research agents (`Opus`, `Sonnet`, `Gemini Neon`) operate very differently: they issue hybrid searches, inspect tables of contents, read full pages or section anchors, abstain on near-domain corpus holes, and ground every claim in an exact verified quote and page coordinate.

`PageGround` isolates and measures **what actually closes the gap between small open-weight models (`1.7B–20B`) and frontier models on provenance-located agentic RAG** across four axes:

1. **Two-phase Search → Deep-Read Verification (`pageground-bench`):** 5 Inspect AI `@task` suites (`abstention`, `coverage`, `factcheck`, `section`, `syntopical`) over 100% open-license long documents (`OpenStax` CC-BY textbooks, `arXiv` CC-BY papers, pinned technical docs/RFCs) with deterministic `(document_id, pdf_page)` quote-shingle verification.
2. **Tiered Write-Through Memory RL (`pageground-env` / `TierSearch-RL`):** Containerized `OpenEnv` (`reset`/`step`/`state`, FastAPI + Docker/HF Space) modeling `T0 local index ($0)` → `T1 shared write-through web cache ($0)` → `T2 free noisy web ($0)` → `T3 paid clean web ($$ → upgrades T1)` with decoupled `GDPO` reward channels (`format`, `provenance`, `task`, `cost`) for `verl` TITO / `TRL`.
3. **Statistical, Calibration & Pairwise Rigor (`pageground_core.{reliability,pairwise}`):** Wilson 95% CIs, exact Clopper–Pearson `U95` safety bounds, `pass@1` vs `pass^k`, exact McNemar + mid-$p$, deterministic bootstrap CIs & paired deltas, `AUROC`/`ECE`/`Brier`/`FPR@95%TPR`, Mondrian SGR bounds, position-swapped debiased pairwise judging, and 2D Pareto frontier extraction.
4. **Real Serving-Adjusted Pareto Curves:** Capability plotted against real serving cost (`$/1k` queries) and `p95` latency (`vLLM` BF16 vs. FP8 + warm APC), not raw parameter counts.

See [docs/ROADMAP.md](docs/ROADMAP.md) for the full 12-month 9-layer engineering plan, target Pareto frontiers, and extended research tracks.

---

## Channels & Artifacts

| Channel | Artifact | Purpose |
|---|---|---|
| **GitHub** | `github.com/adamtrnguyen/pageground` | Source code, Inspect AI tasks, OpenEnv server, CI, and Pareto site |
| **Hugging Face Datasets** | `<ns>/pageground-corpus` | Open-license `documents` / `pages` / `sections` / `chunks` Parquet + prebuilt LanceDB snapshot |
| **Hugging Face Datasets** | `<ns>/pageground-bench` | Frozen `dev` / `holdout` provenance tasks + SHA-256 decontamination manifest |
| **Hugging Face Space** | `<ns>/pageground-openenv` | Live Docker OpenEnv server (`:7860`) for zero-API-cost RLVR rollouts |
| **Hugging Face Models** | `<ns>/pageground-{1.7B,4B,9B,12B,20B}` | Controlled progression checkpoints (`Base` → `N-directive` → `SFT` → `RLVR-GDPO` → `FoldGRPO`) |
| **Docker / GHCR** | `ghcr.io/adamtrnguyen/pageground-env` | Portable `linux/amd64` + `linux/arm64` OpenEnv container (Docker, Apptainer, HF Spaces) |

---

## Workspace Layout

```text
packages/
├── pageground-core/    # Schemas, SPDX license gate, provenance verifiers, reliability stats & pairwise judge
├── pageground-bench/   # Native Inspect AI @task pack + CLI (summary, compare, pareto, validate-corpus, publish-hf)
└── pageground-env/     # OpenEnv FastAPI server, tiered write-through cache, verl/TRL GDPO bridge
docker/                 # Multi-stage OpenEnv Dockerfile (:7860) + compose
docs/                   # 12-month engineering roadmap (ROADMAP.md) & Pareto site
hf/                     # Hugging Face Dataset Cards, Space Card, and Model Card template
```

## Quickstart

```bash
# Install workspace in editable mode
uv sync

# Run full QA suite (ruff, format, ty, import-linter, codespell, pytest)
just qa

# List registered Inspect AI tasks
uv run pageground-bench list

# Run an offline smoke eval over the bundled CC-BY mini-corpus
uv run inspect eval pageground_bench/factcheck --model mockllm/model

# Summarize one Inspect .eval log or compare baseline vs. candidate logs
uv run pageground-bench summary ./logs/run.eval
uv run pageground-bench compare ./logs/baseline.eval ./logs/candidate.eval

# Start the OpenEnv server locally (port 7860)
uv run pageground-env serve --port 7860

# Dry-run Hugging Face artifact staging (never uploads without --apply)
uv run pageground-bench publish-hf --namespace adamtrnguyen
```

## Reproduce the Corpus in One Command

All open-license ingestion targets (OpenStax CC-BY textbooks, version-pinned arXiv CC-BY ML/systems papers, and immutable technical docs / IETF RFCs) are pinned in [`packages/pageground-core/src/pageground_core/sources/manifest.toml`](packages/pageground-core/src/pageground_core/sources/manifest.toml). Downloads are cached locally under `.cache/pageground-corpus` with fail-closed SHA-256 verification whenever a target pins `sha256`, and Parquet tables (`documents.parquet`, `pages.parquet`, `sections.parquet`, `chunks.parquet`) are deterministically sorted and hashed into `build_manifest.json`.

```bash
# 1. Install ingestion dependencies and rebuild the full 14-document open corpus
uv sync --extra ingest && just build-corpus

# 2. Or run a fast 4-document smoke build across all 3 open-license sources
uv run pageground-bench build-corpus --profile smoke --no-dry-run
# (equivalent shortcut: `just build-corpus-smoke`)

# 3. Preview planned targets without hitting the network (dry-run is the default)
uv run pageground-bench build-corpus --profile full --dry-run

# 4. Optional: emit a checksum-locked manifest + build a frozen LanceDB FTS index
uv sync --extra ingest --extra lancedb
uv run pageground-bench build-corpus --profile smoke --no-dry-run --lock-checksums --build-index

# 5. Verify every exported artifact's SHA-256 digest and fail-closed SPDX license compliance
uv run pageground-bench validate-corpus --path build/pageground-corpus
```

## License & Provenance Guarantee

Code is Apache-2.0. Every corpus document ingested into `pageground-corpus` is checked by a **fail-closed SPDX allowlist gate** (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `MIT`, `Apache-2.0`, `BSD-*`, `IETF-RFC`, `Public-Domain`) — copyrighted textbooks and private data are rejected at build and publish time.
