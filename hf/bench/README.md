---
license: apache-2.0
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
pretty_name: PageGround Provenance-Verified Agentic RAG Benchmark (Alpha)
tags:
  - agentic-rag
  - benchmark
  - inspect-ai
  - abstention
  - rlvr
configs:
  - config_name: default
    data_files:
      - split: dev
        path: data/dev.jsonl
---

# PageGround Benchmark (`v0.1.0-alpha`)

> **Alpha Scaffold Notice:** This initial release reserves the dataset and publishes the 5 canonical deterministic-verifier task contracts (`abstention`, `coverage`, `factcheck`, `section`, `syntopical`) as a browsable smoke split. Full frozen `dev` / `holdout` suites (~550+ tasks with content-sufficiency labels and SHA-256 decontamination manifests) and frontier vs. small-model Pareto baselines are tracked in [github.com/adamtrnguyen/pageground](https://github.com/adamtrnguyen/pageground).

Five deterministic-verifier agentic RAG task suites designed to measure the progression from small open-weight models (`1.7B–20B`) to frontier models (`Opus`, `Sonnet`, `Gemini Neon`) on long-document provenance tasks:

1. **`abstention`** — Near-domain corpus holes graded with content-sufficiency labels (`FPR@95%TPR`, `Recall@5%FPR`, `ECE`, Clopper–Pearson `U95`).
2. **`coverage`** — Distinguish pages that explain a mechanism from bibliography/citation-only pages.
3. **`factcheck`** — Verify multi-claim technical notes against verbatim textbook/paper pages (`verdict accuracy` + 100% page-verified quotes).
4. **`section`** — Scoped single-document lookup with embedded TOC stripped (`read_toc` empty).
5. **`syntopical`** — Multi-document disagreement synthesis across distinct sources with verbatim quote verification on every cited page.

## Run with Inspect AI

```bash
git clone https://github.com/adamtrnguyen/pageground
cd pageground && uv sync
uv run inspect eval pageground_bench/factcheck --model anthropic/claude-opus-5-5
```
