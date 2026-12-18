---
license: apache-2.0
task_categories:
  - question-answering
  - text-retrieval
language:
  - en
pretty_name: PageGround Provenance-Verified Agentic RAG Benchmark
tags:
  - agentic-rag
  - benchmark
  - inspect-ai
  - abstention
  - rlvr
configs:
  - config_name: abstention
    data_files:
      - split: dev
        path: abstention/dev.parquet
      - split: holdout
        path: abstention/holdout.parquet
  - config_name: coverage
    data_files:
      - split: dev
        path: coverage/dev.parquet
      - split: holdout
        path: coverage/holdout.parquet
  - config_name: factcheck
    data_files:
      - split: dev
        path: factcheck/dev.parquet
      - split: holdout
        path: factcheck/holdout.parquet
  - config_name: section
    data_files:
      - split: dev
        path: section/dev.parquet
      - split: holdout
        path: section/holdout.parquet
  - config_name: syntopical
    data_files:
      - split: dev
        path: syntopical/dev.parquet
      - split: holdout
        path: syntopical/holdout.parquet
---

# PageGround Benchmark (`pageground-bench`)

Five deterministic-verifier agentic RAG task suites designed to measure the exact progression from small open-weight models (`1.7B–20B`) to frontier models (`Opus`, `Sonnet`, `Gemini Neon`) on long-document provenance tasks:

1. **`abstention`** — Near-domain corpus holes graded with content-sufficiency labels (`FPR@95%TPR`, `Recall@5%FR`, `ECE`, Clopper–Pearson `U95`).
2. **`coverage`** — Distinguish pages that explain a mechanism from bibliography/citation-only pages.
3. **`factcheck`** — Verify multi-claim technical notes against verbatim textbook/paper pages (`verdict accuracy` + 100% page-verified quotes).
4. **`section`** — Scoped single-document lookup with embedded TOC stripped (`read_toc` empty).
5. **`syntopical`** — Multi-document disagreement synthesis across `>= 3–4` distinct sources with verbatim quote verification on every cited page.

## Run with Inspect AI

```bash
pip install pageground-bench
inspect eval pageground_bench/factcheck --model anthropic/claude-opus-5-5
inspect eval pageground_bench/syntopical --model vllm/Qwen/Qwen3.5-9B
```
