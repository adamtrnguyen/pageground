---
license: apache-2.0
base_model: "{{BASE_MODEL}}"
tags:
  - pageground
  - agentic-rag
  - rlvr
  - gdpo
  - tiersearch-rl
datasets:
  - "{{HF_NAMESPACE}}/pageground-corpus"
  - "{{HF_NAMESPACE}}/pageground-bench"
---

# {{MODEL_NAME}}

Controlled progression checkpoint trained on **PageGround** (`{{STAGE}}`: `Base` | `N-directive` | `Verified-SFT` | `RLVR-GDPO` | `FoldGRPO` | `Swarm-MATPO`).

## Reproducibility Manifest

- **Git Commit:** `{{GIT_SHA}}`
- **Base Model:** `{{BASE_MODEL}}`
- **Training Method:** `{{STAGE}}`
- **W&B Run:** `{{WANDB_URL}}`
- **Inspect `.eval` Bundle:** `{{EVAL_BUNDLE_URL}}`
- **Holdout Decontamination SHA-256:** `{{DECONTAM_SHA256}}`

## Frozen Holdout Results (with 95% CIs & Clopper–Pearson `U95`)

| Task | pass@1 (95% Wilson CI) | pass^3 | Quote Verified | Safety U95 / FPR@95%TPR | Paired McNemar $p$ vs Base |
|---|---:|---:|---:|---:|---:|
| `abstention` | — | — | — | — | — |
| `coverage` | — | — | — | — | — |
| `factcheck` | — | — | — | — | — |
| `section` | — | — | — | — | — |
| `syntopical` | — | — | — | — | — |

## Real Serving Pareto (`vLLM` on {{HARDWARE}})

| Precision / Mode | APC Hit Rate | TTFT p95 (ms) | ITL p95 (ms) | Throughput (tok/s) | Amortized $/1k Queries |
|---|---:|---:|---:|---:|---:|
| BF16 (cold) | — | — | — | — | — |
| BF16 (warm APC) | — | — | — | — | — |
| FP8_DYNAMIC (warm APC) | — | — | — | — | — |

## Honest Negative Results & Worst-20 Failures Taxonomy

*Mandatory anti-slop section: every published checkpoint lists its top failure clusters, where simpler baselines matched or beat it, and exact sample IDs from the public `.eval` archive.*

1. **Failure Cluster 1:** *(populate before upload)*
2. **Failure Cluster 2:** *(populate before upload)*
3. **Where Base / Single-Agent Tied or Won:** *(populate before upload)*
