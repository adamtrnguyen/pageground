---
title: PageGround OpenEnv
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Tiered write-through provenance RAG OpenEnv for RLVR
tags:
  - openenv
  - rlvr
  - agentic-rag
  - verl
---

# PageGround OpenEnv (`pageground-openenv`)

Containerized `OpenEnv` HTTP server (`reset` / `step` / `state` / `healthz`) for zero-API-cost RLVR training (`verl 0.10` TITO, `TRL`, `Inspect AI`).

## Tiered Search + Write-Through Memory Dynamics

- **`T0` (`local`, `$0`):** Frozen open-license corpus (`books`, `papers`, `docs`) with BM25/hybrid retrieval + `read_pages`/`read_toc`/`read_section`.
- **`T1` (`write_through`, `$0`):** Shared stream cache populated automatically whenever an episode pays for `T3` — amortizing search spend over clustered 1,000-query streams.
- **`T2` (`free_noisy`, `$0`):** Truncated/noisy public search simulation (models SearXNG).
- **`T3` (`paid_clean`, `$0.005/call`):** Full-page retrieval simulation (models Exa/Firecrawl) that writes through into `T1`.

## Decoupled GDPO Reward Channels

Every terminal submission emits four independent channels (`format`, `provenance`, `task`, `cost`) so multi-objective RLVR never collapses citation grounding or abstention safety into a single scalar sum.
