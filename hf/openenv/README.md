---
title: PageGround OpenEnv
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: apache-2.0
short_description: Alpha tiered write-through provenance RAG OpenEnv for RLVR
tags:
  - openenv
  - rlvr
  - agentic-rag
  - verl
---

# PageGround OpenEnv (`v0.1.0-alpha`)

> **Alpha Scaffold Notice:** Live containerized `OpenEnv` HTTP server (`reset` / `step` / `state` / `healthz`) running over the bundled CC-BY-4.0 smoke corpus. Full LanceDB + BM25 + cross-encoder snapshot integration is tracked in [github.com/adamtrnguyen/pageground](https://github.com/adamtrnguyen/pageground).

## Endpoints

- `GET /healthz` — Corpus/session status and `T1` write-through cache size
- `POST /reset` — Start an episode (`task_id`, `share_write_through`)
- `POST /step` — Execute `search_local`, `read_page`, `read_toc`, `search_web_t2`, `search_web_t3`, or `submit_answer`
- `GET /state/{episode_id}` — Inspect turn counts, tier calls, and USD spend

## Tiered Search + Write-Through Memory Dynamics

- **`T0` (`local`, `$0`):** Frozen open-license corpus (`books`, `papers`, `docs`) with BM25/hybrid retrieval + `read_pages`/`read_toc`.
- **`T1` (`write_through`, `$0`):** Shared stream cache populated automatically whenever an episode pays for `T3` — amortizing search spend over clustered query streams.
- **`T2` (`free_noisy`, `$0`):** Truncated/noisy public search simulation.
- **`T3` (`paid_clean`, `$0.005/call`):** Full-page retrieval simulation that writes through into `T1`.
