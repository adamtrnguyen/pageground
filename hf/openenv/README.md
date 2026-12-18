---
title: PageGround OpenEnv & Pareto
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: Alpha tiered write-through provenance RAG OpenEnv & Pareto tracker
tags:
  - openenv
  - rlvr
  - agentic-rag
  - verl
---

# PageGround OpenEnv (`v0.1.0-alpha`)

Live containerized `OpenEnv` HTTP server (`reset` / `step` / `state` / `healthz`) distributed via GHCR (`ghcr.io/adamtrnguyen/pageground-env:main`) for local Docker, Hugging Face Docker Spaces, and HPC Apptainer clusters.

```bash
docker run --rm -p 7860:7860 ghcr.io/adamtrnguyen/pageground-env:main
# or on Slurm/ARC clusters:
apptainer pull docker://ghcr.io/adamtrnguyen/pageground-env:main
```
