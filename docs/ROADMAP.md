# PageGround Roadmap: 12-Month Agentic RAG, RLVR & ML Systems Plan

**Mission:** Measure and close the capability gap between frontier models and small open-weight models on **provenance-located, long-document agentic RAG** — evaluated on real serving cost (`$/1k` queries) and `p95` end-to-end latency rather than raw parameter count.

Most open agentic RAG benchmarks score short-answer string overlap over flat Wikipedia snippets. Real long-document research agents operate very differently: they issue hybrid searches, inspect tables of contents, read full pages or section anchors, abstain under near-domain corpus holes, and ground every claim in an exact verified quote and page coordinate.

`PageGround` organizes the full engineering stack — from open-license document ingestion and deterministic provenance verifiers to tiered write-through RLVR environments, async rollout systems, serving-adjusted Pareto curves, and GPU kernel optimization — into a focused 12-month critical path plus five explicitly scoped extended research tracks.

---

## 1. End-to-End 9-Layer System Stack

| # | Layer | Components & Interfaces | Primary Verification Signal |
|---|---|---|---|
| **1** | **Corpus & Retrieval** | `pageground-corpus` (`OpenStax` CC-BY textbooks, `arXiv` CC-BY papers, pinned PyTorch/vLLM/Ray/Inspect AI/IETF RFC docs), fail-closed SPDX license gate, `LanceDBBackend`, Mondrian 2-stage calibrated abstention cascade (`20` cross-channel QPP features + per-corpus Clopper–Pearson SGR + Stage-2 contrastive verifier + typed `N-directive` refusal) | Zero license violations; `FPR@95%TPR` reduced from `0.860` raw cross-encoder baseline to `<0.15` |
| **2** | **Environment Protocol** | `pageground-env` (`OpenEnv` FastAPI `:7860`, `reset`/`step`/`state`, session-isolated concurrent execution) implementing `TierSearch-RL` (`T0 local index ($0) → T1 shared write-through cache ($0) → T2 free noisy web ($0) → T3 paid clean web ($$ → upgrades T1)`) over 1,000-query clustered streams | Zero-API-cost deterministic RL rollouts; measurable write-through amortization knee in cumulative `$/correct-answer` |
| **3** | **Execution Sandbox** | Hardened multi-stage container isolation for `pageground-env` (Docker / Apptainer / HF Spaces); Track E3 extends to untrusted execution via `gVisor` (`runsc`) and Firecracker microVMs (`Modal` / `E2B`) for code-execution and stateful DOM policy tasks | Clean network/filesystem boundary enforcement; repeatable sandboxed failure containment |
| **4** | **Deterministic Verifiers** | `pageground-core` `(document_id, pdf_page)` quote-shingle verification (`quote_found()`), content-sufficiency abstention grading (no doc-ID shortcuts), decoupled `GDPO` reward channels `(format, provenance, task, cost)` | Anti-reward-hack invariants verified under adversarial rollouts; deterministic grading across all 5 task suites |
| **5** | **Evaluation & Stats** | **Built directly into `pageground-core` and `pageground-bench`** (`pageground_core.{reliability,pairwise}` + CLI `summary`, `compare`, `pareto`, `validate-corpus`, `publish-hf` — unified inside the monorepo rather than split into a separate stats package) | Wilson 95% CIs, exact Clopper–Pearson `U95` bounds, `pass@1` vs. `pass^k`, exact McNemar + mid-$p$, paired bootstrap deltas, `AUROC`/`ECE`/`Brier`/`FPR@95%TPR`, Mondrian SGR, debiased pairwise judging |
| **6** | **Post-Training & RLVR** | Verified trajectory SFT + multi-turn `verl` TITO + `GDPO` RLVR (single-anchor causal ladder **including a `Zero-SFT GDPO RLVR` control**); Q3 fully-async trainer/rollouter, partial rollouts, weight-sync staleness & Train-Inference Mismatch (TIM) telemetry (`log_ppl_diff`, `ppo_kl`, Uniform FP16 vs. FP8 + Token-TIS + Score Centering) | Clean causal attribution across rungs; multi-seed learning curves; raw `.eval` bundles + mandatory **Worst 20 Failures** card |
| **7** | **Inference & Serving** | Serving-adjusted Pareto benchmarking across `vLLM` (BF16 vs. FP8 + warm Automatic Prefix Caching) and `SGLang` (RadixAttention), measuring real `$/1k` queries and `p95` E2E latency; Track E1 extends to Punica multi-LoRA serving | Reproducible latency/goodput curves under realistic multi-turn prefix reuse and skewed query replays |
| **8** | **Profiling & Kernels** | GPU profiling (`rocprof` / `TraceLens` / `Nsight`) over real serving and RL rollout hot paths + **1 binding custom Triton / HIP / CUDA kernel** targeting an empirically measured bottleneck (e.g., quantized KV-cache read, fused reranker scoring, or grammar-masked spec-decode verification) | End-to-end kernel speedup validated on profiler traces and micro/macro benchmarks |
| **9** | **Public Artifacts & Distribution** | `github.com/adamtrnguyen/pageground`, GHCR container (`ghcr.io/adamtrnguyen/pageground-env`), HF Datasets/Space/Models, GitHub Pages live Pareto charts, 2–3 merged upstream ecosystem PRs, milestone/failure-driven technical memos | Every public claim backed by commit SHA, exact CLI repro, raw `.eval`/W&B logs, and documented negative results |

---

## 2. Core Scientific Thesis & Target Pareto Frontiers

> *When frontier models (`Opus`, `Sonnet`, `Neon`) solve multi-document, provenance-located agentic RAG tasks (`search → deep-read → cite / fact-check / abstain / syntopical synthesis`), **how much of their advantage comes from raw parameter scale** versus **(1) calibrated tool-refusal and retrieval harnesses**, **(2) verified trajectory distillation (SFT)**, **(3) pure multi-turn RLVR exploration (`Zero-SFT GDPO` vs. `SFT + GDPO`)**, and **(4) context-folding or multi-LoRA agent swarms**?*

We measure progress through **four concrete Pareto frontiers**:

1. **Chart 1 — Capability vs. Real Serving Cost & Latency (Main Causal Ladder):**
   - **Axes:** Real `$/1k` queries and `p95` E2E latency (`vLLM` FP8 + APC vs. `SGLang` RadixAttention) vs. Provenance-Verified Task Score + `pass^3` stability (Wilson 95% CIs).
   - **Decomposition on Single Q2 Anchor:** `Base` → `+ N-directive Refusal` → `+ Verified SFT` → `+ SFT + GDPO RLVR`, **plus the `Zero-SFT GDPO RLVR` control point** (`Base → GDPO RLVR`) to isolate trajectory distillation from RL exploration.
2. **Chart 2 — Calibrated Abstention & Near-Domain Safety Frontier:**
   - **Axes:** `FPR@95%TPR` / Hallucination Rate (Clopper–Pearson `U95`) vs. `Recall@5%FPR` / Answered-Correctly Rate and amortized cascade latency.
   - **Baseline Negative Result First:** Standard cross-encoders (`bge-reranker-v2-m3`) can achieve high ranking `AUROC` (`0.882`) while still failing near-domain corpus holes (`FPR@95%TPR = 0.860`), and monotonic Platt/isotonic scaling cannot move rank-order FPR. Chart 2 documents the drop to `<0.15` via the Mondrian 2-stage cascade.
3. **Chart 3 — 1,000-Query Amortized Tiered-Cost Curve (`TierSearch-RL`):**
   - **Axes:** Cumulative query index `1 → 1,000` over clustered technical/research streams vs. cumulative `$/correct-answer` and `$0` local/cache (`T0 + T1`) resolution share.
4. **Chart 4 — Equal-Compute Distractor Crossover (`FoldGRPO` vs. Swarm `MATPO` + `Dr. MAS`, Track E1):**
   - **Axes:** Distractor ratio (`0%`, `50%`, `80%`) + unanswerable split under strictly matched total tokens, tool calls, and GPU-hours vs. `pass@1`, `pass^k`, and paid-web calls — explicitly recording nulls where single-agent policies outperform swarms on easy queries.

---

## 3. Core Critical Path (4 Engineering Windows: Dec 2026 – Dec 2027)

To avoid sprawling half-finished experiments, the core critical path locks **one** airtight causal progression first before fanning out across architectures and multi-agent topologies.

### Phase 0 (Dec 2026 – Jan 2027): Open Corpus, Deterministic Benchmark & Calibrated Abstention Baseline
- **Open-License `pageground-corpus` + LanceDB Snapshot:** Build reproducible `CorpusSource(ABC)` ingesters for **OpenStax** (CC-BY), **arXiv** (CC-BY), and pinned **PyTorch / vLLM / Ray / Inspect AI / IETF RFC** documentation. Enforce the fail-closed SPDX license gate at build and publish time, exporting Parquet + a frozen `*.lance` snapshot.
- **`pageground-bench` 5 Deterministic Provenance Suites:** Ship frozen `dev` and `holdout` splits with SHA-256 decontamination manifests across all five native Inspect AI `@task` suites:
  - `abstention` (near-domain corpus holes & entity/alias traps)
  - `coverage` (answering page vs. merely citing page)
  - `factcheck` (claim verification against exact source pages)
  - `section` (long-document navigation without clean TOC hints)
  - `syntopical` (multi-document synthesis and disagreement resolution)
- **Mondrian 2-Stage Abstention Cascade (`FPR@95%TPR: 0.860 → <0.15`):**
  - Stage 1 (`<2 ms`, 100% of queries): 20 cross-channel QPP score-shape features wrapped in per-corpus Mondrian Clopper–Pearson selective-guarantee risk (SGR) bounds (`ACCEPT_LOCAL`, `AMBIGUOUS_VERIFY`, `REJECT_ESCALATE`).
  - Stage 2 (~20–25% ambiguous band): Contrastive set-level sufficiency verifier trained on near-domain holes.
  - Typed refusal envelope using `N-directive` wording so downstream tool-calling agents reliably abstain instead of hallucinating.
- **Baseline Pareto Live:** Run frontier ceilings (`Opus`, `Sonnet`, `Neon`) alongside untuned small base models on `pageground-bench` and publish initial Hugging Face datasets + GitHub Pages Pareto baselines (**Chart 2** + baseline anchors for **Chart 1**).

### Q1–Q2 (Feb – May 2027): `TierSearch-RL`, Single-Anchor Causal Ladder & Serving-Adjusted Pareto
- **`LanceDBBackend` + 1,000-Query Write-Through `pageground-env`:** Replace the lightweight smoke backend with `LanceDBBackend(RetrievalBackend)` over the frozen open snapshot and ship deterministic 1,000-query clustered streams modeling `T0 → T1 → T2 → T3` write-through memory (`TierSearch-RL`).
- **Single-Anchor Airtight Causal Ladder (with `Zero-SFT` Control):** Select **one** small anchor model (e.g., `Qwen3-4B` or `Qwen3.5-9B`) and isolate every causal lever with multi-seed CIs:
  1. `Base` (untuned ReAct)
  2. `+ N-directive Refusal` (calibrated abstention harness)
  3. `+ Verified SFT` (verified trajectory distillation)
  4. `+ SFT + GDPO RLVR` (multi-turn `verl` TITO + decoupled `GDPO` channels)
  5. **`Zero-SFT GDPO RLVR` control** (`Base → GDPO RLVR` directly, cleanly separating trajectory distillation gains from RL exploration)
- **Serving-Adjusted Pareto (`vLLM` vs. `SGLang`):** Benchmark every rung under realistic multi-turn prefix reuse on **`vLLM` FP8 + APC** and **`SGLang` RadixAttention**, reporting **`$/1k` queries** and **`p95` E2E latency** (**Charts 1 & 3**).
- **Flagship Release + Mandatory "Worst 20 Failures" Card:** Publish the anchor checkpoints, full HF model card, raw `.eval` logs, W&B runs, and an explicit **"Worst 20 Failures"** root-cause analysis (separating model, retrieval, harness, and verifier errors).

### Q3 (Jun – Sep 2027): Async RL Runtime, GPU Profiling & Custom Kernel, Upstream PRs
- **`verl` Fully-Async Rollout & Weight-Sync Staleness Study:** Move multi-turn `pageground-env` training onto fully-async trainer/rollouter architectures with partial rollouts. Measure weight-sync staleness and Train-Inference Mismatch (`log_ppl_diff`, `ppo_kl`), comparing BF16, **Uniform FP16**, and **FP8 + Token-TIS + Score Centering**.
- **GPU Profiling & 1 Binding Custom Kernel:** Collect end-to-end GPU profiler traces (`rocprof` / `TraceLens` / `Nsight`) across serving and RL rollout phases, then implement and benchmark **1 binding custom Triton / HIP / CUDA kernel** resolving a measured bottleneck (such as quantized KV-cache read, fused reranker scoring, or grammar-masked speculative-decoding verification).
- **2–3 Merged Upstream PRs:** Upstream production-backed correctness and performance fixes (starting from minimal profiler repros and subsystem reviews) into core ecosystem repositories: **`vLLM`**, **`SGLang`**, **`verl`**, **`Inspect AI`**, and **`Hyperloom`**.

### Q4 (Oct – Dec 2027): End-to-End 9-Layer Capstone Memo & `v1.0` Freeze
- **End-to-End Capstone Technical Memo:** Publish a unified engineering memo connecting all nine layers — open provenance corpus, calibrated abstention, single-anchor causal RLVR ladder (with `Zero-SFT` control), `TierSearch-RL` amortization, serving-adjusted `vLLM`/`SGLang` Pareto, async RL staleness/TIM, and custom kernel profiling — alongside completed results from Tier 2 research tracks.
- **`v1.0` Reproducible Release Freeze:** Tag reproducible dataset/environment/benchmark manifests, verify cold-start Docker/HF reproduction, and publish final GitHub Pages Pareto dashboards.

---

## 4. Tier 2 / Extended Research Tracks (Explicitly Preserved)

The following five tracks extend the core single-anchor stack without gating Q1–Q2 critical-path milestones:

1. **E1 — Collective Intelligence / Multi-Agent Swarm RL (5-Arm Equal-Compute Ablation):**
   - Strictly matched total token budget (thinking + handoff), tool calls, and GPU-hours across **`0% / 50% / 80%` distractors + unanswerable/abstention split** (**Chart 4**).
   - Five controlled arms:
     - `single_prompted` (ReAct baseline)
     - `single_rlvr` (`GDPO`)
     - **`single_foldgrpo`** (`FoldGRPO`, isolating *context denoising* from *multi-agent role specialization*)
     - `swarm_prompted` (`Planner` + `Searchers` + `Skeptic/Verifier`)
     - **`swarm_matpo_drmas`** (`MATPO` + `Dr. MAS` per-role advantage normalization + explicit planner stop/abstain action + Punica multi-LoRA serving)
   - Explicitly report honest nulls on easy / low-distractor queries where single-agent policies beat multi-agent coordination.
2. **E2 — Multi-Architecture Small-Model Progression Matrix:**
   - Expand beyond the single Q2 anchor onto the identical serving-adjusted Pareto frontier across diverse model families and active-parameter regimes: **`Qwen3-1.7B`**, **`Qwen3-4B`**, **`Qwen3.5-9B`** (hybrid DeltaNet), **`Gemma-4-12B`** (dense non-Qwen), **`gpt-oss-20b`** (3.6B active MoE), and **`Inkling-2-Mini`** (3.5B active Looped MoE via Tinker API).
3. **E3 — Untrusted Execution Sandboxes & Stateful Policy-Agent Track:**
   - Layer **`gVisor` (`runsc`)** and **Firecracker microVMs (`Modal` / `E2B`)** to support untrusted code-execution and open synthetic stateful DOM policy environments.
   - Study **`SDPO`** over rich deterministic validation/error feedback, **low-prevalence (`1–2%`) indirect prompt injection** resistance, and **`GRAFT` `FORGET`-LoRA** reward-hack routing.
4. **E4 — Self-Measuring Retrieval Telemetry & Vector Index Internals:**
   - Implement **LARA `search → read` behavioral lineage** (`VERIFIED_USE` vs. `SILENT_MISS`, without persisting passage text), **`Anytime-FC-RAG` non-resetting e-value drift alarms** over write-through appends, **per-corpus convex rank-score fusion `(α_c, λ_c, κ_c)`** replacing uniform RRF, and **LanceDB 5-bit `IVF_RQ` (`RaBitQ`, tracking `lancedb#4582`)** recall/latency benchmarks under append workloads.
5. **E5 — Browser & Agent Systems Short Trace:**
   - Publish a concise, signal-only engineering trace on execution containment boundaries and deterministic fast-path vs. agentic fallback architectures — strictly lightweight so it never delays Q1–Q2 core milestones.

---

## 5. Non-Goals (Explicitly Skipped)

- **Commodity Wikipedia single-hop/multi-hop QA clones:** Saturated; provides no signal on long-document provenance verification.
- **Vectorless tree-only RAG, GraphRAG / RAPTOR, and blanket late chunking:** Higher cost and latency with weaker needle-in-a-haystack / multi-document recall than hybrid retrieval paired with on-demand `read_toc`/`read_pages`.
- **Monotonic-only reranker score calibration:** Preserves rank order and cannot fix cross-encoder near-domain `FPR@95%TPR`.
- **Doc-ID ("gold document retrieved") abstention shortcuts:** Replaced by explicit content-sufficiency verification.
- **Separate standalone evaluation-stats PyPI packages:** Reliability, calibration, and pairwise judging live directly inside `pageground-core` and `pageground-bench`.

---

## 6. Distribution & Publication Discipline

All public artifacts follow a **milestone- and failure-driven publication rule** — zero scheduled filler posts:

- **Publish only when backed by real evidence:** Empirical curves with uncertainty intervals, exact reproducible commit SHAs and CLI commands, raw `.eval` / W&B logs, or honest negative results.
- **Mandatory failure transparency:** Every trained checkpoint release includes a **"Worst 20 Failures"** breakdown categorizing errors across retrieval, abstention calibration, agent reasoning, and verifier/harness edge cases.
- **Real serving economics:** Capability claims are always paired with hardware specs, wall-clock budgets, `$/1k` query costs, and `p95` latency percentiles.

---

## 7. Public Artifact Matrix

| Artifact | Surface | Contents (100% Open License) | Target Milestone |
|---|---|---|---|
| `github.com/adamtrnguyen/pageground` | GitHub + CI + Pages | `pageground-core`, `pageground-bench` (Inspect AI tasks + reliability/pairwise CLI), `pageground-env`, Docker, HF cards, Pareto site | Phase 0 (Live scaffold) |
| `ghcr.io/adamtrnguyen/pageground-env` | GHCR (`:7860`) | Portable `linux/amd64` + `linux/arm64` OpenEnv container | Phase 0 |
| `pageground-corpus` | HF Dataset | OpenStax CC-BY + arXiv CC-BY + pinned technical docs/RFCs (Parquet + frozen LanceDB snapshot) | Phase 0 |
| `pageground-bench` | HF Dataset + `@task`s | 5 deterministic provenance suites (`abstention`, `coverage`, `factcheck`, `section`, `syntopical`), `dev`/`holdout` + SHA-256 manifest | Phase 0 |
| `pageground-openenv` | HF Docker Space | Live write-through `T0→T1→T2→T3` `TierSearch-RL` environment over frozen LanceDB | Q1–Q2 |
| `pageground-<anchor>` (+ E2 matrix) | HF Models + Cards | Single-anchor causal ladder (`Base` → `+N-directive` → `+SFT` → `+SFT+GDPO` + `Zero-SFT GDPO` control) + `vLLM`/`SGLang` Pareto + **Worst 20 Failures** | Q1–Q2 (anchor); E2 follow-on |
| Async RL, Kernel & Upstream PRs | Profiler Traces + PRs | `verl` async TIM study, 1 custom Triton/HIP/CUDA kernel, 2–3 merged PRs (`vLLM`, `SGLang`, `verl`, `Inspect AI`, `Hyperloom`) | Q3 |
| Capstone Technical Memo | Docs + GitHub Pages | End-to-end 9-layer synthesis + `v1.0` reproducible release freeze | Q4 |
