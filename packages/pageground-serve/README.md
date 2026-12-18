# `pageground-serve`

Generic, open-license hybrid retrieval and serving engine for PageGround:

- **Data-driven `CorpusRegistry`** (`config.py`): zero hardcoded corpus names or host-specific paths.
- **Hybrid Fusion & Lexical Highlighting** (`fusion.py`, `highlighter.py`): reciprocal rank fusion (RRF), parameterized per-corpus convex rank-score fusion `(alpha, lam, kappa)`, and zero-GPU CPU sentence highlighting.
- **Mondrian 2-Stage Calibrated Abstention** (`abstention.py`): 20-feature cross-channel QPP score-shape extractor, per-corpus Clopper-Pearson SGR bounds via `pageground_core.reliability.mondrian_sgr_bounds`, and typed `N-directive` refusal envelopes (`ACCEPT_LOCAL`, `AMBIGUOUS_VERIFY`, `REJECT_ESCALATE`).
- **Explicit Storage & Model Boundaries** (`store.py`): `CorpusStore(ABC)`, `Embedder(ABC)`, `Reranker(ABC)`, offline `InMemoryCorpusStore`, and optional-extra `LanceDBStore` + `LanceDBBackend`.
- **Read-Only FastAPI Serving Surface** (`server.py`): `/healthcheck`, `/query`, `/read_page`, `/embeddings`, and `/score-pairs`.
