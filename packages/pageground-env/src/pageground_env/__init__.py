"""OpenEnv tiered write-through RAG environment, BM25/Parquet/LanceDB backend boundary, and verl/TRL bridge."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pageground_env.env import EnvAction, EnvObservation, EnvState, PageGroundOpenEnv
    from pageground_env.retrieval import (
        BackendMode,
        BM25MemoryBackend,
        LanceDBEnvBackend,
        ParquetCorpusBackend,
        RetrievalBackend,
        SearchHit,
        open_corpus_backend,
    )

_ENV_EXPORTS = frozenset({"EnvAction", "EnvObservation", "EnvState", "PageGroundOpenEnv"})
_RETRIEVAL_EXPORTS = frozenset(
    {
        "BM25MemoryBackend",
        "BackendMode",
        "LanceDBEnvBackend",
        "ParquetCorpusBackend",
        "RetrievalBackend",
        "SearchHit",
        "open_corpus_backend",
    }
)


def __getattr__(name: str) -> Any:
    if name in _ENV_EXPORTS:
        from pageground_env import env

        return getattr(env, name)
    if name in _RETRIEVAL_EXPORTS:
        from pageground_env import retrieval

        return getattr(retrieval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BM25MemoryBackend",
    "BackendMode",
    "EnvAction",
    "EnvObservation",
    "EnvState",
    "LanceDBEnvBackend",
    "PageGroundOpenEnv",
    "ParquetCorpusBackend",
    "RetrievalBackend",
    "SearchHit",
    "open_corpus_backend",
]
