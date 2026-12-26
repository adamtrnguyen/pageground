"""Generic hybrid retrieval, Mondrian calibrated abstention, and read-only serving API for PageGround."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pageground_core.abstention import (
        N_DIRECTIVE_AMBIGUOUS,
        N_DIRECTIVE_REJECT,
        QPP_FEATURE_NAMES,
        AbstentionDecision,
        AbstentionEnvelope,
        CalibrationObservation,
        MondrianAbstentionGate,
        MondrianCalibrationProfile,
        MondrianCorpusThreshold,
        QppFeatureVector,
        QppScorerFn,
        Stage2VerifierFn,
        calibrate_mondrian_gate,
        default_qpp_sufficiency_score,
        extract_qpp_features,
    )
    from pageground_core.retrieval import (
        RRF_K,
        FusedCandidate,
        convex_rank_score_fusion,
        reciprocal_rank_fusion,
    )
    from pageground_serve.config import (
        AbstentionConfig,
        CorpusRegistry,
        CorpusSpec,
        FusionParams,
        ServeSettings,
    )
    from pageground_serve.highlighter import (
        best_sentence,
        best_sentence_from,
        best_sentence_lexical,
        content_tokens,
        split_sentences,
    )
    from pageground_serve.server import ServingRuntime, create_app
    from pageground_serve.store import (
        CorpusStore,
        Embedder,
        EmbeddingSpace,
        InMemoryCorpusStore,
        LanceDBBackend,
        LanceDBStore,
        PageContent,
        PassageRecord,
        Reranker,
        SearchResponse,
        TocEntry,
    )

_ABSTENTION_EXPORTS = frozenset(
    {
        "N_DIRECTIVE_AMBIGUOUS",
        "N_DIRECTIVE_REJECT",
        "QPP_FEATURE_NAMES",
        "AbstentionDecision",
        "AbstentionEnvelope",
        "CalibrationObservation",
        "MondrianAbstentionGate",
        "MondrianCalibrationProfile",
        "MondrianCorpusThreshold",
        "QppFeatureVector",
        "QppScorerFn",
        "Stage2VerifierFn",
        "calibrate_mondrian_gate",
        "default_qpp_sufficiency_score",
        "extract_qpp_features",
    }
)
_RETRIEVAL_EXPORTS = frozenset({"RRF_K", "FusedCandidate", "convex_rank_score_fusion", "reciprocal_rank_fusion"})
_CONFIG_EXPORTS = frozenset({"AbstentionConfig", "CorpusRegistry", "CorpusSpec", "FusionParams", "ServeSettings"})
_HIGHLIGHTER_EXPORTS = frozenset(
    {"best_sentence", "best_sentence_from", "best_sentence_lexical", "content_tokens", "split_sentences"}
)
_SERVER_EXPORTS = frozenset({"ServingRuntime", "create_app"})
_STORE_EXPORTS = frozenset(
    {
        "CorpusStore",
        "Embedder",
        "EmbeddingSpace",
        "InMemoryCorpusStore",
        "LanceDBBackend",
        "LanceDBStore",
        "PageContent",
        "PassageRecord",
        "Reranker",
        "SearchResponse",
        "TocEntry",
    }
)


def __getattr__(name: str) -> Any:
    if name in _CONFIG_EXPORTS:
        from pageground_serve import config

        return getattr(config, name)
    if name in _STORE_EXPORTS:
        from pageground_serve import store

        return getattr(store, name)
    if name in _SERVER_EXPORTS:
        from pageground_serve import server

        return getattr(server, name)
    if name in _HIGHLIGHTER_EXPORTS:
        from pageground_serve import highlighter

        return getattr(highlighter, name)
    if name in _ABSTENTION_EXPORTS:
        from pageground_core import abstention

        return getattr(abstention, name)
    if name in _RETRIEVAL_EXPORTS:
        from pageground_core import retrieval

        return getattr(retrieval, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "N_DIRECTIVE_AMBIGUOUS",
    "N_DIRECTIVE_REJECT",
    "QPP_FEATURE_NAMES",
    "RRF_K",
    "AbstentionConfig",
    "AbstentionDecision",
    "AbstentionEnvelope",
    "CalibrationObservation",
    "CorpusRegistry",
    "CorpusSpec",
    "CorpusStore",
    "Embedder",
    "EmbeddingSpace",
    "FusedCandidate",
    "FusionParams",
    "InMemoryCorpusStore",
    "LanceDBBackend",
    "LanceDBStore",
    "MondrianAbstentionGate",
    "MondrianCalibrationProfile",
    "MondrianCorpusThreshold",
    "PageContent",
    "PassageRecord",
    "QppFeatureVector",
    "QppScorerFn",
    "Reranker",
    "SearchResponse",
    "ServeSettings",
    "ServingRuntime",
    "Stage2VerifierFn",
    "TocEntry",
    "best_sentence",
    "best_sentence_from",
    "best_sentence_lexical",
    "calibrate_mondrian_gate",
    "content_tokens",
    "convex_rank_score_fusion",
    "create_app",
    "default_qpp_sufficiency_score",
    "extract_qpp_features",
    "reciprocal_rank_fusion",
    "split_sentences",
]
