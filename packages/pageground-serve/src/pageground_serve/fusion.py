"""Re-exported reciprocal rank fusion (RRF) and convex rank-score fusion primitives."""

from __future__ import annotations

from pageground_core.retrieval import (
    RRF_K,
    FusedCandidate,
    convex_rank_score_fusion,
    reciprocal_rank_fusion,
)

__all__ = [
    "RRF_K",
    "FusedCandidate",
    "convex_rank_score_fusion",
    "reciprocal_rank_fusion",
]
