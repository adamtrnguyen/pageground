"""Reciprocal rank fusion (RRF) and parameterized convex rank-score fusion."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from pageground_serve.config import FusionParams

T = TypeVar("T")

RRF_K = 60


@dataclass(frozen=True)
class FusedCandidate(Generic[T]):
    """One fused retrieval candidate retaining per-channel ranks and raw scores for QPP."""

    item: T
    fused_score: float
    dense_rank: int | None
    lexical_rank: int | None
    dense_score: float | None
    lexical_score: float | None


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    key: Callable[[T], Hashable],
    limit: int,
    k: int = RRF_K,
) -> list[tuple[T, float]]:
    """Return top `limit` `(item, score)` pairs using 0-based `1 / (k + rank)` RRF."""
    if limit <= 0:
        return []
    if k <= 0:
        raise ValueError(f"RRF k must be > 0, got {k}")
    scores: dict[Hashable, float] = {}
    items: dict[Hashable, T] = {}
    for ranking in rankings:
        seen: set[Hashable] = set()
        for rank, item in enumerate(ranking):
            ident = key(item)
            if ident in seen:
                continue
            seen.add(ident)
            items.setdefault(ident, item)
            scores[ident] = scores.get(ident, 0.0) + 1.0 / (k + rank)
    order = sorted(scores, key=lambda ident: -scores[ident])
    return [(items[ident], scores[ident]) for ident in order[:limit]]


def _min_max_normalize(raw_scores: dict[Hashable, float]) -> dict[Hashable, float]:
    if not raw_scores:
        return {}
    vals = list(raw_scores.values())
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {ident: (1.0 if score > 0.0 else 0.0) for ident, score in raw_scores.items()}
    return {ident: (score - lo) / span for ident, score in raw_scores.items()}


def _dedupe_channel(
    ranked: Sequence[tuple[T, float]],
    key: Callable[[T], Hashable],
) -> tuple[dict[Hashable, T], dict[Hashable, int], dict[Hashable, float]]:
    items: dict[Hashable, T] = {}
    ranks: dict[Hashable, int] = {}
    scores: dict[Hashable, float] = {}
    pos = 0
    for item, raw_score in ranked:
        ident = key(item)
        if ident in ranks:
            continue
        items[ident] = item
        ranks[ident] = pos
        scores[ident] = float(raw_score)
        pos += 1
    return items, ranks, scores


def convex_rank_score_fusion(
    dense_ranked: Sequence[tuple[T, float]],
    lexical_ranked: Sequence[tuple[T, float]],
    key: Callable[[T], Hashable],
    limit: int,
    params: FusionParams | None = None,
) -> list[FusedCandidate[T]]:
    """Fuse dense and lexical channels via convex rank-score combination `(alpha, lam, kappa)`.

    For each channel `c`, a candidate at 0-based rank `r` with min-max normalized score `s_norm`
    receives channel score `lam * s_norm + (1 - lam) * (kappa / (kappa + r))` (or `0.0` if absent).
    The fused score is `alpha * dense_channel + (1 - alpha) * lexical_channel`.
    Setting `lam = 0.0` and `alpha = 0.5` recovers uniform RRF up to the constant factor `kappa / 2`.
    """
    if limit <= 0:
        return []
    cfg = FusionParams() if params is None else params
    d_items, d_ranks, d_raw = _dedupe_channel(dense_ranked, key)
    l_items, l_ranks, l_raw = _dedupe_channel(lexical_ranked, key)

    d_norm = _min_max_normalize(d_raw)
    l_norm = _min_max_normalize(l_raw)

    ordered_keys: list[Hashable] = list(d_items)
    ordered_keys.extend(ident for ident in l_items if ident not in d_items)

    fused: list[FusedCandidate[T]] = []
    for ident in ordered_keys:
        d_rank = d_ranks.get(ident)
        l_rank = l_ranks.get(ident)
        d_channel = (
            cfg.lam * d_norm[ident] + (1.0 - cfg.lam) * (cfg.kappa / (cfg.kappa + d_rank))
            if d_rank is not None
            else 0.0
        )
        l_channel = (
            cfg.lam * l_norm[ident] + (1.0 - cfg.lam) * (cfg.kappa / (cfg.kappa + l_rank))
            if l_rank is not None
            else 0.0
        )
        score = cfg.alpha * d_channel + (1.0 - cfg.alpha) * l_channel
        item = d_items[ident] if ident in d_items else l_items[ident]
        fused.append(
            FusedCandidate(
                item=item,
                fused_score=round(score, 6),
                dense_rank=d_rank,
                lexical_rank=l_rank,
                dense_score=d_raw.get(ident),
                lexical_score=l_raw.get(ident),
            )
        )

    fused.sort(key=lambda c: -c.fused_score)
    return fused[:limit]
