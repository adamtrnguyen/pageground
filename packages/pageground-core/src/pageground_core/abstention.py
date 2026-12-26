"""20-feature cross-channel QPP score-shape extractor, Mondrian SGR gate, and typed N-directive refusal."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pageground_core.reliability import MondrianSliceBound, binom_cdf, clopper_pearson_upper

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

QPP_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "rerank_top1",
    "rerank_top2",
    "rerank_gap_1_2",
    "rerank_gap_1_5",
    "rerank_mean_top5",
    "rerank_std_top5",
    "rerank_entropy_top5",
    "rerank_above_half_frac",
    "dense_top1",
    "dense_gap_1_2",
    "dense_mean_top5",
    "dense_std_top5",
    "lexical_top1",
    "lexical_gap_1_2",
    "lexical_hit_ratio",
    "channel_jaccard_top10",
    "top1_in_both_channels",
    "fused_top1",
    "fused_gap_1_2",
    "query_term_coverage_top1",
)

N_DIRECTIVE_REJECT: Final[str] = (
    "N-DIRECTIVE [REJECT_ESCALATE]: Local corpus evidence is insufficient or near-domain absent. "
    "Do NOT answer from parametric memory or fabricate citations; explicitly abstain or escalate "
    "to an authorized external source."
)
N_DIRECTIVE_AMBIGUOUS: Final[str] = (
    "N-DIRECTIVE [AMBIGUOUS_VERIFY]: Retrieval signals are ambiguous. Read the full source page "
    "with read_page and verify exact quote support before making any factual claim; abstain if unsupported."
)


def content_tokens_from_words(words: Sequence[str]) -> set[str]:
    """Filter pre-tokenized lowercase alphanumeric words to content tokens, falling back to raw words."""
    filtered = {tok for tok in words if len(tok) > 1 and tok not in _STOPWORDS}
    return filtered or set(words)


def content_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric content tokens, falling back to raw tokens if all are stopwords."""
    return content_tokens_from_words(_TOKEN_RE.findall(text.lower()))


@dataclass(frozen=True)
class AbstentionConfig:
    """Thresholds and selective-guarantee targets for the Mondrian abstention gate."""

    accept_threshold: float = 0.65
    reject_threshold: float = 0.25
    target_risk: float = 0.05
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if not 0.0 <= self.reject_threshold < self.accept_threshold <= 1.0:
            raise ValueError(
                "abstention thresholds must satisfy 0 <= reject_threshold < accept_threshold <= 1 "
                f"(got reject={self.reject_threshold}, accept={self.accept_threshold})"
            )
        if not 0.0 < self.target_risk < 1.0:
            raise ValueError(f"target_risk must be in (0, 1), got {self.target_risk}")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(f"confidence must be in (0, 1), got {self.confidence}")


class AbstentionDecision(StrEnum):
    """Three-way Mondrian selective-prediction action."""

    ACCEPT_LOCAL = "ACCEPT_LOCAL"
    AMBIGUOUS_VERIFY = "AMBIGUOUS_VERIFY"
    REJECT_ESCALATE = "REJECT_ESCALATE"


@dataclass(frozen=True)
class QppFeatureVector:
    """20 cross-channel Query Performance Prediction (QPP) score-shape features."""

    values: tuple[float, ...]
    feature_names: tuple[str, ...] = QPP_FEATURE_NAMES

    def __post_init__(self) -> None:
        if len(self.values) != len(self.feature_names):
            raise ValueError(f"expected {len(self.feature_names)} QPP features, got {len(self.values)}")
        if any(not math.isfinite(v) for v in self.values):
            raise ValueError("all QPP features must be finite floats")

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.feature_names, self.values, strict=True))

    def get(self, name: str) -> float:
        idx = self.feature_names.index(name)
        return self.values[idx]


@dataclass(frozen=True)
class AbstentionEnvelope:
    """Typed abstention decision returned alongside retrieval hits."""

    decision: AbstentionDecision
    confidence_score: float
    corpus: str
    risk_upper_bound: float | None
    n_directive: str | None
    qpp_features: dict[str, float]
    reason: str
    stage2_score: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision.value,
            "confidence_score": self.confidence_score,
            "corpus": self.corpus,
            "risk_upper_bound": self.risk_upper_bound,
            "n_directive": self.n_directive,
            "qpp_features": dict(self.qpp_features),
            "reason": self.reason,
            "stage2_score": self.stage2_score,
        }


@dataclass(frozen=True)
class CalibrationObservation:
    """One labeled retrieval trial for Mondrian per-corpus SGR threshold calibration."""

    corpus: str
    score: float
    sufficient: bool


@dataclass(frozen=True)
class MondrianCorpusThreshold:
    """Calibrated per-corpus accept/reject thresholds with exact Clopper-Pearson SGR bound."""

    corpus: str
    accept_threshold: float
    reject_threshold: float
    bound: MondrianSliceBound


@dataclass(frozen=True)
class MondrianCalibrationProfile:
    """Per-corpus calibrated selective-guarantee thresholds."""

    target_risk: float
    confidence: float
    by_corpus: Mapping[str, MondrianCorpusThreshold]

    def threshold_for(self, corpus: str, fallback: AbstentionConfig) -> tuple[float, float, float | None]:
        entry = self.by_corpus.get(corpus)
        if entry is None:
            return fallback.accept_threshold, fallback.reject_threshold, None
        return entry.accept_threshold, entry.reject_threshold, entry.bound.risk_upper_bound


QppScorerFn = Callable[[QppFeatureVector], float]
Stage2VerifierFn = Callable[[str, Sequence[str]], float]


def _mean_std(vals: Sequence[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    return mean, math.sqrt(max(0.0, var))


def _normalized_entropy(vals: Sequence[float]) -> float:
    if len(vals) <= 1:
        return 0.0
    top = max(vals)
    weights = [math.exp(v - top) for v in vals]
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    probs = [w / total for w in weights]
    ent = -sum(p * math.log(p) for p in probs if p > 0.0)
    return ent / math.log(len(vals))


def _safe_sorted_desc(vals: Sequence[float]) -> list[float]:
    return sorted((float(v) for v in vals if math.isfinite(float(v))), reverse=True)


def _top_pair(desc: Sequence[float]) -> tuple[float, float]:
    top1 = desc[0] if desc else 0.0
    top2 = desc[1] if len(desc) > 1 else 0.0
    return top1, top2


def _rerank_shape_features(r_desc: Sequence[float]) -> tuple[float, float, float, float, float, float, float, float]:
    r_top1, r_top2 = _top_pair(r_desc)
    r_fifth = r_desc[min(4, len(r_desc) - 1)] if r_desc else 0.0
    r_top5 = r_desc[:5]
    r_mean5, r_std5 = _mean_std(r_top5)
    r_ent5 = _normalized_entropy(r_top5)
    r_above_half = (sum(1 for s in r_desc if s >= 0.5) / len(r_desc)) if r_desc else 0.0
    return (r_top1, r_top2, r_top1 - r_top2, r_top1 - r_fifth, r_mean5, r_std5, r_ent5, r_above_half)


def _channel_agreement(
    dense_ids: Sequence[str],
    lexical_ids: Sequence[str],
    top1_id: str | None,
) -> tuple[float, float, float]:
    l_ratio = min(1.0, len(lexical_ids) / max(1, len(dense_ids))) if lexical_ids else 0.0
    d_set = set(dense_ids[:10])
    l_set = set(lexical_ids[:10])
    union = d_set | l_set
    jaccard = (len(d_set & l_set) / len(union)) if union else 0.0
    lead_id = top1_id if top1_id is not None else (dense_ids[0] if dense_ids else None)
    both_channels = 1.0 if (lead_id is not None and lead_id in d_set and lead_id in l_set) else 0.0
    return l_ratio, jaccard, both_channels


def extract_qpp_features(
    query: str,
    *,
    terms: str = "",
    dense_scores: Sequence[float] = (),
    lexical_scores: Sequence[float] = (),
    fused_scores: Sequence[float] = (),
    rerank_scores: Sequence[float] = (),
    dense_ids: Sequence[str] = (),
    lexical_ids: Sequence[str] = (),
    top1_id: str | None = None,
    top1_text: str = "",
) -> QppFeatureVector:
    """Extract the 20 cross-channel QPP score-shape features for Stage-1 abstention."""
    r_desc = _safe_sorted_desc(rerank_scores)
    d_desc = _safe_sorted_desc(dense_scores)
    l_desc = _safe_sorted_desc(lexical_scores)
    f_desc = _safe_sorted_desc(fused_scores)

    rerank_feats = _rerank_shape_features(r_desc)
    d_top1, d_top2 = _top_pair(d_desc)
    d_mean5, d_std5 = _mean_std(d_desc[:5])
    l_top1, l_top2 = _top_pair(l_desc)
    f_top1, f_top2 = _top_pair(f_desc)
    l_ratio, jaccard, both_channels = _channel_agreement(dense_ids, lexical_ids, top1_id)

    q_tokens = content_tokens(f"{query} {terms}")
    p_tokens = content_tokens(top1_text) if top1_text else set()
    coverage = (len(q_tokens & p_tokens) / len(q_tokens)) if q_tokens and p_tokens else 0.0

    raw = (
        *rerank_feats,
        d_top1,
        d_top1 - d_top2,
        d_mean5,
        d_std5,
        l_top1,
        l_top1 - l_top2,
        l_ratio,
        jaccard,
        both_channels,
        f_top1,
        f_top1 - f_top2,
        coverage,
    )
    return QppFeatureVector(values=tuple(round(v, 6) for v in raw))


def default_qpp_sufficiency_score(features: QppFeatureVector) -> float:
    """Deterministic Stage-1 heuristic combining rerank peak, gap, cross-channel agreement, and term coverage.

    Replaces raw single-channel thresholding with a bounded `[0, 1]` score that penalizes near-domain
    holes (high dense similarity with missing query terms or flat top-k score distributions).
    """
    f = features.as_dict()
    peak = f["rerank_top1"] if f["rerank_top1"] > 0.0 else max(0.0, min(1.0, f["dense_top1"]))
    gap = max(0.0, min(1.0, f["rerank_gap_1_2"] if f["rerank_top1"] > 0.0 else f["dense_gap_1_2"]))
    agreement = 0.5 * f["channel_jaccard_top10"] + 0.5 * f["top1_in_both_channels"]
    coverage = f["query_term_coverage_top1"]
    score = 0.45 * max(0.0, min(1.0, peak)) + 0.25 * coverage + 0.20 * agreement + 0.10 * gap
    return round(max(0.0, min(1.0, score)), 6)


def _build_slice_bound(
    corpus: str,
    n_acc: int,
    n_err: int,
    *,
    confidence: float,
) -> MondrianSliceBound:
    return MondrianSliceBound(
        slice_name=corpus,
        n_accepted=n_acc,
        n_errors=n_err,
        empirical_risk=round(n_err / n_acc, 6) if n_acc else None,
        risk_upper_bound=clopper_pearson_upper(n_err, n_acc, confidence=confidence),
        confidence=confidence,
    )


def _bound_exceeds_target(
    n_acc: int,
    n_err: int,
    *,
    target_risk: float,
    confidence: float,
) -> bool:
    """Fast sound pre-check proving Clopper-Pearson U_conf(n_err, n_acc) > target_risk."""
    if n_acc == 0:
        return True
    if confidence >= 0.5 and (n_err / n_acc) > target_risk:
        return True
    if n_err > 0 and target_risk + 1e-6 < 1.0:
        return binom_cdf(n_err, n_acc, target_risk + 1e-6) > (1.0 - confidence)
    return False


def _find_sgr_accept_threshold(
    rows: Sequence[CalibrationObservation],
    *,
    target_risk: float,
    confidence: float,
    fallback_accept: float,
) -> tuple[float, MondrianSliceBound]:
    corpus = rows[0].corpus
    ordered = sorted(rows, key=lambda r: r.score)
    n_total = len(ordered)
    n_acc = n_total
    n_err = sum(1 for r in ordered if not r.sufficient)
    candidates = sorted({round(r.score, 6) for r in ordered})

    pos = 0
    for thr in candidates:
        while pos < n_total and ordered[pos].score < thr:
            n_acc -= 1
            if not ordered[pos].sufficient:
                n_err -= 1
            pos += 1
        if _bound_exceeds_target(n_acc, n_err, target_risk=target_risk, confidence=confidence):
            continue
        bound = _build_slice_bound(corpus, n_acc, n_err, confidence=confidence)
        if bound.risk_upper_bound is not None and bound.risk_upper_bound <= target_risk:
            return thr, bound

    # Fail-closed when no threshold achieves the target SGR bound on finite calibration data.
    fb_acc = sum(1 for r in ordered if r.score >= fallback_accept)
    fb_err = sum(1 for r in ordered if r.score >= fallback_accept and not r.sufficient)
    fallback_bound = _build_slice_bound(corpus, fb_acc, fb_err, confidence=confidence)
    chosen = max(fallback_accept, max(candidates) + 1e-6) if candidates else fallback_accept
    return min(1.0, chosen), fallback_bound


def _compute_reject_threshold(
    rows: Sequence[CalibrationObservation],
    chosen_threshold: float,
    fallback_reject: float,
) -> float:
    neg_scores = sorted(r.score for r in rows if not r.sufficient)
    if not neg_scores:
        return max(0.0, min(fallback_reject, chosen_threshold - 1e-3))
    median_neg = neg_scores[len(neg_scores) // 2]
    return max(0.0, min(chosen_threshold - 1e-3, median_neg))


def calibrate_mondrian_gate(
    observations: Sequence[CalibrationObservation],
    *,
    target_risk: float = 0.05,
    confidence: float = 0.95,
    fallback_accept: float = 0.65,
    fallback_reject: float = 0.25,
) -> MondrianCalibrationProfile:
    """Calibrate per-corpus accept thresholds whose Clopper-Pearson SGR upper bound satisfies `target_risk`."""
    if not 0.0 < target_risk < 1.0:
        raise ValueError(f"target_risk must be in (0, 1), got {target_risk}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    by_corpus_obs: dict[str, list[CalibrationObservation]] = {}
    for obs in observations:
        by_corpus_obs.setdefault(obs.corpus, []).append(obs)

    thresholds: dict[str, MondrianCorpusThreshold] = {}
    for corpus, rows in sorted(by_corpus_obs.items()):
        chosen_threshold, chosen_bound = _find_sgr_accept_threshold(
            rows,
            target_risk=target_risk,
            confidence=confidence,
            fallback_accept=fallback_accept,
        )
        reject_thr = _compute_reject_threshold(rows, chosen_threshold, fallback_reject)
        thresholds[corpus] = MondrianCorpusThreshold(
            corpus=corpus,
            accept_threshold=round(chosen_threshold, 6),
            reject_threshold=round(reject_thr, 6),
            bound=chosen_bound,
        )

    return MondrianCalibrationProfile(
        target_risk=target_risk,
        confidence=confidence,
        by_corpus=thresholds,
    )


class MondrianAbstentionGate:
    """Two-stage calibrated abstention cascade emitting typed `N-directive` refusal envelopes."""

    def __init__(
        self,
        config: AbstentionConfig | None = None,
        *,
        calibration: MondrianCalibrationProfile | None = None,
        scorer: QppScorerFn = default_qpp_sufficiency_score,
        stage2_verifier: Stage2VerifierFn | None = None,
    ) -> None:
        self._config = AbstentionConfig() if config is None else config
        self._calibration = calibration
        self._scorer = scorer
        self._stage2_verifier = stage2_verifier

    def evaluate(
        self,
        corpus: str,
        features: QppFeatureVector,
        *,
        query: str = "",
        candidate_texts: Sequence[str] = (),
        has_hits: bool = True,
    ) -> AbstentionEnvelope:
        """Route a retrieval batch to `ACCEPT_LOCAL`, `AMBIGUOUS_VERIFY`, or `REJECT_ESCALATE`."""
        feat_dict = features.as_dict()
        accept_thr, reject_thr, risk_upper = (
            self._calibration.threshold_for(corpus, self._config)
            if self._calibration is not None
            else (self._config.accept_threshold, self._config.reject_threshold, None)
        )
        if not has_hits:
            return AbstentionEnvelope(
                decision=AbstentionDecision.REJECT_ESCALATE,
                confidence_score=0.0,
                corpus=corpus,
                risk_upper_bound=risk_upper,
                n_directive=N_DIRECTIVE_REJECT,
                qpp_features=feat_dict,
                reason="no retrieval candidates returned",
            )

        stage1 = max(0.0, min(1.0, float(self._scorer(features))))
        if stage1 >= accept_thr:
            return AbstentionEnvelope(
                decision=AbstentionDecision.ACCEPT_LOCAL,
                confidence_score=round(stage1, 6),
                corpus=corpus,
                risk_upper_bound=risk_upper,
                n_directive=None,
                qpp_features=feat_dict,
                reason=f"stage1 score {stage1:.3f} >= accept threshold {accept_thr:.3f}",
            )
        if stage1 <= reject_thr:
            return AbstentionEnvelope(
                decision=AbstentionDecision.REJECT_ESCALATE,
                confidence_score=round(stage1, 6),
                corpus=corpus,
                risk_upper_bound=risk_upper,
                n_directive=N_DIRECTIVE_REJECT,
                qpp_features=feat_dict,
                reason=f"stage1 score {stage1:.3f} <= reject threshold {reject_thr:.3f}",
            )

        stage2_score: float | None = None
        if self._stage2_verifier is not None and candidate_texts:
            stage2_score = round(max(0.0, min(1.0, float(self._stage2_verifier(query, candidate_texts)))), 6)
            if stage2_score >= accept_thr:
                return AbstentionEnvelope(
                    decision=AbstentionDecision.ACCEPT_LOCAL,
                    confidence_score=stage2_score,
                    corpus=corpus,
                    risk_upper_bound=risk_upper,
                    n_directive=None,
                    qpp_features=feat_dict,
                    reason=f"stage2 verifier promoted ambiguous query ({stage2_score:.3f} >= {accept_thr:.3f})",
                    stage2_score=stage2_score,
                )
            if stage2_score <= reject_thr:
                return AbstentionEnvelope(
                    decision=AbstentionDecision.REJECT_ESCALATE,
                    confidence_score=stage2_score,
                    corpus=corpus,
                    risk_upper_bound=risk_upper,
                    n_directive=N_DIRECTIVE_REJECT,
                    qpp_features=feat_dict,
                    reason=f"stage2 verifier rejected ambiguous query ({stage2_score:.3f} <= {reject_thr:.3f})",
                    stage2_score=stage2_score,
                )

        return AbstentionEnvelope(
            decision=AbstentionDecision.AMBIGUOUS_VERIFY,
            confidence_score=round(stage1 if stage2_score is None else stage2_score, 6),
            corpus=corpus,
            risk_upper_bound=risk_upper,
            n_directive=N_DIRECTIVE_AMBIGUOUS,
            qpp_features=feat_dict,
            reason=f"ambiguous band ({reject_thr:.3f} < score < {accept_thr:.3f})",
            stage2_score=stage2_score,
        )
