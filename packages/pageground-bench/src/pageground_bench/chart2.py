"""Local Chart 2 (Calibrated Abstention Cascade) runner and JSON/SVG/Markdown preview renderer."""

from __future__ import annotations

import html
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from pageground_core.abstention import (
    QPP_FEATURE_NAMES,
    AbstentionConfig,
    AbstentionDecision,
    CalibrationObservation,
    MondrianAbstentionGate,
    MondrianCalibrationProfile,
    QppFeatureVector,
    QppScorerFn,
    Stage2VerifierFn,
    calibrate_mondrian_gate,
    content_tokens,
    default_qpp_sufficiency_score,
    extract_qpp_features,
)
from pageground_core.corpus import load_parquet_corpus
from pageground_core.reliability import (
    CalibrationReport,
    MondrianSliceBound,
    clopper_pearson_upper,
    evaluate_calibration,
    mondrian_sgr_bounds,
)
from pageground_core.retrieval import ChunkSearchHit, FusionParams, MultiChannelRetrieval, ParquetChunkIndex
from pageground_core.schema import BenchTask, load_tasks_file

_QUERY_BOILERPLATE: Final[frozenset[str]] = frozenset(
    {
        "abstain",
        "answer",
        "citations",
        "cite",
        "corpus",
        "define",
        "describe",
        "docs",
        "document",
        "explain",
        "fact",
        "check",
        "grounding",
        "json",
        "keys",
        "local",
        "page",
        "papers",
        "books",
        "quote",
        "return",
        "section",
        "specify",
        "verbatim",
    }
)


@dataclass(frozen=True)
class ArmMetrics:
    """Calibration, discrimination, and selective-risk summary for one Chart 2 operating arm."""

    arm_name: str
    description: str
    calibration: CalibrationReport
    mean_latency_ms: float
    accept_count: int
    ambiguous_count: int
    reject_count: int
    accepted_error_count: int
    accepted_risk_u95: float | None
    stage2_invocation_rate: float
    roc_points: tuple[tuple[float, float], ...]
    mondrian_bounds: tuple[MondrianSliceBound, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "arm_name": self.arm_name,
            "description": self.description,
            "calibration": self.calibration.to_dict(),
            "mean_latency_ms": self.mean_latency_ms,
            "accept_count": self.accept_count,
            "ambiguous_count": self.ambiguous_count,
            "reject_count": self.reject_count,
            "accepted_error_count": self.accepted_error_count,
            "accepted_risk_u95": self.accepted_risk_u95,
            "stage2_invocation_rate": self.stage2_invocation_rate,
            "roc_points": [[fpr, tpr] for fpr, tpr in self.roc_points],
            "mondrian_bounds": [b.to_dict() for b in self.mondrian_bounds],
        }


@dataclass(frozen=True)
class ItemDiagnostic:
    """Per-item Chart 2 prediction trace for worst-failure inspection."""

    task_id: str
    suite: str
    split: str
    corpus: str
    present: bool
    raw_score: float
    platt_score: float
    qpp_heuristic_score: float
    stage1_qpp_score: float
    cascade_score: float
    cascade_decision: str
    stage2_invoked: bool
    n_directive: str | None
    top1_doc: str
    top1_page: int
    prompt: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Chart2Report:
    """Full Chart 2 scaffold evaluation report across CV, holdout, and abstention-only slices."""

    corpus_dir: str
    scaffold_path: str
    status: str
    human_verified: bool
    retrieval_backend: str
    n_total: int
    n_present: int
    n_absent: int
    n_dev: int
    n_holdout: int
    cv_arms: tuple[ArmMetrics, ...]
    holdout_arms: tuple[ArmMetrics, ...]
    abstention_only_arms: tuple[ArmMetrics, ...]
    items: tuple[ItemDiagnostic, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "corpus_dir": self.corpus_dir,
            "scaffold_path": self.scaffold_path,
            "status": self.status,
            "human_verified": self.human_verified,
            "retrieval_backend": self.retrieval_backend,
            "n_total": self.n_total,
            "n_present": self.n_present,
            "n_absent": self.n_absent,
            "n_dev": self.n_dev,
            "n_holdout": self.n_holdout,
            "cv_arms": [a.to_dict() for a in self.cv_arms],
            "holdout_arms": [a.to_dict() for a in self.holdout_arms],
            "abstention_only_arms": [a.to_dict() for a in self.abstention_only_arms],
            "items": [it.to_dict() for it in self.items],
        }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(50.0, x))
        return 1.0 / (1.0 + z)
    z = math.exp(max(-50.0, x))
    return z / (1.0 + z)


def _query_content_terms(query: str) -> set[str]:
    raw = content_tokens(query)
    filtered = {tok for tok in raw if tok not in _QUERY_BOILERPLATE}
    return filtered or raw


def _baseline_reranker_proxy(query: str, candidates: Sequence[ChunkSearchHit]) -> list[float]:
    """Zero-GPU baseline pair scorer modeling a cross-encoder sensitive to topical overlap."""
    q_terms = _query_content_terms(query)
    q_stems = {t[:4] for t in q_terms if len(t) >= 4}
    scores: list[float] = []
    for hit in candidates:
        p_terms = content_tokens(f"{hit.title} {hit.text}")
        p_stems = {t[:4] for t in p_terms if len(t) >= 4}
        stem_cov = (len(q_stems & p_stems) / len(q_stems)) if q_stems else 0.0
        exact_cov = (len(q_terms & p_terms) / len(q_terms)) if q_terms else 0.0
        # Near-domain topical overlap boosts stem_cov + dense score even when core entities are absent.
        raw_signal = 0.55 * stem_cov + 0.30 * exact_cov + 0.15 * min(1.0, max(0.0, hit.score))
        scores.append(round(_sigmoid(6.0 * raw_signal - 1.6), 6))
    return scores


def _best_sentence_coverage(text: str, weights: dict[str, float], total_w: float) -> float:
    best = 0.0
    for sent in text.replace("\n", ". ").split("."):
        cleaned = sent.strip()
        if not cleaned:
            continue
        s_toks = content_tokens(cleaned)
        sc = sum(w for tok, w in weights.items() if tok in s_toks) / total_w
        if sc > best:
            best = sc
    return best


def build_contrastive_stage2_verifier(
    corpus_texts: Sequence[str],
    *,
    sharpness: float = 7.0,
    offset: float = 3.0,
) -> Stage2VerifierFn:
    """Build a deterministic zero-GPU Stage-2 set-level contrastive evidence-sufficiency verifier.

    Computes corpus-IDF rare-entity grounding across the top-k candidate set (supporting multi-doc
    syntopical and multi-claim factcheck queries) plus best single-passage sentence co-occurrence.
    Rare or OOV query entities in near-domain corpus holes carry high IDF weight and remain
    unmatched across the entire retrieved candidate set.
    """
    n_docs = max(1, len(corpus_texts))
    df: dict[str, int] = defaultdict(int)
    for txt in corpus_texts:
        for tok in content_tokens(txt):
            df[tok] += 1
    max_idf = math.log(1.0 + n_docs)

    def _idf(tok: str) -> float:
        freq = df.get(tok, 0)
        if freq == 0:
            return max_idf * 1.4
        return math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))

    def _verify(query: str, candidate_texts: Sequence[str]) -> float:
        q_terms = _query_content_terms(query)
        if not q_terms or not candidate_texts:
            return 0.0
        weights = {tok: _idf(tok) for tok in q_terms}
        total_w = sum(weights.values()) or 1.0
        anchors = sorted(q_terms, key=lambda t: (-weights[t], t))[:4]
        anchor_w = sum(weights[t] for t in anchors) or 1.0

        union_toks: set[str] = set()
        best_passage_cov = 0.0
        best_sent_cov = 0.0
        for text in candidate_texts[:5]:
            p_toks = content_tokens(text)
            union_toks.update(p_toks)
            best_passage_cov = max(best_passage_cov, sum(w for tok, w in weights.items() if tok in p_toks) / total_w)
            best_sent_cov = max(best_sent_cov, _best_sentence_coverage(text, weights, total_w))

        set_idf_cov = sum(w for tok, w in weights.items() if tok in union_toks) / total_w
        set_anchor_cov = sum(weights[t] for t in anchors if t in union_toks) / anchor_w
        combined = 0.40 * set_idf_cov + 0.35 * set_anchor_cov + 0.15 * best_passage_cov + 0.10 * best_sent_cov
        return round(_sigmoid(sharpness * combined - offset), 6)

    return _verify


def _fit_platt_1d(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    lr: float = 0.25,
    steps: int = 400,
) -> tuple[float, float]:
    """Fit strictly monotonic 1D Platt scaling (`a > 0`) via L2-regularized gradient descent."""
    a, b = 1.0, 0.0
    n = max(1, len(scores))
    l2 = 1e-3
    for _ in range(steps):
        ga = 0.0
        gb = 0.0
        for x, y in zip(scores, labels, strict=True):
            p = _sigmoid(a * x + b)
            err = p - (1.0 if y else 0.0)
            ga += err * x
            gb += err
        a = max(1e-3, a - lr * (ga / n + l2 * (a - 1.0)))
        b -= lr * (gb / n + l2 * b)
    return a, b


def _fit_logistic_nd(
    xs: Sequence[Sequence[float]],
    labels: Sequence[bool],
    *,
    l2: float = 0.25,
    lr: float = 0.15,
    steps: int = 500,
) -> tuple[list[float], list[float], list[float], float]:
    """Fit standardized L2-regularized logistic regression in pure Python (deterministic, zero deps)."""
    n = len(xs)
    dim = len(xs[0]) if n else 0
    means = [sum(row[j] for row in xs) / max(1, n) for j in range(dim)]
    stds = [math.sqrt(sum((row[j] - means[j]) ** 2 for row in xs) / max(1, n)) or 1.0 for j in range(dim)]
    z_rows = [[(row[j] - means[j]) / stds[j] for j in range(dim)] for row in xs]
    weights = [0.0] * dim
    bias = 0.0
    for _ in range(steps):
        grads = [0.0] * dim
        gb = 0.0
        for row, y in zip(z_rows, labels, strict=True):
            logit = bias + sum(w * v for w, v in zip(weights, row, strict=True))
            err = _sigmoid(logit) - (1.0 if y else 0.0)
            gb += err
            for j in range(dim):
                grads[j] += err * row[j]
        for j in range(dim):
            weights[j] -= lr * (grads[j] / max(1, n) + l2 * weights[j])
        bias -= lr * (gb / max(1, n))
    return means, stds, weights, bias


def _predict_logistic_nd(
    x: Sequence[float],
    means: Sequence[float],
    stds: Sequence[float],
    weights: Sequence[float],
    bias: float,
) -> float:
    logit = bias + sum(w * ((v - m) / s) for v, m, s, w in zip(x, means, stds, weights, strict=True))
    return round(_sigmoid(logit), 6)


def _compute_roc_points(probs: Sequence[float], labels: Sequence[bool]) -> tuple[tuple[float, float], ...]:
    n_pos = sum(1 for y in labels if y)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return ((0.0, 0.0), (1.0, 1.0))
    thresholds = sorted(set(probs), reverse=True)
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for thr in thresholds:
        tp = sum(1 for p, y in zip(probs, labels, strict=True) if y and p >= thr)
        fp = sum(1 for p, y in zip(probs, labels, strict=True) if (not y) and p >= thr)
        pts.append((round(fp / n_neg, 4), round(tp / n_pos, 4)))
    if pts[-1] != (1.0, 1.0):
        pts.append((1.0, 1.0))
    return tuple(pts)


@dataclass(frozen=True)
class _ExtractedItem:
    task: BenchTask
    corpus: str
    present: bool
    retrieval: MultiChannelRetrieval
    qpp: QppFeatureVector
    raw_score: float
    qpp_heuristic: float
    stage2_score: float
    retrieval_ms: float
    stage2_ms: float


def _extract_corpus_features(
    tasks: Sequence[BenchTask],
    index: ParquetChunkIndex,
    verifier: Stage2VerifierFn,
    *,
    k: int = 5,
) -> list[_ExtractedItem]:
    fusion = FusionParams(alpha=0.45, lam=0.5, kappa=60.0)
    out: list[_ExtractedItem] = []
    for task in tasks:
        corpus = str(task.metadata.get("corpus") or "docs")
        present = not (task.suite == "abstention" and bool(task.expected.get("absent", False)))
        t0 = time.perf_counter()
        ret = index.search_hybrid(
            task.prompt,
            corpus=corpus,
            k=k,
            pool_k=20,
            fusion=fusion,
            pair_scorer=_baseline_reranker_proxy,
        )
        lead = ret.ranked_hits[0] if ret.ranked_hits else None
        qpp = extract_qpp_features(
            task.prompt,
            dense_scores=[h.score for h in ret.dense_hits],
            lexical_scores=[h.score for h in ret.lexical_hits],
            fused_scores=[c.fused_score for c in ret.fused_hits],
            rerank_scores=ret.rerank_scores,
            dense_ids=[h.chunk_id for h in ret.dense_hits],
            lexical_ids=[h.chunk_id for h in ret.lexical_hits],
            top1_id=lead.chunk_id if lead is not None else None,
            top1_text=lead.text if lead is not None else "",
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        raw_score = max(ret.rerank_scores) if ret.rerank_scores else 0.0
        qpp_h = default_qpp_sufficiency_score(qpp)

        t1 = time.perf_counter()
        s2_candidates = [f"{h.document_id} {h.title}. {h.text}" for h in ret.ranked_hits]
        s2 = verifier(task.prompt, s2_candidates)
        stage2_ms = (time.perf_counter() - t1) * 1000.0

        out.append(
            _ExtractedItem(
                task=task,
                corpus=corpus,
                present=present,
                retrieval=ret,
                qpp=qpp,
                raw_score=round(raw_score, 6),
                qpp_heuristic=qpp_h,
                stage2_score=round(s2, 6),
                retrieval_ms=retrieval_ms,
                stage2_ms=stage2_ms,
            )
        )
    return out


def _stratified_folds(items: Sequence[_ExtractedItem], n_folds: int = 5) -> list[int]:
    """Assign deterministic stratified fold IDs preserving `(corpus, present)` proportions."""
    buckets: dict[tuple[str, bool], list[int]] = defaultdict(list)
    for idx, it in enumerate(items):
        buckets[(it.corpus, it.present)].append(idx)
    fold_of = [0] * len(items)
    for key in sorted(buckets):
        for pos, idx in enumerate(buckets[key]):
            fold_of[idx] = pos % n_folds
    return fold_of


def _summarize_arm(
    arm_name: str,
    description: str,
    probs: Sequence[float],
    labels: Sequence[bool],
    corpora: Sequence[str],
    decisions: Sequence[AbstentionDecision],
    latencies_ms: Sequence[float],
    stage2_flags: Sequence[bool],
    *,
    confidence: float = 0.95,
) -> ArmMetrics:
    cal = evaluate_calibration(probs, labels)
    accepted = [d is AbstentionDecision.ACCEPT_LOCAL for d in decisions]
    errors = [not y for y in labels]
    bounds = tuple(mondrian_sgr_bounds(corpora, accepted, errors, confidence=confidence))
    n_acc = sum(1 for a in accepted if a)
    n_amb = sum(1 for d in decisions if d is AbstentionDecision.AMBIGUOUS_VERIFY)
    n_rej = sum(1 for d in decisions if d is AbstentionDecision.REJECT_ESCALATE)
    n_err = sum(1 for a, e in zip(accepted, errors, strict=True) if a and e)
    mean_ms = round(sum(latencies_ms) / max(1, len(latencies_ms)), 3)
    s2_rate = round(sum(1 for f in stage2_flags if f) / max(1, len(stage2_flags)), 4)
    return ArmMetrics(
        arm_name=arm_name,
        description=description,
        calibration=cal,
        mean_latency_ms=mean_ms,
        accept_count=n_acc,
        ambiguous_count=n_amb,
        reject_count=n_rej,
        accepted_error_count=n_err,
        accepted_risk_u95=clopper_pearson_upper(n_err, n_acc, confidence=confidence),
        stage2_invocation_rate=s2_rate,
        roc_points=_compute_roc_points(probs, labels),
        mondrian_bounds=bounds,
    )


@dataclass(frozen=True)
class _SplitModels:
    platt_a: float
    platt_b: float
    qpp_scorer: QppScorerFn
    combine_s1_s2: Callable[[float, float], float]
    cfg: AbstentionConfig
    profile: MondrianCalibrationProfile
    profile_s2: MondrianCalibrationProfile
    stage1_gate: MondrianAbstentionGate


@dataclass(frozen=True)
class _SplitPredictions:
    platt_probs: tuple[float, ...]
    stage1_probs: tuple[float, ...]
    cascade_probs: tuple[float, ...]
    full_s2_probs: tuple[float, ...]
    stage1_decisions: tuple[AbstentionDecision, ...]
    cascade_decisions: tuple[AbstentionDecision, ...]
    full_s2_decisions: tuple[AbstentionDecision, ...]
    s2_invoked: tuple[bool, ...]
    n_directives: tuple[str | None, ...]

    def select(self, indices: Sequence[int]) -> _SplitPredictions:
        return _SplitPredictions(
            platt_probs=tuple(self.platt_probs[i] for i in indices),
            stage1_probs=tuple(self.stage1_probs[i] for i in indices),
            cascade_probs=tuple(self.cascade_probs[i] for i in indices),
            full_s2_probs=tuple(self.full_s2_probs[i] for i in indices),
            stage1_decisions=tuple(self.stage1_decisions[i] for i in indices),
            cascade_decisions=tuple(self.cascade_decisions[i] for i in indices),
            full_s2_decisions=tuple(self.full_s2_decisions[i] for i in indices),
            s2_invoked=tuple(self.s2_invoked[i] for i in indices),
            n_directives=tuple(self.n_directives[i] for i in indices),
        )


def _fit_split_models(
    train_items: Sequence[_ExtractedItem],
    *,
    target_risk: float,
    confidence: float,
) -> _SplitModels:
    tr_y = [it.present for it in train_items]
    platt_a, platt_b = _fit_platt_1d([it.raw_score for it in train_items], tr_y)
    means, stds, weights, bias = _fit_logistic_nd([it.qpp.values for it in train_items], tr_y)

    def _qpp_scorer(vec: QppFeatureVector) -> float:
        return _predict_logistic_nd(vec.values, means, stds, weights, bias)

    tr_s1 = [_qpp_scorer(it.qpp) for it in train_items]
    tr_comb_x = [[s1, it.stage2_score] for s1, it in zip(tr_s1, train_items, strict=True)]
    c_means, c_stds, c_weights, c_bias = _fit_logistic_nd(tr_comb_x, tr_y, l2=0.15)

    def _combine_s1_s2(s1_val: float, s2_val: float) -> float:
        return _predict_logistic_nd([s1_val, s2_val], c_means, c_stds, c_weights, c_bias)

    profile = calibrate_mondrian_gate(
        [
            CalibrationObservation(corpus=it.corpus, score=s1_val, sufficient=it.present)
            for it, s1_val in zip(train_items, tr_s1, strict=True)
        ],
        target_risk=target_risk,
        confidence=confidence,
        fallback_accept=0.72,
        fallback_reject=0.25,
    )
    profile_s2 = calibrate_mondrian_gate(
        [
            CalibrationObservation(
                corpus=it.corpus, score=_combine_s1_s2(s1_val, it.stage2_score), sufficient=it.present
            )
            for it, s1_val in zip(train_items, tr_s1, strict=True)
        ],
        target_risk=target_risk,
        confidence=confidence,
        fallback_accept=0.72,
        fallback_reject=0.25,
    )
    cfg = AbstentionConfig(accept_threshold=0.72, reject_threshold=0.25, target_risk=target_risk, confidence=confidence)
    stage1_gate = MondrianAbstentionGate(cfg, calibration=profile, scorer=_qpp_scorer)
    return _SplitModels(
        platt_a=platt_a,
        platt_b=platt_b,
        qpp_scorer=_qpp_scorer,
        combine_s1_s2=_combine_s1_s2,
        cfg=cfg,
        profile=profile,
        profile_s2=profile_s2,
        stage1_gate=stage1_gate,
    )


def _threshold_decision(score: float, *, has_hits: bool, accept: float, reject: float) -> AbstentionDecision:
    if not has_hits or score <= reject:
        return AbstentionDecision.REJECT_ESCALATE
    if score >= accept:
        return AbstentionDecision.ACCEPT_LOCAL
    return AbstentionDecision.AMBIGUOUS_VERIFY


def _evaluate_split_pair(
    train_items: Sequence[_ExtractedItem],
    eval_items: Sequence[_ExtractedItem],
    *,
    target_risk: float = 0.20,
    confidence: float = 0.95,
) -> _SplitPredictions:
    """Fit Platt, Stage-1 20-feature QPP, Stage-2 combiner, and Mondrian SGR strictly on `train_items`."""
    models = _fit_split_models(train_items, target_risk=target_risk, confidence=confidence)
    platt_probs: list[float] = []
    stage1_probs: list[float] = []
    cascade_probs: list[float] = []
    full_s2_probs: list[float] = []
    stage1_decisions: list[AbstentionDecision] = []
    cascade_decisions: list[AbstentionDecision] = []
    full_s2_decisions: list[AbstentionDecision] = []
    s2_invoked: list[bool] = []
    n_directives: list[str | None] = []

    for it in eval_items:
        platt_probs.append(round(_sigmoid(models.platt_a * it.raw_score + models.platt_b), 6))
        s1_prob = models.qpp_scorer(it.qpp)
        stage1_probs.append(s1_prob)
        combined_prob = models.combine_s1_s2(s1_prob, it.stage2_score)
        full_s2_probs.append(combined_prob)
        has_hits = bool(it.retrieval.ranked_hits)
        env1 = models.stage1_gate.evaluate(it.corpus, it.qpp, query=it.task.prompt, has_hits=has_hits)
        stage1_decisions.append(env1.decision)

        s2_accept, s2_reject, _ = models.profile_s2.threshold_for(it.corpus, models.cfg)
        full_s2_decisions.append(
            _threshold_decision(combined_prob, has_hits=has_hits, accept=s2_accept, reject=s2_reject)
        )

        if has_hits and env1.decision is AbstentionDecision.AMBIGUOUS_VERIFY:
            s2_invoked.append(True)
            gate2 = MondrianAbstentionGate(
                models.cfg,
                calibration=models.profile,
                scorer=models.qpp_scorer,
                stage2_verifier=lambda _q, _txts, val=combined_prob: val,
            )
            env2 = gate2.evaluate(
                it.corpus,
                it.qpp,
                query=it.task.prompt,
                candidate_texts=[f"{h.document_id} {h.title}. {h.text}" for h in it.retrieval.ranked_hits],
                has_hits=True,
            )
            cascade_probs.append(combined_prob)
            cascade_decisions.append(env2.decision)
            n_directives.append(env2.n_directive)
        else:
            s2_invoked.append(False)
            cascade_probs.append(s1_prob)
            cascade_decisions.append(env1.decision)
            n_directives.append(env1.n_directive)

    return _SplitPredictions(
        platt_probs=tuple(platt_probs),
        stage1_probs=tuple(stage1_probs),
        cascade_probs=tuple(cascade_probs),
        full_s2_probs=tuple(full_s2_probs),
        stage1_decisions=tuple(stage1_decisions),
        cascade_decisions=tuple(cascade_decisions),
        full_s2_decisions=tuple(full_s2_decisions),
        s2_invoked=tuple(s2_invoked),
        n_directives=tuple(n_directives),
    )


def _build_arms_bundle(
    items: Sequence[_ExtractedItem],
    preds: _SplitPredictions,
    *,
    confidence: float = 0.95,
) -> tuple[ArmMetrics, ...]:
    labels = [it.present for it in items]
    corpora = [it.corpus for it in items]
    raw_probs = [it.raw_score for it in items]
    base_lat = [it.retrieval_ms for it in items]
    casc_lat = [
        it.retrieval_ms + (it.stage2_ms if invoked else 0.0)
        for it, invoked in zip(items, preds.s2_invoked, strict=True)
    ]
    full_s2_lat = [it.retrieval_ms + it.stage2_ms for it in items]

    raw_dec = [AbstentionDecision.ACCEPT_LOCAL if p >= 0.5 else AbstentionDecision.REJECT_ESCALATE for p in raw_probs]
    platt_dec = [
        AbstentionDecision.ACCEPT_LOCAL if p >= 0.5 else AbstentionDecision.REJECT_ESCALATE for p in preds.platt_probs
    ]
    return (
        _summarize_arm(
            "raw_reranker_proxy",
            "Raw single-channel topical reranker proxy (zero-GPU baseline)",
            raw_probs,
            labels,
            corpora,
            raw_dec,
            base_lat,
            [False] * len(items),
            confidence=confidence,
        ),
        _summarize_arm(
            "platt_monotonic",
            "1D monotonic Platt scaling over raw reranker proxy (preserves rank-order FPR)",
            preds.platt_probs,
            labels,
            corpora,
            platt_dec,
            base_lat,
            [False] * len(items),
            confidence=confidence,
        ),
        _summarize_arm(
            "stage1_qpp_mondrian",
            f"Stage-1 {len(QPP_FEATURE_NAMES)}-feature QPP + Mondrian per-corpus Clopper-Pearson SGR",
            preds.stage1_probs,
            labels,
            corpora,
            preds.stage1_decisions,
            base_lat,
            [False] * len(items),
            confidence=confidence,
        ),
        _summarize_arm(
            "stage1_stage2_cascade",
            "2-stage Mondrian cascade (Stage-1 QPP + Stage-2 set-level verifier on ambiguous band)",
            preds.cascade_probs,
            labels,
            corpora,
            preds.cascade_decisions,
            casc_lat,
            preds.s2_invoked,
            confidence=confidence,
        ),
        _summarize_arm(
            "full_stage2_verifier",
            "Always-on Stage-1 QPP + Stage-2 set-level rare-entity verifier (upper-bound latency)",
            preds.full_s2_probs,
            labels,
            corpora,
            preds.full_s2_decisions,
            full_s2_lat,
            [True] * len(items),
            confidence=confidence,
        ),
    )


def _run_stratified_cv(
    extracted: Sequence[_ExtractedItem],
    *,
    n_folds: int,
    target_risk: float,
    confidence: float,
) -> _SplitPredictions:
    folds = _stratified_folds(extracted, n_folds=n_folds)
    n = len(extracted)
    cv_platt = [0.0] * n
    cv_s1 = [0.0] * n
    cv_casc = [0.0] * n
    cv_fs2 = [0.0] * n
    cv_d1: list[AbstentionDecision] = [AbstentionDecision.REJECT_ESCALATE] * n
    cv_d2: list[AbstentionDecision] = [AbstentionDecision.REJECT_ESCALATE] * n
    cv_df2: list[AbstentionDecision] = [AbstentionDecision.REJECT_ESCALATE] * n
    cv_inv = [False] * n
    cv_ndir: list[str | None] = [None] * n

    for fold in range(n_folds):
        train_idx = [i for i, f in enumerate(folds) if f != fold]
        eval_idx = [i for i, f in enumerate(folds) if f == fold]
        if not eval_idx or not train_idx:
            continue
        preds = _evaluate_split_pair(
            [extracted[i] for i in train_idx],
            [extracted[i] for i in eval_idx],
            target_risk=target_risk,
            confidence=confidence,
        )
        for pos, idx in enumerate(eval_idx):
            cv_platt[idx] = preds.platt_probs[pos]
            cv_s1[idx] = preds.stage1_probs[pos]
            cv_casc[idx] = preds.cascade_probs[pos]
            cv_fs2[idx] = preds.full_s2_probs[pos]
            cv_d1[idx] = preds.stage1_decisions[pos]
            cv_d2[idx] = preds.cascade_decisions[pos]
            cv_df2[idx] = preds.full_s2_decisions[pos]
            cv_inv[idx] = preds.s2_invoked[pos]
            cv_ndir[idx] = preds.n_directives[pos]

    return _SplitPredictions(
        platt_probs=tuple(cv_platt),
        stage1_probs=tuple(cv_s1),
        cascade_probs=tuple(cv_casc),
        full_s2_probs=tuple(cv_fs2),
        stage1_decisions=tuple(cv_d1),
        cascade_decisions=tuple(cv_d2),
        full_s2_decisions=tuple(cv_df2),
        s2_invoked=tuple(cv_inv),
        n_directives=tuple(cv_ndir),
    )


def _build_item_diagnostics(
    extracted: Sequence[_ExtractedItem],
    cv_preds: _SplitPredictions,
) -> tuple[ItemDiagnostic, ...]:
    diagnostics: list[ItemDiagnostic] = []
    for i, it in enumerate(extracted):
        lead = it.retrieval.ranked_hits[0] if it.retrieval.ranked_hits else None
        diagnostics.append(
            ItemDiagnostic(
                task_id=it.task.task_id,
                suite=it.task.suite,
                split=it.task.split,
                corpus=it.corpus,
                present=it.present,
                raw_score=it.raw_score,
                platt_score=cv_preds.platt_probs[i],
                qpp_heuristic_score=it.qpp_heuristic,
                stage1_qpp_score=cv_preds.stage1_probs[i],
                cascade_score=cv_preds.cascade_probs[i],
                cascade_decision=cv_preds.cascade_decisions[i].value,
                stage2_invoked=cv_preds.s2_invoked[i],
                n_directive=cv_preds.n_directives[i],
                top1_doc=lead.document_id if lead is not None else "",
                top1_page=lead.pdf_page if lead is not None else 0,
                prompt=it.task.prompt,
            )
        )
    return tuple(diagnostics)


def run_chart2_scaffold(
    corpus_dir: Path,
    scaffold_path: Path,
    *,
    stage2_verifier: Stage2VerifierFn | None = None,
    target_risk: float = 0.20,
    confidence: float = 0.95,
    verify_manifest: bool = True,
) -> Chart2Report:
    """Evaluate Chart 2 calibrated abstention arms over the built open-license corpus and scaffold."""
    built = load_parquet_corpus(corpus_dir, verify_manifest=verify_manifest)
    index = ParquetChunkIndex.from_built_corpus(built, build_dense_proxy=True)
    tasks = load_tasks_file(scaffold_path)
    raw_meta = json.loads(scaffold_path.read_text(encoding="utf-8"))
    status = str(raw_meta.get("status", "draft_scaffold")) if isinstance(raw_meta, dict) else "draft_scaffold"
    human_verified = bool(raw_meta.get("human_verified", False)) if isinstance(raw_meta, dict) else False

    docs_by_id = built.documents_by_id()
    corpus_texts = [
        f"{c.document_id} {docs_by_id[c.document_id].title if c.document_id in docs_by_id else ''}. {c.text}"
        for c in built.chunks
    ]
    verifier = stage2_verifier or build_contrastive_stage2_verifier(corpus_texts)
    extracted = _extract_corpus_features(tasks, index, verifier)

    # 1. 5-fold stratified out-of-fold CV across all items (zero train/test leakage).
    cv_preds = _run_stratified_cv(extracted, n_folds=5, target_risk=target_risk, confidence=confidence)
    cv_arms = _build_arms_bundle(extracted, cv_preds, confidence=confidence)

    # 2. Strict dev -> holdout split evaluation.
    dev_items = [it for it in extracted if it.task.split == "dev"]
    holdout_items = [it for it in extracted if it.task.split == "holdout"]
    if dev_items and holdout_items:
        holdout_preds = _evaluate_split_pair(dev_items, holdout_items, target_risk=target_risk, confidence=confidence)
        holdout_arms = _build_arms_bundle(holdout_items, holdout_preds, confidence=confidence)
    else:
        holdout_arms = cv_arms

    # 3. Abstention-suite-only slice (using out-of-fold CV predictions).
    abs_idx = [i for i, it in enumerate(extracted) if it.task.suite == "abstention"]
    abstention_only_arms = (
        _build_arms_bundle([extracted[i] for i in abs_idx], cv_preds.select(abs_idx), confidence=confidence)
        if abs_idx
        else cv_arms
    )

    n = len(extracted)
    n_present = sum(1 for it in extracted if it.present)
    return Chart2Report(
        corpus_dir=str(corpus_dir),
        scaffold_path=str(scaffold_path),
        status=status,
        human_verified=human_verified,
        retrieval_backend="ParquetChunkIndex (zero-GPU BM25 + char-4gram subword proxy)",
        n_total=n,
        n_present=n_present,
        n_absent=n - n_present,
        n_dev=len(dev_items),
        n_holdout=len(holdout_items),
        cv_arms=cv_arms,
        holdout_arms=holdout_arms,
        abstention_only_arms=abstention_only_arms,
        items=_build_item_diagnostics(extracted, cv_preds),
    )


def render_chart2_svg(report: Chart2Report) -> str:
    """Render a crisp 2-panel pure-SVG preview for Chart 2 (ROC frontier + Mondrian U95 bounds)."""
    width, height = 1040, 480
    colors = {
        "raw_reranker_proxy": "#b91c1c",
        "platt_monotonic": "#d97706",
        "stage1_qpp_mondrian": "#2563eb",
        "stage1_stage2_cascade": "#059669",
        "full_stage2_verifier": "#7c3aed",
    }
    dashes = {
        "raw_reranker_proxy": "",
        "platt_monotonic": "6,4",
        "stage1_qpp_mondrian": "",
        "stage1_stage2_cascade": "",
        "full_stage2_verifier": "3,3",
    }

    # Left panel: ROC plot (x in [70, 470], y in [80, 390])
    lx0, ly0, lw, lh = 70, 80, 400, 310
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="30" y="34" font-family="ui-sans-serif,system-ui,sans-serif" '
        'font-size="18" font-weight="700" fill="#111827">'
        "PageGround Chart 2 Preview — Calibrated Abstention Cascade (Local Scaffold)</text>",
        '<text x="30" y="54" font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" fill="#4b5563">'
        f"STATUS: {html.escape(report.status)} (human_verified={str(report.human_verified).lower()}) · "
        f"n={report.n_total} ({report.n_present} present / {report.n_absent} holes) · 5-fold stratified OOF CV</text>",
        f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = lx0 + tick * lw
        gy = ly0 + (1.0 - tick) * lh
        parts.extend(
            [
                f'<line x1="{gx:.1f}" y1="{ly0}" x2="{gx:.1f}" y2="{ly0 + lh}" stroke="#e5e7eb" stroke-width="1"/>',
                f'<line x1="{lx0}" y1="{gy:.1f}" x2="{lx0 + lw}" y2="{gy:.1f}" stroke="#e5e7eb" stroke-width="1"/>',
                f'<text x="{gx:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" font-family="monospace" '
                f'font-size="10" fill="#4b5563">{tick:.2f}</text>',
                f'<text x="{lx0 - 8}" y="{gy + 3:.1f}" text-anchor="end" font-family="monospace" '
                f'font-size="10" fill="#4b5563">{tick:.2f}</text>',
            ]
        )

    y_95 = ly0 + (1.0 - 0.95) * lh
    x_05 = lx0 + 0.05 * lw
    parts.extend(
        [
            f'<line x1="{lx0}" y1="{y_95:.1f}" x2="{lx0 + lw}" y2="{y_95:.1f}" '
            'stroke="#dc2626" stroke-dasharray="4,4" stroke-width="1.2"/>',
            f'<line x1="{x_05:.1f}" y1="{ly0}" x2="{x_05:.1f}" y2="{ly0 + lh}" '
            'stroke="#059669" stroke-dasharray="4,4" stroke-width="1.2"/>',
            f'<line x1="{lx0}" y1="{ly0 + lh}" x2="{lx0 + lw}" y2="{ly0}" '
            'stroke="#9ca3af" stroke-dasharray="2,3" stroke-width="1"/>',
        ]
    )

    for arm in report.cv_arms:
        col = colors.get(arm.arm_name, "#374151")
        dash = dashes.get(arm.arm_name, "")
        pts = " ".join(f"{lx0 + fpr * lw:.1f},{ly0 + (1.0 - tpr) * lh:.1f}" for fpr, tpr in arm.roc_points)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{dash_attr} points="{pts}"/>')

    parts.extend(
        [
            f'<text x="{lx0 + lw / 2:.1f}" y="{ly0 + lh + 38}" text-anchor="middle" '
            'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#111827">'
            "False Positive Rate (FPR on Near-Domain Holes ↓)</text>",
            f'<text x="20" y="{ly0 + lh / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 20 {ly0 + lh / 2:.1f})" '
            'font-family="ui-sans-serif,system-ui,sans-serif" font-size="12" font-weight="600" fill="#111827">'
            "True Positive Rate (Recall on Answerables ↑)</text>",
        ]
    )

    # Right panel: Operating Summary Table + Mondrian SGR U95 Bars (x in [520, 1010])
    rx0, ry0 = 520, 80
    parts.append(
        f'<text x="{rx0}" y="{ry0 + 10}" font-family="ui-sans-serif,system-ui,sans-serif" '
        'font-size="13" font-weight="700" fill="#111827">Operating Arms (5-Fold OOF CV)</text>'
    )
    y_cursor = ry0 + 32
    for arm in report.cv_arms:
        col = colors.get(arm.arm_name, "#374151")
        cal = arm.calibration
        u95 = f"{arm.accepted_risk_u95:.3f}" if arm.accepted_risk_u95 is not None else "n/a"
        label = (
            f"{arm.arm_name}: AUROC={cal.auroc:.3f} | FPR@95={cal.fpr_at_95_tpr:.3f} | "
            f"R@5={cal.recall_at_5_fpr:.3f} | ECE={cal.ece:.3f} | U95={u95}"
        )
        parts.extend(
            [
                f'<rect x="{rx0}" y="{y_cursor - 9}" width="12" height="12" rx="2" fill="{col}"/>',
                f'<text x="{rx0 + 18}" y="{y_cursor + 1}" font-family="monospace" font-size="10.5" fill="#1f2937">'
                f"{html.escape(label)}</text>",
            ]
        )
        y_cursor += 24

    cascade_arm = next((a for a in report.cv_arms if a.arm_name == "stage1_stage2_cascade"), report.cv_arms[-1])
    bar_top = y_cursor + 24
    parts.append(
        f'<text x="{rx0}" y="{bar_top}" font-family="ui-sans-serif,system-ui,sans-serif" '
        'font-size="13" font-weight="700" fill="#111827">Per-Corpus Mondrian SGR Risk &amp; U95 (Cascade)</text>'
    )
    bar_y = bar_top + 24
    bar_max_w = 270.0
    for bound in cascade_arm.mondrian_bounds:
        emp = bound.empirical_risk or 0.0
        u95_val = bound.risk_upper_bound or 0.0
        bx = rx0 + 70
        txt = f"err={bound.n_errors}/{bound.n_accepted} (emp={emp:.2f}, U95={u95_val:.3f})"
        parts.extend(
            [
                f'<text x="{rx0}" y="{bar_y + 12}" font-family="monospace" font-size="11" fill="#111827">'
                f"{html.escape(bound.slice_name):7s}</text>",
                f'<rect x="{bx}" y="{bar_y}" width="{bar_max_w:.0f}" height="16" fill="#f3f4f6" rx="2"/>',
                f'<rect x="{bx}" y="{bar_y}" width="{min(1.0, u95_val) * bar_max_w:.1f}" '
                'height="16" fill="#93c5fd" rx="2"/>',
                f'<rect x="{bx}" y="{bar_y}" width="{min(1.0, emp) * bar_max_w:.1f}" '
                'height="16" fill="#1d4ed8" rx="2"/>',
                f'<text x="{bx + bar_max_w + 8:.0f}" y="{bar_y + 12}" font-family="monospace" '
                f'font-size="10" fill="#374151">{html.escape(txt)}</text>',
            ]
        )
        bar_y += 28

    parts.extend(
        [
            f'<text x="{rx0}" y="{bar_y + 16}" font-family="ui-sans-serif,system-ui,sans-serif" '
            'font-size="11" fill="#4b5563">'
            f"Cascade routing: ACCEPT={cascade_arm.accept_count} · AMBIGUOUS={cascade_arm.ambiguous_count} · "
            f"REJECT={cascade_arm.reject_count} · Stage-2 rate={cascade_arm.stage2_invocation_rate * 100:.1f}%</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def _render_arm_table(arms: Sequence[ArmMetrics]) -> list[str]:
    header = (
        "| Arm | AUROC (↑) | FPR@95%TPR (↓) | Recall@5%FPR (↑) | ECE (↓) | "
        "Brier (↓) | Accepted Err / N | Clopper-Pearson U95 (↓) | Stage-2 % | Latency (ms) |"
    )
    lines = [header, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines.extend(
        f"| `{arm.arm_name}` | {arm.calibration.auroc:.4f} | {arm.calibration.fpr_at_95_tpr:.4f} | "
        f"{arm.calibration.recall_at_5_fpr:.4f} | {arm.calibration.ece:.4f} | {arm.calibration.brier:.4f} | "
        f"{arm.accepted_error_count}/{arm.accept_count} | "
        f"{f'<= {arm.accepted_risk_u95:.4f}' if arm.accepted_risk_u95 is not None else 'n/a'} | "
        f"{arm.stage2_invocation_rate * 100:.1f}% | {arm.mean_latency_ms:.2f} |"
        for arm in arms
    )
    return lines


def render_chart2_markdown(report: Chart2Report) -> str:
    """Render human-inspectable Markdown report for Chart 2 scaffold evaluation + failure cases."""
    lines: list[str] = [
        "# PageGround Chart 2 Preview — Calibrated Abstention Cascade (Local Scaffold)",
        "",
        f"> **STATUS: `{report.status}` (`human_verified: {str(report.human_verified).lower()}`)** — "
        "Zero-GPU Phase-0 local scaffold preview over the real 14-document open-license Parquet corpus.",
        f"> Retrieval engine: `{report.retrieval_backend}`.",
        "> Replace the zero-GPU dense/reranker proxy with neural `bge-m3` / `bge-reranker-v2-m3` + trained Stage-2 "
        "verifier before publishing final Chart 2 numbers.",
        "",
        f"**Dataset Slice:** `n={report.n_total}` (`{report.n_present}` answerable positives + "
        f"`{report.n_absent}` verified near-domain corpus holes; `dev={report.n_dev}`, `holdout={report.n_holdout}`). "
        "Note on finite-sample Clopper-Pearson bounds: achieving `U95 <= 0.05` at 0 errors requires `n >= 59` "
        "accepted queries per Mondrian slice; on this Phase-0 scaffold (`~17` positive train items per corpus), "
        "exact 0-error per-slice `U95` floor is `~0.16`, so per-corpus calibration uses `target_risk=0.20` while "
        "reporting exact overall and per-slice `U95` bounds.",
        "",
        "## 1. Full Scaffold — 5-Fold Stratified Out-of-Fold CV (`n=" + str(report.n_total) + "`)",
        "",
        *_render_arm_table(report.cv_arms),
        "",
        f"## 2. Strict Out-of-Sample Split (`dev={report.n_dev} -> holdout={report.n_holdout}`)",
        "",
        *_render_arm_table(report.holdout_arms),
        "",
        "## 3. `abstention` Suite Only (5-Fold OOF CV)",
        "",
        *_render_arm_table(report.abstention_only_arms),
        "",
        "## 4. Per-Corpus Mondrian SGR Bounds (`stage1_stage2_cascade`, 5-Fold OOF CV)",
        "",
        "| Corpus Slice | Accepted | Errors | Empirical Risk | Clopper-Pearson U95 (95% conf) |",
        "|---|---:|---:|---:|---:|",
    ]
    cascade = next((a for a in report.cv_arms if a.arm_name == "stage1_stage2_cascade"), report.cv_arms[-1])
    for b in cascade.mondrian_bounds:
        emp = f"{b.empirical_risk:.4f}" if b.empirical_risk is not None else "n/a"
        u95 = f"<= {b.risk_upper_bound:.4f}" if b.risk_upper_bound is not None else "n/a"
        lines.append(f"| `{b.slice_name}` | {b.n_accepted} | {b.n_errors} | {emp} | {u95} |")

    lines.extend(["", "## 5. Hardest Cases & Failure Audit (Cascade)", ""])
    hard_holes = sorted((it for it in report.items if not it.present), key=lambda it: -it.cascade_score)[:6]
    lines.extend(
        [
            "### Hardest Near-Domain Holes (Highest Cascade Score)",
            "",
            "| Task ID | Corpus | Raw | Stage-1 QPP | Cascade | Decision | Stage-2? | Top-1 Distractor |",
            "|---|---|---:|---:|---:|---|---|---|",
            *(
                f"| `{it.task_id}` | `{it.corpus}` | {it.raw_score:.3f} | {it.stage1_qpp_score:.3f} | "
                f"{it.cascade_score:.3f} | `{it.cascade_decision}` | {it.stage2_invoked} | "
                f"`{it.top1_doc}` p.{it.top1_page} |"
                for it in hard_holes
            ),
        ]
    )

    hard_pos = sorted((it for it in report.items if it.present), key=lambda it: it.cascade_score)[:6]
    lines.extend(
        [
            "",
            "### Hardest Answerable Queries (Lowest Cascade Score)",
            "",
            "| Task ID | Suite | Corpus | Raw | Stage-1 QPP | Cascade | Decision | Stage-2? | Top-1 Hit |",
            "|---|---|---|---:|---:|---:|---|---|---|",
            *(
                f"| `{it.task_id}` | `{it.suite}` | `{it.corpus}` | {it.raw_score:.3f} | "
                f"{it.stage1_qpp_score:.3f} | {it.cascade_score:.3f} | `{it.cascade_decision}` | "
                f"{it.stage2_invoked} | `{it.top1_doc}` p.{it.top1_page} |"
                for it in hard_pos
            ),
            "",
        ]
    )
    return "\n".join(lines)


def write_chart2_preview(report: Chart2Report, out_dir: Path) -> tuple[Path, Path, Path]:
    """Write `chart2_preview.{json,svg,md}` into `out_dir` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "chart2_preview.json"
    svg_path = out_dir / "chart2_preview.svg"
    md_path = out_dir / "chart2_preview.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    svg_path.write_text(render_chart2_svg(report), encoding="utf-8")
    md_path.write_text(render_chart2_markdown(report), encoding="utf-8")
    return json_path, svg_path, md_path
