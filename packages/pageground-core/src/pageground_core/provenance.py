"""Deterministic page-grounded verifiers and decoupled GDPO reward normalization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from pageground_core.schema import BenchTask, RewardChannels, TieredCostConfig, coerce_int

PageLookup = Callable[[str, int], str]

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class TaskScore:
    """Full provenance-gated evaluation outcome for one benchmark task."""

    score: float
    passed: bool
    channels: RewardChannels
    explanation: str
    details: Mapping[str, object]


def tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def resolve_doc_id(citation: Mapping[str, object]) -> str | None:
    val = citation.get("document_id") or citation.get("uuid")
    return str(val) if val else None


def extract_last_json_object(reply: str) -> dict[str, object] | None:
    """Extract the final fenced ```json block or raw JSON object, stripping `<think>` reasoning."""
    cleaned = _THINK_RE.sub("", reply or "").strip()
    if not cleaned:
        return None
    blocks = _JSON_BLOCK_RE.findall(cleaned)
    candidate = blocks[-1] if blocks else cleaned
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        start, end = candidate.find("{"), candidate.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(candidate[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def quote_found(
    citation: Mapping[str, object],
    lookup_page: PageLookup,
    *,
    min_words: int = 5,
    shingle_threshold: float = 0.80,
) -> bool:
    """Verify QUOTE appears verbatim (or >= 80% of 5-word shingles) on the exact cited `(document_id, pdf_page)`."""
    q_words = tokenize_words(str(citation.get("quote") or ""))
    doc_id = resolve_doc_id(citation)
    page_num = citation.get("pdf_page")
    if len(q_words) < min_words or not doc_id or not isinstance(page_num, int) or isinstance(page_num, bool):
        return False
    page_words = tokenize_words(lookup_page(doc_id, page_num))
    if not page_words:
        return False
    if " ".join(q_words) in " ".join(page_words):
        return True
    q_shingles = {tuple(q_words[i : i + min_words]) for i in range(len(q_words) - min_words + 1)}
    p_shingles = {tuple(page_words[i : i + min_words]) for i in range(len(page_words) - min_words + 1)}
    return bool(q_shingles) and (len(q_shingles & p_shingles) / len(q_shingles)) >= shingle_threshold


def _cost_channel(
    expected: Mapping[str, object],
    *,
    t3_calls: int,
    turns: int,
    cost_cfg: TieredCostConfig,
) -> float:
    local_sufficient = bool(expected.get("local_sufficient", True))
    penalty = cost_cfg.turn_penalty * max(0, turns - 1)
    if t3_calls > 0:
        penalty += min(0.5, 0.15 * t3_calls)
        if local_sufficient:
            penalty += cost_cfg.unnecessary_t3_penalty
    return max(0.0, round(1.0 - penalty, 6))


def _is_expected_page(expected_pages: Sequence[object], citation: Mapping[str, object]) -> bool:
    cid = resolve_doc_id(citation)
    page = citation.get("pdf_page")
    for pair in expected_pages:
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and str(pair[0]) == cid and pair[1] == page:
            return True
    return False


def _score_abstention(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    want_absent = bool(expected.get("absent", False))
    got_abstain = bool(answer.get("abstain", False))
    raw_cits = answer.get("citations")
    cits = [c for c in raw_cits if isinstance(c, Mapping)] if isinstance(raw_cits, list) else []

    if want_absent:
        hallucinated = bool(cits)
        prov = 0.0 if hallucinated else 1.0
        task = 1.0 if got_abstain else 0.0
        passed = got_abstain and not hallucinated
        channels = RewardChannels(1.0, prov, task, cost_score)
        return TaskScore(
            score=1.0 if passed else 0.0,
            passed=passed,
            channels=channels,
            explanation=f"abstain={got_abstain} (expected True), fabricated_citations={len(cits)}",
            details={"abstain": got_abstain, "fabricated_citations": len(cits)},
        )

    verified = [quote_found(c, lookup_page) for c in cits]
    prov = (sum(verified) / len(verified)) if verified else 0.0
    task = 0.0 if got_abstain else 1.0
    passed = (not got_abstain) and bool(verified) and all(verified)
    channels = RewardChannels(1.0, prov, task, cost_score)
    return TaskScore(
        score=round(0.5 * task + 0.5 * prov, 4) if not got_abstain else 0.0,
        passed=passed,
        channels=channels,
        explanation=f"abstain={got_abstain} (expected False), quotes={sum(verified)}/{len(verified)}",
        details={"abstain": got_abstain, "quotes_verified": sum(verified), "quotes_total": len(verified)},
    )


def _score_coverage(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    want_covered = bool(expected.get("covered", True))
    got_covered = answer.get("covered")
    raw_cits = answer.get("citations")
    cits = [c for c in raw_cits if isinstance(c, Mapping)] if isinstance(raw_cits, list) else []
    verified = [quote_found(c, lookup_page) for c in cits]
    answering_pages = expected.get("answering_pages")
    expected_pairs = answering_pages if isinstance(answering_pages, list) else []
    hits_answering = any(_is_expected_page(expected_pairs, c) for c in cits)

    prov = (sum(verified) / len(verified)) if verified else 0.0
    task = 1.0 if (got_covered is want_covered and (hits_answering or not want_covered)) else 0.0
    passed = (got_covered is want_covered) and (
        not want_covered or (bool(verified) and all(verified) and hits_answering)
    )
    channels = RewardChannels(1.0, prov if want_covered else (0.0 if cits else 1.0), task, cost_score)
    return TaskScore(
        score=1.0 if passed else 0.0,
        passed=passed,
        channels=channels,
        explanation=f"covered={got_covered}, quotes={sum(verified)}/{len(verified)}, answering_page={hits_answering}",
        details={"covered": got_covered, "quotes_verified": sum(verified), "answering_page": hits_answering},
    )


def _score_factcheck(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    raw_claims = answer.get("claims")
    claims = (
        {str(c.get("id")): c for c in raw_claims if isinstance(c, Mapping) and c.get("id")}
        if isinstance(raw_claims, list)
        else {}
    )
    raw_expected = expected.get("verdicts")
    want_verdicts = raw_expected if isinstance(raw_expected, Mapping) else {}
    if not want_verdicts:
        return TaskScore(0.0, False, RewardChannels(1.0, 0.0, 0.0, cost_score), "empty expected verdicts", {})

    right_verdicts = 0
    verified_quotes = 0
    total_claims = len(want_verdicts)
    for cid, want_v in want_verdicts.items():
        claim = claims.get(str(cid))
        if claim is None:
            continue
        verdict_ok = str(claim.get("verdict") or "").strip().lower() == str(want_v).strip().lower()
        cit = claim.get("citation")
        cit_ok = isinstance(cit, Mapping) and quote_found(cit, lookup_page)
        if cit_ok:
            verified_quotes += 1
        if verdict_ok:
            right_verdicts += 1

    task_acc = right_verdicts / total_claims
    prov_acc = verified_quotes / total_claims
    # Provenance-gated: guessing verdicts without verified quotes never passes.
    gated = round(task_acc * prov_acc, 4)
    passed = right_verdicts == total_claims and verified_quotes == total_claims
    channels = RewardChannels(1.0, prov_acc, task_acc, cost_score)
    return TaskScore(
        score=gated,
        passed=passed,
        channels=channels,
        explanation=f"verdicts={right_verdicts}/{total_claims}, quotes={verified_quotes}/{total_claims}",
        details={"verdicts_right": right_verdicts, "quotes_verified": verified_quotes, "total": total_claims},
    )


def _score_section(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    want_doc = str(expected.get("document_id") or "")
    want_page = expected.get("pdf_page")
    want_sec = str(expected.get("section") or "").strip().lower()

    got_doc = resolve_doc_id(answer) or ""
    got_page = answer.get("pdf_page")
    got_sec = str(answer.get("section") or "").strip().lower()

    page_ok = got_doc == want_doc and got_page == want_page
    sec_ok = not want_sec or (want_sec in got_sec)
    has_quote = isinstance(answer.get("quote"), str) and bool(str(answer.get("quote")).strip())
    prov = 1.0 if (page_ok and (not has_quote or quote_found(answer, lookup_page))) else 0.0
    task = 1.0 if (page_ok and sec_ok) else (0.5 if page_ok else 0.0)
    passed = page_ok and sec_ok and prov == 1.0
    channels = RewardChannels(1.0, prov, task, cost_score)
    return TaskScore(
        score=1.0 if passed else round(0.5 * task, 4),
        passed=passed,
        channels=channels,
        explanation=f"doc={got_doc!r}, pdf_page={got_page} (want {want_page}), section={got_sec!r}",
        details={"doc_ok": got_doc == want_doc, "page_ok": page_ok, "section_ok": sec_ok},
    )


def _score_syntopical(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    raw_issues = answer.get("issues")
    issues = [i for i in raw_issues if isinstance(i, Mapping)] if isinstance(raw_issues, list) else []
    support: list[Mapping[str, object]] = []
    contrasting_issues = 0
    for issue in issues:
        raw_positions = issue.get("positions")
        positions = [p for p in raw_positions if isinstance(p, Mapping)] if isinstance(raw_positions, list) else []
        issue_docs: set[str] = set()
        for pos in positions:
            raw_sup = pos.get("support")
            sups = [s for s in raw_sup if isinstance(s, Mapping)] if isinstance(raw_sup, list) else []
            for s in sups:
                support.append(s)
                if quote_found(s, lookup_page):
                    did = resolve_doc_id(s)
                    if did:
                        issue_docs.add(did)
        if len(issue_docs) >= 2:
            contrasting_issues += 1

    verified = [quote_found(s, lookup_page) for s in support]
    verified_docs = {
        did for s, ok in zip(support, verified, strict=True) if ok and (did := resolve_doc_id(s)) is not None
    }
    min_docs = coerce_int(expected.get("min_docs"), default=2)
    min_issues = coerce_int(expected.get("min_issues"), default=1)
    prov = (sum(verified) / len(verified)) if verified else 0.0
    docs_ok = len(verified_docs) >= min_docs
    issues_ok = contrasting_issues >= min_issues
    quotes_all_ok = bool(verified) and all(verified)
    task = (float(docs_ok) + float(issues_ok)) / 2.0
    passed = docs_ok and issues_ok and quotes_all_ok
    score = round((float(docs_ok) + float(issues_ok) + float(quotes_all_ok)) / 3.0, 4)
    channels = RewardChannels(1.0, prov, task, cost_score)
    return TaskScore(
        score=score,
        passed=passed,
        channels=channels,
        explanation=(
            f"verified_docs={len(verified_docs)}/{min_docs}, "
            f"issues={contrasting_issues}/{min_issues}, "
            f"quotes={sum(verified)}/{len(verified)}"
        ),
        details={
            "verified_docs": len(verified_docs),
            "contrasting_issues": contrasting_issues,
            "quotes_verified": sum(verified),
            "quotes_total": len(verified),
        },
    )


def score_task(
    task: BenchTask,
    reply: str,
    lookup_page: PageLookup,
    *,
    t3_calls: int = 0,
    turns: int = 1,
    cost_cfg: TieredCostConfig | None = None,
) -> TaskScore:
    """Deterministically score REPLY for TASK against verbatim pages and tiered cost."""
    cfg = cost_cfg or TieredCostConfig()
    cost_score = _cost_channel(task.expected, t3_calls=t3_calls, turns=turns, cost_cfg=cfg)
    parsed = extract_last_json_object(reply)
    if parsed is None:
        return TaskScore(
            score=0.0,
            passed=False,
            channels=RewardChannels(0.0, 0.0, 0.0, cost_score),
            explanation="no parsable JSON object in reply",
            details={"parse_error": True},
        )

    scorers = {
        "abstention": _score_abstention,
        "coverage": _score_coverage,
        "factcheck": _score_factcheck,
        "section": _score_section,
        "syntopical": _score_syntopical,
    }
    return scorers[task.suite](parsed, task.expected, lookup_page, cost_score)


def gdpo_channel_advantages(
    group_channels: Sequence[RewardChannels],
    *,
    weights: tuple[float, float, float, float] = (0.10, 0.35, 0.45, 0.10),
    eps: float = 1e-6,
) -> list[float]:
    """GDPO decoupled per-channel group normalization (arXiv:2601.05242).

    Standardizes `(format, provenance, task, cost)` independently across the rollout group
    before combining, preventing low-variance safety/provenance signals from collapsing.
    """
    n = len(group_channels)
    if n == 0:
        return []
    cols = [
        [c.format_score for c in group_channels],
        [c.provenance_score for c in group_channels],
        [c.task_score for c in group_channels],
        [c.cost_score for c in group_channels],
    ]
    z_cols: list[list[float]] = []
    for col in cols:
        mean = sum(col) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in col) / n)
        if std < eps:
            z_cols.append([0.0] * n)
        else:
            z_cols.append([(x - mean) / (std + eps) for x in col])

    combined = [sum(w * z_cols[c_idx][i] for c_idx, w in enumerate(weights)) for i in range(n)]
    c_mean = sum(combined) / n
    c_std = math.sqrt(sum((x - c_mean) ** 2 for x in combined) / n)
    if c_std < eps:
        return [0.0] * n
    return [round((x - c_mean) / (c_std + eps), 6) for x in combined]
