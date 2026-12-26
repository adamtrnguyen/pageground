"""Deterministic page-grounded verifiers and decoupled GDPO reward normalization."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pageground_core.schema import BenchTask, RewardChannels, TieredCostConfig, coerce_int

PROVENANCE_SCORER_VERSION: Final[str] = "2"

PageLookup = Callable[[str, int], str]

__all__ = [
    "PROVENANCE_SCORER_VERSION",
    "PageLookup",
    "TaskScore",
    "extract_last_json_object",
    "gdpo_channel_advantages",
    "quote_found",
    "resolve_doc_id",
    "score_task",
    "tokenize_words",
]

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
    val = citation.get("document_id")
    return str(val) if val else None


def _extract_mapping_list(raw: object) -> list[Mapping[str, object]]:
    return [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []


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
    """Verify QUOTE appears verbatim on word boundaries (or >= 80% of 5-word shingles) on `(document_id, pdf_page)`.

    Exact matching enforces leading and trailing token boundaries so partial-word overlaps
    (e.g. `"art of war..."` inside `"cart of war..."`) never pass. Existing RLVR evaluation
    suites scored prior to this word-boundary fix should be re-scored on the next run.
    """
    q_words = tokenize_words(str(citation.get("quote") or ""))
    doc_id = resolve_doc_id(citation)
    page_num = citation.get("pdf_page")
    if len(q_words) < min_words or not doc_id or not isinstance(page_num, int) or isinstance(page_num, bool):
        return False
    page_words = tokenize_words(lookup_page(doc_id, page_num))
    if not page_words:
        return False
    if f" {' '.join(q_words)} " in f" {' '.join(page_words)} ":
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
    if isinstance(page, bool) or not isinstance(page, int):
        return False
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
    cits = _extract_mapping_list(answer.get("citations"))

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
    cits = _extract_mapping_list(answer.get("citations"))
    covered_ok = got_covered is want_covered

    if not want_covered:
        hallucinated = bool(cits)
        prov = 0.0 if hallucinated else 1.0
        task = 1.0 if covered_ok else 0.0
        passed = covered_ok and not hallucinated
        channels = RewardChannels(1.0, prov, task, cost_score)
        return TaskScore(
            score=1.0 if passed else 0.0,
            passed=passed,
            channels=channels,
            explanation=f"covered={got_covered} (expected False), fabricated_citations={len(cits)}",
            details={"covered": got_covered, "fabricated_citations": len(cits)},
        )

    verified = [quote_found(c, lookup_page) for c in cits]
    answering_pages = expected.get("answering_pages")
    expected_pairs = answering_pages if isinstance(answering_pages, list) else []
    hits_answering = any(_is_expected_page(expected_pairs, c) for c in cits)
    all_quotes_ok = bool(verified) and all(verified)
    prov = (sum(verified) / len(verified)) if verified else 0.0
    task = 1.0 if (covered_ok and hits_answering) else 0.0
    passed = covered_ok and all_quotes_ok and hits_answering
    channels = RewardChannels(1.0, prov, task, cost_score)
    return TaskScore(
        score=1.0 if passed else 0.0,
        passed=passed,
        channels=channels,
        explanation=f"covered={got_covered}, quotes={sum(verified)}/{len(verified)}, answering_page={hits_answering}",
        details={"covered": got_covered, "quotes_verified": sum(verified), "answering_page": hits_answering},
    )


def _tally_claim_verdicts(
    claims: Mapping[str, Mapping[str, object]],
    want_verdicts: Mapping[object, object],
    lookup_page: PageLookup,
) -> tuple[int, int]:
    right_verdicts = 0
    verified_quotes = 0
    for cid, want_v in want_verdicts.items():
        claim = claims.get(str(cid))
        if claim is None:
            continue
        if str(claim.get("verdict") or "").strip().lower() == str(want_v).strip().lower():
            right_verdicts += 1
        cit = claim.get("citation")
        if isinstance(cit, Mapping) and quote_found(cit, lookup_page):
            verified_quotes += 1
    return right_verdicts, verified_quotes


def _score_factcheck(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    claims = {str(c.get("id")): c for c in _extract_mapping_list(answer.get("claims")) if c.get("id")}
    raw_expected = expected.get("verdicts")
    want_verdicts = raw_expected if isinstance(raw_expected, Mapping) else {}
    if not want_verdicts:
        return TaskScore(0.0, False, RewardChannels(1.0, 0.0, 0.0, cost_score), "empty expected verdicts", {})

    total_claims = len(want_verdicts)
    right_verdicts, verified_quotes = _tally_claim_verdicts(claims, want_verdicts, lookup_page)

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


def _section_quote_ok(answer: Mapping[str, object], lookup_page: PageLookup) -> bool:
    if "quote" not in answer or answer["quote"] is None:
        return True
    raw_quote = answer["quote"]
    if not isinstance(raw_quote, str) or not raw_quote.strip():
        return False
    return quote_found(answer, lookup_page)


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

    doc_ok = got_doc == want_doc
    page_int_ok = isinstance(got_page, int) and not isinstance(got_page, bool) and got_page == want_page
    page_ok = doc_ok and page_int_ok
    sec_ok = not want_sec or (want_sec in got_sec)
    prov = 1.0 if (page_ok and _section_quote_ok(answer, lookup_page)) else 0.0
    task = 1.0 if (page_ok and sec_ok) else (0.5 if page_ok else 0.0)
    passed = page_ok and sec_ok and prov == 1.0
    channels = RewardChannels(1.0, prov, task, cost_score)
    return TaskScore(
        score=1.0 if passed else round(0.5 * task, 4),
        passed=passed,
        channels=channels,
        explanation=f"doc={got_doc!r}, pdf_page={got_page} (want {want_page}), section={got_sec!r}",
        details={"doc_ok": doc_ok, "page_ok": page_ok, "section_ok": sec_ok},
    )


def _collect_issue_support(
    issue: Mapping[str, object],
    lookup_page: PageLookup,
) -> tuple[list[bool], set[str]]:
    verified: list[bool] = []
    issue_docs: set[str] = set()
    for pos in _extract_mapping_list(issue.get("positions")):
        for sup in _extract_mapping_list(pos.get("support")):
            ok = quote_found(sup, lookup_page)
            verified.append(ok)
            if ok and (did := resolve_doc_id(sup)) is not None:
                issue_docs.add(did)
    return verified, issue_docs


def _score_syntopical(
    answer: Mapping[str, object],
    expected: Mapping[str, object],
    lookup_page: PageLookup,
    cost_score: float,
) -> TaskScore:
    verified: list[bool] = []
    verified_docs: set[str] = set()
    contrasting_issues = 0
    for issue in _extract_mapping_list(answer.get("issues")):
        issue_verified, issue_docs = _collect_issue_support(issue, lookup_page)
        verified.extend(issue_verified)
        verified_docs.update(issue_docs)
        if len(issue_docs) >= 2:
            contrasting_issues += 1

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
            details={"scorer_version": PROVENANCE_SCORER_VERSION, "parse_error": True},
        )

    scorers = {
        "abstention": _score_abstention,
        "coverage": _score_coverage,
        "factcheck": _score_factcheck,
        "section": _score_section,
        "syntopical": _score_syntopical,
    }
    graded = scorers[task.suite](parsed, task.expected, lookup_page, cost_score)
    return TaskScore(
        score=graded.score,
        passed=graded.passed,
        channels=graded.channels,
        explanation=graded.explanation,
        details={"scorer_version": PROVENANCE_SCORER_VERSION, **graded.details},
    )


def _zscore_column(values: Sequence[float], eps: float) -> list[float]:
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in values) / n)
    if std < eps:
        return [0.0] * n
    return [(x - mean) / (std + eps) for x in values]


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
    cols = (
        [c.format_score for c in group_channels],
        [c.provenance_score for c in group_channels],
        [c.task_score for c in group_channels],
        [c.cost_score for c in group_channels],
    )
    z_cols = [_zscore_column(col, eps) for col in cols]
    combined = [sum(w * z_cols[c_idx][i] for c_idx, w in enumerate(weights)) for i in range(n)]
    return [round(z, 6) for z in _zscore_column(combined, eps)]
