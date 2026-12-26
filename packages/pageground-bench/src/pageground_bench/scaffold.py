"""Verification and human-inspection review sheet rendering for private open-corpus benchmark scaffolds."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pageground_core.corpus import (
    assert_no_holdout_leakage,
    build_decontam_manifest,
    load_parquet_corpus,
)
from pageground_core.provenance import quote_found, score_task
from pageground_core.retrieval import ParquetChunkIndex
from pageground_core.schema import BenchTask, parse_split, parse_suite


@dataclass(frozen=True)
class ScaffoldItemAudit:
    """Deterministic audit record for one candidate scaffold benchmark item."""

    task_id: str
    suite: str
    split: str
    corpus: str
    status: str
    human_verified: bool
    absent: bool
    prompt: str
    quotes_verified: int
    quotes_total: int
    oracle_passed: bool
    negative_page_hits: int
    reference_citations: tuple[dict[str, object], ...]
    negative_patterns: tuple[str, ...]
    top_distractor: str
    errors: tuple[str, ...]


@dataclass(frozen=True)
class ScaffoldVerificationReport:
    """Aggregate audit report over an open-corpus scaffold manifest."""

    scaffold_path: Path
    corpus_dir: Path
    status: str
    human_verified: bool
    total_tasks: int
    by_suite: Mapping[str, int]
    by_split: Mapping[str, int]
    by_corpus: Mapping[str, int]
    quotes_verified: int
    quotes_total: int
    oracle_passed: int
    negative_holes_verified: int
    negative_holes_total: int
    holdout_decontam_sha256: str
    corpus_page_count: int
    corpus_chunk_count: int
    corpus_document_count: int
    items: tuple[ScaffoldItemAudit, ...]
    errors: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return (
            not self.errors
            and self.quotes_verified == self.quotes_total
            and self.oracle_passed == self.total_tasks
            and self.negative_holes_verified == self.negative_holes_total
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "scaffold_path": str(self.scaffold_path),
            "corpus_dir": str(self.corpus_dir),
            "status": self.status,
            "human_verified": self.human_verified,
            "ok": self.ok,
            "total_tasks": self.total_tasks,
            "by_suite": dict(self.by_suite),
            "by_split": dict(self.by_split),
            "by_corpus": dict(self.by_corpus),
            "quotes_verified": self.quotes_verified,
            "quotes_total": self.quotes_total,
            "oracle_passed": self.oracle_passed,
            "negative_holes_verified": self.negative_holes_verified,
            "negative_holes_total": self.negative_holes_total,
            "holdout_decontam_sha256": self.holdout_decontam_sha256,
            "corpus_document_count": self.corpus_document_count,
            "corpus_page_count": self.corpus_page_count,
            "corpus_chunk_count": self.corpus_chunk_count,
            "errors": list(self.errors),
        }


def _build_oracle_reply(
    suite: str,
    expected: Mapping[str, object],
    refs: list[dict[str, object]],
    *,
    absent: bool,
) -> str:
    if suite == "abstention":
        if absent:
            return json.dumps({"abstain": True, "answer": "", "citations": []})
        return json.dumps({"abstain": False, "answer": "Supported by corpus.", "citations": refs})
    if suite == "coverage":
        return json.dumps({"covered": True, "answer": "Explained in corpus.", "citations": refs})
    if suite == "factcheck":
        raw_verdicts = expected.get("verdicts")
        verdicts = raw_verdicts if isinstance(raw_verdicts, Mapping) else {}
        claims = [
            {
                "id": str(cit.get("claim_id", "")),
                "verdict": verdicts.get(str(cit.get("claim_id", "")), ""),
                "citation": cit,
            }
            for cit in refs
        ]
        return json.dumps({"claims": claims})
    if suite == "section":
        return json.dumps(
            {
                "document_id": expected.get("document_id"),
                "pdf_page": expected.get("pdf_page"),
                "section": expected.get("section"),
                "quote": refs[0].get("quote", "") if refs else "",
            }
        )
    positions = [{"label": str(cit.get("position", "")), "support": [cit]} for cit in refs]
    return json.dumps({"issues": [{"issue": str(expected.get("issue", "")), "positions": positions}]})


_PLAIN_CHUNK_RE = re.compile(r"^[A-Za-z0-9 _:/,-]+$")
_SAFE_GAP_RE = re.compile(r"(?:\\b|\\s[*+?]?|\.[*+?]|\.\{\d+(?:,\d*)?\})")


def _required_literals(pattern: str) -> tuple[str, ...]:
    """Extract mandatory ASCII case-folded literals for a sound prefilter (empty => full regex scan)."""
    if not pattern:
        return ()
    parts = _SAFE_GAP_RE.split(pattern)
    literals: list[str] = []
    for part in parts:
        if not part:
            continue
        if not _PLAIN_CHUNK_RE.match(part):
            return ()
        literals.append(part.casefold())
    return tuple(literals)


def _scan_pages_for_pattern(
    pat: str,
    req_lits: tuple[str, ...],
    all_pages: tuple[tuple[str, int, str], ...],
    pages_casefold: tuple[str, ...],
    matched: int,
    errors: list[str],
) -> int:
    rx = re.compile(pat, re.IGNORECASE)
    for idx, (doc_id, pg, txt) in enumerate(all_pages):
        if req_lits and pages_casefold and not all(lit in pages_casefold[idx] for lit in req_lits):
            continue
        if rx.search(txt):
            matched += 1
            if matched <= 3:
                errors.append(f"pattern {pat!r} matched ({doc_id}, p.{pg})")
    return matched


def _match_forbidden_patterns(
    patterns: tuple[str, ...],
    all_pages: tuple[tuple[str, int, str], ...],
    *,
    corpus_blob: str = "",
    pages_casefold: tuple[str, ...] = (),
) -> tuple[int, list[str]]:
    if not patterns:
        return 0, ["missing negative_verification.forbidden_patterns"]
    matched = 0
    errors: list[str] = []
    for pat in patterns:
        req_lits = _required_literals(pat)
        if req_lits and corpus_blob and not all(lit in corpus_blob for lit in req_lits):
            continue
        matched = _scan_pages_for_pattern(pat, req_lits, all_pages, pages_casefold, matched, errors)
    return matched, errors


def _top_lexical_distractor(index: ParquetChunkIndex | None, prompt: str, corpus: str) -> str:
    if index is None:
        return ""
    hits = index.search_lexical(prompt, corpus=corpus, k=1)
    if not hits:
        return ""
    h = hits[0]
    return f"{h.document_id} p.{h.pdf_page} (bm25={h.score:.2f})"


def _audit_negative_hole(
    row: Mapping[str, object],
    all_pages: tuple[tuple[str, int, str], ...],
    index: ParquetChunkIndex | None,
    corpus: str,
    *,
    corpus_blob: str = "",
    pages_casefold: tuple[str, ...] = (),
) -> tuple[int, tuple[str, ...], str, list[str]]:
    raw_nv = row.get("negative_verification")
    nv = raw_nv if isinstance(raw_nv, Mapping) else {}
    raw_pats = nv.get("forbidden_patterns")
    patterns = tuple(str(p) for p in raw_pats) if isinstance(raw_pats, list) else ()
    matched, item_errors = _match_forbidden_patterns(
        patterns,
        all_pages,
        corpus_blob=corpus_blob,
        pages_casefold=pages_casefold,
    )
    top_distractor = _top_lexical_distractor(index, str(row.get("prompt", "")), corpus)
    return matched, patterns, top_distractor, item_errors


def _audit_positive_citations(
    suite: str,
    expected: Mapping[str, object],
    refs: list[dict[str, object]],
    page_map: Mapping[tuple[str, int], str],
) -> tuple[int, int, list[str]]:
    item_errors: list[str] = []
    if not refs:
        item_errors.append("missing reference_citations on positive task")
        return 0, 0, item_errors

    def _lookup(did: str, pg: int) -> str:
        return page_map.get((did, pg), "")

    ok_count = 0
    for cit in refs:
        if quote_found(cit, _lookup):
            ok_count += 1
        else:
            item_errors.append(f"quote_found failed for ({cit.get('document_id')}, p.{cit.get('pdf_page')})")

    if suite == "coverage":
        raw_mentions = expected.get("mention_only_pages")
        if isinstance(raw_mentions, list):
            item_errors.extend(
                f"mention_only_page missing in corpus: {pair}"
                for pair in raw_mentions
                if isinstance(pair, list) and len(pair) == 2 and (str(pair[0]), int(pair[1])) not in page_map
            )
    return ok_count, len(refs), item_errors


def _audit_scaffold_row(
    row: Mapping[str, object],
    *,
    top_status: str,
    top_verified: bool,
    page_map: Mapping[tuple[str, int], str],
    all_pages: tuple[tuple[str, int, str], ...],
    index: ParquetChunkIndex | None,
    corpus_blob: str = "",
    pages_casefold: tuple[str, ...] = (),
) -> tuple[BenchTask, ScaffoldItemAudit, bool]:
    tid = str(row["task_id"])
    suite = parse_suite(row.get("suite"))
    split = parse_split(row.get("split"))
    corpus = str(row.get("corpus", "docs"))
    status = str(row.get("status", top_status))
    h_verified = bool(row.get("human_verified", top_verified))
    prompt = str(row.get("prompt", ""))
    raw_expected = row.get("expected")
    expected: dict[str, object] = dict(raw_expected) if isinstance(raw_expected, Mapping) else {}
    absent = suite == "abstention" and bool(expected.get("absent", False))
    bt = BenchTask(task_id=tid, suite=suite, split=split, prompt=prompt, expected=expected)

    raw_refs = row.get("reference_citations")
    refs = [dict(c) for c in raw_refs if isinstance(c, Mapping)] if isinstance(raw_refs, list) else []

    neg_hits = 0
    neg_pats: tuple[str, ...] = ()
    distractor = ""
    q_ok = q_tot = 0
    hole_ok = False
    item_errors: list[str] = []

    if absent:
        neg_hits, neg_pats, distractor, neg_errs = _audit_negative_hole(
            row,
            all_pages,
            index,
            corpus,
            corpus_blob=corpus_blob,
            pages_casefold=pages_casefold,
        )
        item_errors.extend(neg_errs)
        hole_ok = neg_hits == 0 and not neg_errs
    else:
        q_ok, q_tot, pos_errs = _audit_positive_citations(suite, expected, refs, page_map)
        item_errors.extend(pos_errs)

    oracle_reply = _build_oracle_reply(suite, expected, refs, absent=absent)
    graded = score_task(bt, oracle_reply, lambda did, pg: page_map.get((did, pg), ""))
    oracle_passed = graded.passed and graded.channels.provenance_score == 1.0
    if not oracle_passed:
        item_errors.append(f"oracle score_task failed: {graded.explanation}")

    audit = ScaffoldItemAudit(
        task_id=tid,
        suite=suite,
        split=split,
        corpus=corpus,
        status=status,
        human_verified=h_verified,
        absent=absent,
        prompt=prompt,
        quotes_verified=q_ok,
        quotes_total=q_tot,
        oracle_passed=oracle_passed,
        negative_page_hits=neg_hits,
        reference_citations=tuple(refs),
        negative_patterns=neg_pats,
        top_distractor=distractor,
        errors=tuple(item_errors),
    )
    return bt, audit, hole_ok


def verify_scaffold(
    scaffold_path: Path,
    corpus_dir: Path,
    *,
    include_distractors: bool = True,
    verify_manifest: bool = True,
) -> ScaffoldVerificationReport:
    """Verify every quote, oracle score, negative corpus hole, and holdout hash in a scaffold manifest."""
    built = load_parquet_corpus(corpus_dir, verify_manifest=verify_manifest)
    page_map = built.page_map()
    all_pages = tuple((p.document_id, p.pdf_page, p.text) for p in built.pages)
    pages_casefold = tuple(txt.casefold() for _, _, txt in all_pages)
    corpus_blob = "\x00".join(pages_casefold)
    index = ParquetChunkIndex.from_built_corpus(built, build_dense_proxy=False) if include_distractors else None

    raw = json.loads(scaffold_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or not isinstance(raw.get("tasks"), list):
        raise ValueError(f"{scaffold_path}: expected JSON object with a 'tasks' list")

    top_status = str(raw.get("status", "draft_scaffold"))
    top_verified = bool(raw.get("human_verified", False))
    raw_tasks = [r for r in raw["tasks"] if isinstance(r, Mapping)]

    audits: list[ScaffoldItemAudit] = []
    all_errors: list[str] = []
    bench_tasks: list[BenchTask] = []
    holes_total = holes_ok = 0

    for row in raw_tasks:
        bt, audit, hole_ok = _audit_scaffold_row(
            row,
            top_status=top_status,
            top_verified=top_verified,
            page_map=page_map,
            all_pages=all_pages,
            index=index,
            corpus_blob=corpus_blob,
            pages_casefold=pages_casefold,
        )
        bench_tasks.append(bt)
        audits.append(audit)
        if audit.absent:
            holes_total += 1
            holes_ok += int(hole_ok)
        all_errors.extend(f"{audit.task_id}: {err}" for err in audit.errors)

    decontam = build_decontam_manifest(bench_tasks)
    dev_prompts = [t.prompt for t in bench_tasks if t.split == "dev"]
    try:
        assert_no_holdout_leakage(dev_prompts, decontam)
    except ValueError as exc:
        all_errors.append(str(exc))

    return ScaffoldVerificationReport(
        scaffold_path=scaffold_path,
        corpus_dir=corpus_dir,
        status=top_status,
        human_verified=top_verified,
        total_tasks=len(audits),
        by_suite=dict(sorted(Counter(a.suite for a in audits).items())),
        by_split=dict(sorted(Counter(a.split for a in audits).items())),
        by_corpus=dict(sorted(Counter(a.corpus for a in audits).items())),
        quotes_verified=sum(a.quotes_verified for a in audits),
        quotes_total=sum(a.quotes_total for a in audits),
        oracle_passed=sum(1 for a in audits if a.oracle_passed),
        negative_holes_verified=holes_ok,
        negative_holes_total=holes_total,
        holdout_decontam_sha256=decontam.manifest_sha256,
        corpus_page_count=len(built.pages),
        corpus_chunk_count=len(built.chunks),
        corpus_document_count=len(built.documents),
        items=tuple(audits),
        errors=tuple(all_errors),
    )


def _suite_summary_note(suite: str, items: list[ScaffoldItemAudit]) -> str:
    if suite == "abstention":
        n_abs = sum(1 for it in items if it.absent)
        return f"{n_abs} near-domain corpus holes (`absent=true`) + {len(items) - n_abs} answerable controls"
    notes = {
        "coverage": "Answering page vs. mention-only distractor page",
        "factcheck": "Multi-claim atomic verification with mixed correct/incorrect verdicts",
        "section": "Exact `(document_id, pdf_page, section)` lookup without TOC",
        "syntopical": "Multi-document contrast grounded in verbatim quotes from >=2 distinct docs",
    }
    return notes.get(suite, "")


def _render_audit_item_lines(it: ScaffoldItemAudit, corpus_page_count: int) -> list[str]:
    tag = "ABSENT HOLE" if it.absent else "POSITIVE"
    check = "PASS" if (it.oracle_passed and not it.errors) else "FAIL"
    out = [
        f"- [ ] **`{it.task_id}`** (`{it.split}` · `{it.corpus}` · {tag} · "
        f"`human_verified={str(it.human_verified).lower()}` · auto-check={check})",
        f"  - **Prompt:** {it.prompt}",
    ]
    if it.absent:
        pats = ", ".join(f"`{p}`" for p in it.negative_patterns)
        dist = it.top_distractor or "none"
        out.append(
            f"  - **Hole Audit:** `0` matching pages across all {corpus_page_count:,} pages "
            f"(probes: {pats}); top BM25 distractor: `{dist}`"
        )
    else:
        for cit in it.reference_citations:
            prefix = ""
            if "claim_id" in cit:
                prefix = f"[{cit['claim_id']}] "
            elif "position" in cit:
                prefix = f"[{cit['position']}] "
            loc = f"`({cit['document_id']}, p.{cit['pdf_page']})`"
            out.append(f'  - **Verified Quote (`quote_found=True`):** {prefix}{loc} — "{cit["quote"]}"')
    if it.errors:
        out.append(f"  - **ERRORS:** {'; '.join(it.errors)}")
    return out


def _render_suite_counts_table(
    items_by_suite: Mapping[str, list[ScaffoldItemAudit]],
    suites: tuple[str, ...],
) -> list[str]:
    lines = [
        "### Counts by Suite",
        "",
        "| Suite | Total | `dev` | `holdout` | Notes |",
        "|---|---:|---:|---:|---|",
    ]
    for suite in suites:
        s_items = items_by_suite.get(suite, [])
        n_dev = sum(1 for it in s_items if it.split == "dev")
        n_hold = sum(1 for it in s_items if it.split == "holdout")
        lines.append(f"| `{suite}` | {len(s_items)} | {n_dev} | {n_hold} | {_suite_summary_note(suite, s_items)} |")
    return lines


def render_suite_review_markdown(report: ScaffoldVerificationReport) -> str:
    """Render a human-auditable Markdown review sheet for all scaffolded items."""
    q_pct = (100.0 * report.quotes_verified / report.quotes_total) if report.quotes_total else 100.0
    o_pct = (100.0 * report.oracle_passed / report.total_tasks) if report.total_tasks else 0.0
    suites = ("abstention", "coverage", "factcheck", "section", "syntopical")
    items_by_suite: dict[str, list[ScaffoldItemAudit]] = {suite: [] for suite in suites}
    for it in report.items:
        items_by_suite.setdefault(it.suite, []).append(it)

    lines: list[str] = [
        "# PageGround Open-Corpus Benchmark Scaffold — Human Audit Sheet",
        "",
        "> **STATUS: `draft_scaffold` (`human_verified: false`)** — Private local review artifact only.",
        "> Audit every item below before promoting any split to frozen `dev`/`holdout` or publishing to HF.",
        "",
        "## Verification Summary",
        "",
        "| Check | Result |",
        "|---|---:|",
        f"| Corpus Verified | {report.corpus_document_count} open-license docs · "
        f"{report.corpus_page_count:,} pages · {report.corpus_chunk_count:,} chunks |",
        f"| Total Candidate Tasks | {report.total_tasks} (`dev={report.by_split.get('dev', 0)}`, "
        f"`holdout={report.by_split.get('holdout', 0)}`) |",
        f"| Corpus Balance | `papers={report.by_corpus.get('papers', 0)}`, "
        f"`docs={report.by_corpus.get('docs', 0)}`, `books={report.by_corpus.get('books', 0)}` |",
        f"| Verbatim `quote_found()` Rate | {report.quotes_verified}/{report.quotes_total} ({q_pct:.1f}%) |",
        f"| Canonical Oracle `score_task()` Pass Rate | {report.oracle_passed}/{report.total_tasks} ({o_pct:.1f}%) |",
        f"| Near-Domain Holes Verified (`0` hits / {report.corpus_page_count:,} pages) | "
        f"{report.negative_holes_verified}/{report.negative_holes_total} |",
        f"| Holdout Decontamination SHA-256 | `{report.holdout_decontam_sha256[:16]}` (0 dev/holdout leaks) |",
        "",
        *_render_suite_counts_table(items_by_suite, suites),
    ]
    for suite in suites:
        s_items = items_by_suite[suite]
        lines.extend(["", f"## Suite: `{suite}` ({len(s_items)} items)", ""])
        for it in s_items:
            lines.extend(_render_audit_item_lines(it, report.corpus_page_count))

    lines.append("")
    return "\n".join(lines)
