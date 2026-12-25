"""Native Inspect AI `@task` and provenance-gated `@scorer` definitions for PageGround."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import TaskState, generate, system_message

from pageground_core.corpus import load_corpus_bundle
from pageground_core.provenance import score_task
from pageground_core.schema import (
    BenchTask,
    CorpusBundle,
    SplitKind,
    SuiteKind,
    parse_split,
    parse_suite,
)

SUITES: Final[tuple[SuiteKind, ...]] = (
    "abstention",
    "coverage",
    "factcheck",
    "section",
    "syntopical",
)

_SYSTEM_PROMPT: Final[str] = (
    "You are a page-grounded research agent. Ground every factual claim in verbatim quotes "
    "from verified `(document_id, pdf_page)` locations. If the corpus does not cover a question, "
    "explicitly abstain (`abstain: true`) with zero fabricated citations. End your reply with a "
    "single ```json code block matching the requested schema."
)


def default_bundle_path() -> Path:
    env_path = os.environ.get("PAGEGROUND_DATA_PATH")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "data" / "sample" / "mini_corpus.json"


def _build_scorer(bundle: CorpusBundle) -> Scorer:
    page_map = bundle.page_map()

    def _lookup(doc_id: str, pdf_page: int) -> str:
        return page_map.get((doc_id, pdf_page), "")

    @scorer(metrics=[mean()])
    def pageground_provenance_scorer() -> Scorer:
        async def _score(state: TaskState, target: Target) -> Score:
            del target
            meta = state.metadata or {}
            expected_raw = meta.get("expected")
            expected: dict[str, object] = (
                {str(k): v for k, v in expected_raw.items()} if isinstance(expected_raw, Mapping) else {}
            )
            bt = BenchTask(
                task_id=str(state.sample_id),
                suite=parse_suite(meta.get("suite")),
                split=parse_split(meta.get("split")),
                prompt=str(state.input_text),
                expected=expected,
            )
            completion = state.output.completion if state.output is not None else ""
            res = score_task(bt, completion, _lookup)
            return Score(
                value=res.score,
                answer=completion[:500],
                explanation=res.explanation,
                metadata={
                    "passed": res.passed,
                    "channels": res.channels.as_dict(),
                    "details": dict(res.details),
                },
            )

        return _score

    return pageground_provenance_scorer()


def build_suite_task(
    suite: SuiteKind,
    *,
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Build an Inspect AI `Task` for SUITE over a JSON bundle or built Parquet corpus + task manifest."""
    source_path = Path(corpus_dir) if corpus_dir else (Path(data_path) if data_path else default_bundle_path())
    resolved_tasks = Path(tasks_path) if tasks_path else None
    bundle = load_corpus_bundle(source_path, tasks_path=resolved_tasks)
    selected = [t for t in bundle.tasks if t.suite == suite and (split is None or t.split == split)]
    samples = [
        Sample(
            id=t.task_id,
            input=t.prompt,
            metadata={
                "suite": t.suite,
                "split": t.split,
                "expected": dict(t.expected),
                **dict(t.metadata),
            },
        )
        for t in selected
    ]
    return Task(
        dataset=MemoryDataset(samples=samples, name=f"pageground_{suite}"),
        solver=[system_message(_SYSTEM_PROMPT), generate()],
        scorer=_build_scorer(bundle),
    )


@task
def abstention(
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Near-domain corpus hole abstention task with content-sufficiency grading."""
    return build_suite_task(
        "abstention", split=split, data_path=data_path, corpus_dir=corpus_dir, tasks_path=tasks_path
    )


@task
def coverage(
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Distinguish pages explaining a mechanism from citation-only bibliography mentions."""
    return build_suite_task("coverage", split=split, data_path=data_path, corpus_dir=corpus_dir, tasks_path=tasks_path)


@task
def factcheck(
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Multi-claim verification against exact verbatim pages."""
    return build_suite_task("factcheck", split=split, data_path=data_path, corpus_dir=corpus_dir, tasks_path=tasks_path)


@task
def section(
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Scoped single-document lookup when embedded TOC is absent."""
    return build_suite_task("section", split=split, data_path=data_path, corpus_dir=corpus_dir, tasks_path=tasks_path)


@task
def syntopical(
    split: SplitKind | None = None,
    data_path: str | None = None,
    corpus_dir: str | None = None,
    tasks_path: str | None = None,
) -> Task:
    """Multi-document disagreement synthesis with page-verified verbatim quotes."""
    return build_suite_task(
        "syntopical", split=split, data_path=data_path, corpus_dir=corpus_dir, tasks_path=tasks_path
    )
