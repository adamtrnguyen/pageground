"""Dataclass-free `verl 0.10` and `TRL` reward bridge for PageGround provenance RLVR + GDPO.

Kept free of local `@dataclass` definitions so `verl`'s `importlib.util.spec_from_file_location`
loader works cleanly on Python 3.12+ without `sys.modules` lookup errors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from pageground_core.provenance import score_task
from pageground_core.schema import BenchTask, coerce_int, parse_suite


def _parse_gt(ground_truth: str | Mapping[str, object]) -> dict[str, object]:
    if isinstance(ground_truth, Mapping):
        return {str(k): v for k, v in ground_truth.items()}
    parsed = json.loads(ground_truth)
    if not isinstance(parsed, dict):
        raise ValueError("ground_truth must decode to a JSON object")
    return {str(k): v for k, v in parsed.items()}


def _build_lookup(extra_info: Mapping[str, object] | None) -> dict[tuple[str, int], str]:
    if not extra_info:
        return {}
    raw_pages = extra_info.get("pages")
    if not isinstance(raw_pages, list):
        return {}
    out: dict[tuple[str, int], str] = {}
    for row in raw_pages:
        if isinstance(row, Mapping) and row.get("document_id") and isinstance(row.get("pdf_page"), int):
            out[(str(row["document_id"]), int(row["pdf_page"]))] = str(row.get("text") or "")
    return out


def compute_gdpo_channels(
    data_source: str,
    solution_str: str,
    ground_truth: str | Mapping[str, object],
    extra_info: Mapping[str, object] | None = None,
) -> dict[str, float]:
    """Return decoupled `(format, provenance, task, cost, scalar)` channels for GDPO trainers."""
    gt = _parse_gt(ground_truth)
    suite = parse_suite(gt.get("suite") or data_source)
    expected_raw = gt.get("expected")
    expected = expected_raw if isinstance(expected_raw, Mapping) else gt
    task = BenchTask(
        task_id=str(gt.get("task_id") or "rlvr"),
        suite=suite,
        split="train",
        prompt="",
        expected=expected,
    )
    pages = _build_lookup(extra_info)
    t3_calls = coerce_int((extra_info or {}).get("t3_calls"), default=0)
    turns = coerce_int((extra_info or {}).get("turns"), default=1)
    graded = score_task(
        task,
        solution_str,
        lambda doc_id, pg: pages.get((doc_id, pg), ""),
        t3_calls=t3_calls,
        turns=turns,
    )
    out = graded.channels.as_dict()
    out["scalar"] = graded.channels.weighted_scalar()
    return out


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str | Mapping[str, object],
    extra_info: Mapping[str, object] | None = None,
) -> float:
    """Drop-in `verl 0.10` `reward.custom_reward_function.path` entrypoint."""
    return compute_gdpo_channels(data_source, solution_str, ground_truth, extra_info=extra_info)["scalar"]


def trl_reward_func(
    completions: Sequence[object],
    ground_truth: Sequence[str | Mapping[str, object]],
    extra_info: Sequence[Mapping[str, object]] | None = None,
    **_kwargs: object,
) -> list[float]:
    """Drop-in `trl.GRPOTrainer(reward_funcs=[trl_reward_func])` adapter."""
    infos: Sequence[Mapping[str, object] | None] = extra_info if extra_info is not None else [None] * len(completions)
    rewards: list[float] = []
    for comp, gt, info in zip(completions, ground_truth, infos, strict=True):
        if isinstance(comp, list) and comp and isinstance(comp[-1], Mapping):
            text = str(comp[-1].get("content") or "")
        else:
            text = str(comp or "")
        rewards.append(compute_score("pageground", text, gt, extra_info=info))
    return rewards
