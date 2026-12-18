"""Tests for debiased position-swapped pairwise evaluation and metadata stripping."""

from __future__ import annotations

from pageground_core.pairwise import (
    PairwiseInput,
    PairwisePromptInput,
    SinglePassJudgment,
    evaluate_pair,
    strip_harness_metadata,
    summarize_pairwise,
)


def test_strip_harness_metadata_removes_leaks_and_keeps_content() -> None:
    raw = (
        "model: claude-opus-5-5\n"
        "run_id: 20261218T090000Z-abc\n"
        "See /Users/researcher/private/file.txt for details.\n"
        "Evaluated Claude 3.7 Sonnet on page-grounded citations.\n"
    )
    cleaned = strip_harness_metadata(raw)
    assert "claude-opus-5-5" not in cleaned
    assert "/Users/researcher/private" not in cleaned
    assert "[REDACTED_PATH]" in cleaned
    assert "Evaluated Claude 3.7 Sonnet on page-grounded citations." in cleaned


def test_position_swap_consensus_flip_and_short_circuit() -> None:
    # Always picks whichever side contains "BETTER" -> consistent across AB and BA.
    def fair_judge(item: PairwisePromptInput) -> SinglePassJudgment:
        if "BETTER" in item.output_first:
            return SinglePassJudgment("first", {"grounding": 5}, {"grounding": 2}, "first grounded")
        return SinglePassJudgment("second", {"grounding": 2}, {"grounding": 5}, "second grounded")

    # Biased judge always picks "first" regardless of content -> must collapse to tie!
    def first_biased_judge(_item: PairwisePromptInput) -> SinglePassJudgment:
        return SinglePassJudgment("first", {"grounding": 4}, {"grounding": 3}, "position bias")

    pair = PairwiseInput("c1", "prompt", "baseline answer", "BETTER answer")
    v_fair = evaluate_pair(pair, fair_judge)
    assert v_fair.winner == "B"
    assert not v_fair.position_flipped
    assert v_fair.scores_b["grounding"] == 5.0

    v_bias = evaluate_pair(pair, first_biased_judge)
    assert v_bias.winner == "tie"
    assert v_bias.position_flipped

    v_sc = evaluate_pair(PairwiseInput("c2", "p", "ok", "bad", gate_pass_a=True, gate_pass_b=False), fair_judge)
    assert v_sc.short_circuited
    assert v_sc.winner == "A"

    summary = summarize_pairwise([v_fair, v_bias, v_sc])
    assert summary.n_cases == 3
    assert summary.wins_a == 1
    assert summary.wins_b == 1
    assert summary.ties == 1
    assert summary.position_flips == 1
    assert summary.short_circuited == 1
