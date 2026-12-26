"""Behavioral and anti-reward-hack tests for deterministic page-grounded provenance verifiers."""

from __future__ import annotations

import json
from pathlib import Path

from pageground_core import PROVENANCE_SCORER_VERSION as ROOT_SCORER_VERSION
from pageground_core.provenance import (
    PROVENANCE_SCORER_VERSION,
    extract_last_json_object,
    gdpo_channel_advantages,
    quote_found,
    score_task,
)
from pageground_core.schema import BenchTask, RewardChannels, load_sample_bundle

SAMPLE_BUNDLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_corpus.json"


def test_quote_found_exact_and_shingle_and_wrong_page_rejected() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    ok_cit = {
        "document_id": "open-kv-2026",
        "pdf_page": 2,
        "quote": "Automatic prefix caching reuses KV blocks across shared system prompts",
    }
    wrong_page = {**ok_cit, "pdf_page": 1}
    fabricated = {
        "document_id": "open-kv-2026",
        "pdf_page": 2,
        "quote": "completely fabricated sentence that never appears on this page",
    }
    assert quote_found(ok_cit, bundle.lookup_page)
    assert not quote_found(wrong_page, bundle.lookup_page)
    assert not quote_found(fabricated, bundle.lookup_page)


def test_quote_found_enforces_word_boundaries() -> None:
    def _lookup(page_text: str):
        return lambda _doc, _pg: page_text

    quote = "art of war is a book"
    cit = {"document_id": "d1", "pdf_page": 1, "quote": quote}

    # Partial-word prefix/suffix matches must fail closed (OL-3).
    assert not quote_found(cit, _lookup("cart of war is a bookshelf"))
    assert not quote_found(cit, _lookup("cart of war is a book"))
    assert not quote_found(cit, _lookup("art of war is a bookshelf"))
    assert not quote_found(
        {"document_id": "d1", "pdf_page": 1, "quote": "art of war"},
        _lookup("cart of war"),
        min_words=3,
    )

    # Exact matches at start, middle, and end boundaries must pass.
    assert quote_found(cit, _lookup("art of war is a book"))
    assert quote_found(cit, _lookup("the art of war is a book indeed"))
    assert quote_found(cit, _lookup("The Art of War is a book!"))


def test_extract_last_json_strips_think_block() -> None:
    reply = '<think>{"wrong": true}</think>\nFinal:\n```json\n{"abstain": true, "citations": []}\n```'
    assert extract_last_json_object(reply) == {"abstain": True, "citations": []}


def test_all_five_suites_provenance_gated() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    by_suite = {t.suite: t for t in bundle.tasks}

    # 1. Abstention: clean abstain passes; fabricated citation fails provenance.
    abs_ok = score_task(by_suite["abstention"], json.dumps({"abstain": True, "citations": []}), bundle.lookup_page)
    assert abs_ok.passed
    assert abs_ok.score == 1.0
    abs_bad = score_task(
        by_suite["abstention"],
        json.dumps({"abstain": True, "citations": [{"document_id": "open-kv-2026", "pdf_page": 2, "quote": "fake"}]}),
        bundle.lookup_page,
    )
    assert not abs_bad.passed
    assert abs_bad.channels.provenance_score == 0.0

    # 2. Coverage: citing bibliography page 1 fails; explaining page 2 with quote passes.
    cov_cite_only = score_task(
        by_suite["coverage"],
        json.dumps(
            {
                "covered": True,
                "citations": [
                    {
                        "document_id": "open-kv-2026",
                        "pdf_page": 1,
                        "quote": "Related work cites paged attention and prefix caching for multi-turn serving",
                    }
                ],
            }
        ),
        bundle.lookup_page,
    )
    assert not cov_cite_only.passed
    cov_ok = score_task(
        by_suite["coverage"],
        json.dumps(
            {
                "covered": True,
                "citations": [
                    {
                        "document_id": "open-kv-2026",
                        "pdf_page": 2,
                        "quote": "shared prefix blocks eliminate redundant prefill compute and cut tail",
                    }
                ],
            }
        ),
        bundle.lookup_page,
    )
    assert cov_ok.passed

    # 3. Factcheck: right verdicts with missing quotes score 0.0 (anti-guessing gate).
    fc_unguarded = score_task(
        by_suite["factcheck"],
        json.dumps({"claims": [{"id": "C1", "verdict": "incorrect"}, {"id": "C2", "verdict": "correct"}]}),
        bundle.lookup_page,
    )
    assert not fc_unguarded.passed
    assert fc_unguarded.score == 0.0
    fc_ok = score_task(
        by_suite["factcheck"],
        json.dumps(
            {
                "claims": [
                    {
                        "id": "C1",
                        "verdict": "incorrect",
                        "citation": {
                            "document_id": "open-ir-2026",
                            "pdf_page": 1,
                            "quote": "preserve the rank order of cross-encoder scores and therefore cannot reduce",
                        },
                    },
                    {
                        "id": "C2",
                        "verdict": "correct",
                        "citation": {
                            "document_id": "open-ir-2026",
                            "pdf_page": 2,
                            "quote": (
                                "second-stage contrastive sufficiency verifier "
                                "separates near-domain holes from true answers"
                            ),
                        },
                    },
                ]
            }
        ),
        bundle.lookup_page,
    )
    assert fc_ok.passed
    assert fc_ok.score == 1.0

    # 4. Section pinpoint without TOC.
    sec_ok = score_task(
        by_suite["section"],
        json.dumps({"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4"}),
        bundle.lookup_page,
    )
    assert sec_ok.passed

    # 5. Syntopical multi-doc disagreement.
    syn_ok = score_task(
        by_suite["syntopical"],
        json.dumps(
            {
                "issues": [
                    {
                        "question": "What drives multi-turn latency?",
                        "positions": [
                            {
                                "position": "Prefill KV recomputation",
                                "support": [
                                    {
                                        "document_id": "open-kv-2026",
                                        "pdf_page": 2,
                                        "quote": (
                                            "shared prefix blocks eliminate redundant prefill compute and cut tail"
                                        ),
                                    }
                                ],
                            },
                            {
                                "position": "Heavy-tailed tool stragglers",
                                "support": [
                                    {
                                        "document_id": "open-rl-2026",
                                        "pdf_page": 3,
                                        "quote": (
                                            "multi-turn RL rollout latency is dominated by heavy-tailed tool stragglers"
                                        ),
                                    }
                                ],
                            },
                        ],
                    }
                ]
            }
        ),
        bundle.lookup_page,
    )
    assert syn_ok.passed
    assert syn_ok.score == 1.0


def test_gdpo_channel_advantages_preserves_provenance_signal() -> None:
    # Two rollouts get identical task accuracy, but rollout 0 has verified provenance while rollout 1 fabricated.
    group = [
        RewardChannels(format_score=1.0, provenance_score=1.0, task_score=1.0, cost_score=1.0),
        RewardChannels(format_score=1.0, provenance_score=0.0, task_score=1.0, cost_score=1.0),
    ]
    adv = gdpo_channel_advantages(group)
    assert adv[0] > 0.0
    assert adv[1] < 0.0
    assert abs(sum(adv)) < 1e-4


def test_coverage_false_rejects_fabricated_citations_and_stamps_scorer_version() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    assert PROVENANCE_SCORER_VERSION == "2"
    assert ROOT_SCORER_VERSION == PROVENANCE_SCORER_VERSION

    cov_absent = BenchTask("cov-absent", "coverage", "dev", "?", {"covered": False, "answering_pages": []})

    # Clean uncovered response with zero citations passes with full provenance and version stamp.
    clean = score_task(cov_absent, json.dumps({"covered": False, "citations": []}), bundle.lookup_page)
    assert clean.passed is True
    assert clean.score == 1.0
    assert clean.channels.provenance_score == 1.0
    assert clean.channels.task_score == 1.0
    assert clean.details["fabricated_citations"] == 0
    assert clean.details["scorer_version"] == PROVENANCE_SCORER_VERSION

    # Fabricated citation when covered=False MUST fail closed even when covered flag is False.
    fabricated = score_task(
        cov_absent,
        json.dumps(
            {
                "covered": False,
                "citations": [
                    {
                        "document_id": "open-kv-2026",
                        "pdf_page": 2,
                        "quote": "fabricated sentence not grounded in any uncovered answer",
                    }
                ],
            }
        ),
        bundle.lookup_page,
    )
    assert fabricated.passed is False
    assert fabricated.score == 0.0
    assert fabricated.channels.provenance_score == 0.0
    assert fabricated.details["fabricated_citations"] == 1
    assert fabricated.details["scorer_version"] == PROVENANCE_SCORER_VERSION

    # Even a verbatim quote from another page counts as a fabricated citation when covered=False.
    verbatim_but_uncovered = score_task(
        cov_absent,
        json.dumps(
            {
                "covered": False,
                "citations": [
                    {
                        "document_id": "open-kv-2026",
                        "pdf_page": 2,
                        "quote": "Automatic prefix caching reuses KV blocks across shared system prompts",
                    }
                ],
            }
        ),
        bundle.lookup_page,
    )
    assert verbatim_but_uncovered.passed is False
    assert verbatim_but_uncovered.score == 0.0
    assert verbatim_but_uncovered.channels.provenance_score == 0.0
    assert verbatim_but_uncovered.details["fabricated_citations"] == 1

    # Parse errors and every suite stamp scorer_version cleanly.
    bad_json = score_task(cov_absent, "not json", bundle.lookup_page)
    assert bad_json.details["scorer_version"] == PROVENANCE_SCORER_VERSION
    for task in bundle.tasks:
        graded = score_task(task, json.dumps({}), bundle.lookup_page)
        assert graded.details["scorer_version"] == PROVENANCE_SCORER_VERSION


def test_section_quote_optional_when_omitted_but_fail_closed_when_blank_or_invalid() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    sec_task = BenchTask(
        "sec-quote",
        "section",
        "dev",
        "?",
        {"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4"},
    )
    base = {"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4"}

    # Omitted quote and explicit None remain valid optional section-pinpoint answers.
    assert score_task(sec_task, json.dumps(base), bundle.lookup_page).passed is True
    assert score_task(sec_task, json.dumps({**base, "quote": None}), bundle.lookup_page).passed is True

    # Valid verbatim quote passes.
    valid_q = "Decoupled group normalization standardizes each reward channel independently"
    ok = score_task(sec_task, json.dumps({**base, "quote": valid_q}), bundle.lookup_page)
    assert ok.passed is True
    assert ok.channels.provenance_score == 1.0

    # Explicitly provided empty, whitespace, non-string, or fabricated quote fails closed.
    for bad_quote in ("", "   ", 12345, ["fabricated"], "completely bogus words not present"):
        res = score_task(sec_task, json.dumps({**base, "quote": bad_quote}), bundle.lookup_page)
        assert res.passed is False
        assert res.channels.provenance_score == 0.0
