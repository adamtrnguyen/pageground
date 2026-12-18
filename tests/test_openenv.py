"""Tests for PageGroundOpenEnv, BM25 backend, T3->T1 write-through amortization, FastAPI, and verl bridge."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from pageground_core.schema import WebTierDoc, load_sample_bundle
from pageground_env.app import create_app
from pageground_env.env import EnvAction, PageGroundOpenEnv
from pageground_env.retrieval import BM25MemoryBackend
from pageground_env.verl_bridge import compute_gdpo_channels, compute_score, trl_reward_func

SAMPLE_BUNDLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_corpus.json"


def test_bm25_backend_search_prefilter_and_toc() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    backend = BM25MemoryBackend.from_bundle(bundle)
    hits = backend.search("decoupled group normalization", corpus="papers")
    assert hits
    assert hits[0].document_id == "open-rl-2026"
    assert hits[0].pdf_page == 2
    assert backend.read_toc("open-kv-2026")
    assert backend.read_toc("open-rl-2026") == []


def test_t3_write_through_amortizes_across_episodes() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    shared_cache: dict[str, WebTierDoc] = {}

    env1 = PageGroundOpenEnv(bundle, write_through_cache=shared_cache)
    env1.reset(task_id="pg-abstention-001")
    obs1 = env1.step(EnvAction("search_web_t3", {"query": "grammar-masked speculative decoding"}))
    payload1 = json.loads(obs1.content)
    assert payload1["tier"] == "T3_paid_clean"
    assert payload1["cache_hit"] is False
    assert env1.state.t3_calls == 1
    assert env1.state.total_spend_usd > 0.0
    assert env1.write_through_size == 1

    # Second episode on the same stream hits T1 write-through memory at $0!
    env2 = PageGroundOpenEnv(bundle, write_through_cache=shared_cache)
    env2.reset(task_id="pg-abstention-001")
    obs2 = env2.step(EnvAction("search_web_t3", {"query": "grammar-masked speculative decoding"}))
    payload2 = json.loads(obs2.content)
    assert payload2["tier"] == "T1_write_through"
    assert payload2["cache_hit"] is True
    assert env2.state.t3_calls == 0
    assert env2.state.t1_hits == 1
    assert env2.state.total_spend_usd == 0.0


def test_fastapi_openenv_lifecycle() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    client = TestClient(create_app(bundle))

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    reset = client.post("/reset", json={"task_id": "pg-section-001"})
    assert reset.status_code == 200
    ep_id = reset.json()["episode_id"]

    step_search = client.post(
        "/step",
        json={"episode_id": ep_id, "tool_name": "search_local", "arguments": {"question": "decoupled normalization"}},
    )
    assert step_search.status_code == 200
    assert not step_search.json()["done"]

    step_submit = client.post(
        "/step",
        json={
            "episode_id": ep_id,
            "tool_name": "submit_answer",
            "arguments": {"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4"},
        },
    )
    assert step_submit.status_code == 200
    body = step_submit.json()
    assert body["done"] is True
    assert body["reward"] > 0.85
    assert body["channels"]["provenance"] == 1.0

    state = client.get(f"/state/{ep_id}")
    assert state.status_code == 200
    assert state.json()["done"] is True


def test_verl_and_trl_reward_bridge() -> None:
    gt = {"suite": "abstention", "expected": {"absent": True, "local_sufficient": False}}
    good = json.dumps({"abstain": True, "citations": []})
    bad = json.dumps({"abstain": False, "citations": []})
    ch_good = compute_gdpo_channels("abstention", good, gt)
    ch_bad = compute_gdpo_channels("abstention", bad, gt)
    assert ch_good["task"] == 1.0
    assert ch_bad["task"] == 0.0
    assert compute_score("abstention", good, gt) > compute_score("abstention", bad, gt)
    assert trl_reward_func([good, bad], [gt, gt]) == [ch_good["scalar"], ch_bad["scalar"]]
