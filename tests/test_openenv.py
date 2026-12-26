"""Tests for PageGroundOpenEnv, BM25 backend, T3->T1 write-through amortization, FastAPI, and verl bridge."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from pageground_core.provenance import PROVENANCE_SCORER_VERSION, score_task
from pageground_core.schema import BenchTask, WebTierDoc, load_sample_bundle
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


def test_openenv_session_eviction_and_concurrent_shared_t1_lock() -> None:
    import concurrent.futures

    bundle = load_sample_bundle(SAMPLE_BUNDLE)
    client = TestClient(create_app(bundle, max_sessions=8, max_completed_states=4))

    finished_ids: list[str] = []
    for i in range(10):
        ep_id = f"ep-{i}"
        reset = client.post("/reset", json={"task_id": "pg-abstention-001", "episode_id": ep_id})
        assert reset.status_code == 200
        step = client.post(
            "/step",
            json={
                "episode_id": ep_id,
                "tool_name": "submit_answer",
                "arguments": {"abstain": True, "citations": []},
            },
        )
        assert step.status_code == 200
        assert step.json()["done"] is True
        finished_ids.append(ep_id)

    # All finished episodes were evicted from active sessions (0 memory leak).
    assert client.get("/healthz").json()["active_sessions"] == 0
    # Most recent completed states remain queryable; older ones past max_completed_states were evicted.
    assert client.get(f"/state/{finished_ids[-1]}").status_code == 200
    assert client.get(f"/state/{finished_ids[-1]}").json()["done"] is True
    assert client.get(f"/state/{finished_ids[0]}").status_code == 404
    # Post-done /step on a retained completed state remains an idempotent done no-op.
    post_done = client.post("/step", json={"episode_id": finished_ids[-1], "tool_name": "read_toc"})
    assert post_done.status_code == 200
    assert post_done.json()["done"] is True

    # Concurrent shared_t1 reads/writes across 8 threads must not race or raise.
    def _worker(worker_idx: int) -> bool:
        ep = client.post("/reset", json={"task_id": "pg-abstention-001", "episode_id": f"conc-{worker_idx}"}).json()[
            "episode_id"
        ]
        r1 = client.post(
            "/step",
            json={
                "episode_id": ep,
                "tool_name": "search_web_t3",
                "arguments": {"query": "grammar-masked speculative decoding"},
            },
        )
        r2 = client.post(
            "/step",
            json={
                "episode_id": ep,
                "tool_name": "search_local",
                "arguments": {"question": "grammar-masked speculative decoding"},
            },
        )
        r3 = client.post(
            "/step",
            json={"episode_id": ep, "tool_name": "submit_answer", "arguments": {"abstain": True, "citations": []}},
        )
        return r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))
    assert all(results)
    assert client.get("/healthz").json()["active_sessions"] == 0
    assert client.get("/healthz").json()["t1_write_through_docs"] >= 1


def test_e2e_verl_parquet_to_verifier_contract(tmp_path: Path) -> None:
    """E2E contract test: real Arrow/Parquet (`verl` schema with JSON-serialized `extra_info.pages`) -> verifier."""
    chat_list_type = pa.list_(pa.struct([pa.field("role", pa.string()), pa.field("content", pa.string())]))
    schema = pa.schema(
        [
            pa.field("data_source", pa.string()),
            pa.field("prompt", chat_list_type),
            pa.field("ability", pa.string()),
            pa.field(
                "reward_model",
                pa.struct([pa.field("style", pa.string()), pa.field("ground_truth", pa.string())]),
            ),
            pa.field(
                "extra_info",
                pa.struct(
                    [
                        pa.field("index", pa.int64()),
                        pa.field("split", pa.string()),
                        pa.field("pages", pa.string()),
                        pa.field("turns", pa.string()),
                        pa.field("t3_calls", pa.string()),
                    ]
                ),
            ),
        ]
    )

    page_kv = "Automatic prefix caching reuses KV blocks across shared system prompts cleanly."
    page_boundary = "Reading cart of war is a bookshelf metaphor in military archives."
    pages_payload = [
        {"document_id": "open-kv-2026", "pdf_page": 2, "text": page_kv},
        {"document_id": "doc-boundary", "pdf_page": 1, "text": page_boundary},
    ]

    records = [
        {
            "data_source": "pageground/abstention",
            "prompt": [{"role": "user", "content": "How does automatic prefix caching reuse KV blocks?"}],
            "ability": "abstention",
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps(
                    {
                        "task_id": "pq-abs-1",
                        "suite": "abstention",
                        "expected": {"absent": False, "local_sufficient": True},
                    }
                ),
            },
            "extra_info": {
                "index": 0,
                "split": "train",
                "pages": json.dumps(pages_payload),
                "turns": "2",
                "t3_calls": "0",
            },
        },
        {
            "data_source": "pageground/abstention",
            "prompt": [{"role": "user", "content": "Quote the exact passage from doc-boundary page 1."}],
            "ability": "abstention",
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps(
                    {
                        "task_id": "pq-abs-2",
                        "suite": "abstention",
                        "expected": {"absent": False, "local_sufficient": True},
                    }
                ),
            },
            "extra_info": {
                "index": 1,
                "split": "train",
                "pages": json.dumps(pages_payload),
                "turns": "1",
                "t3_calls": "1",
            },
        },
        {
            "data_source": "pageground/coverage",
            "prompt": [{"role": "user", "content": "Does the corpus explain B300 FP4 tensor cores?"}],
            "ability": "coverage",
            "reward_model": {
                "style": "rule",
                "ground_truth": json.dumps(
                    {
                        "task_id": "pq-cov-false",
                        "suite": "coverage",
                        "expected": {"covered": False, "answering_pages": []},
                    }
                ),
            },
            "extra_info": {
                "index": 2,
                "split": "train",
                "pages": json.dumps(pages_payload),
                "turns": "1",
                "t3_calls": "0",
            },
        },
    ]

    parquet_path = tmp_path / "verl_rlvr.parquet"
    pq.write_table(pa.Table.from_pylist(records, schema=schema), parquet_path)
    loaded = pq.read_table(parquet_path)
    rows = loaded.to_pylist()
    assert len(rows) == 3
    assert isinstance(rows[0]["extra_info"]["pages"], str)

    # 1. Valid grounded verbatim quote passes with provenance=1.0, task=1.0, and string turns cost reflected.
    valid_sol = json.dumps(
        {
            "abstain": False,
            "citations": [
                {
                    "document_id": "open-kv-2026",
                    "pdf_page": 2,
                    "quote": "Automatic prefix caching reuses KV blocks across shared system prompts",
                }
            ],
        }
    )
    ch_valid = compute_gdpo_channels(
        rows[0]["data_source"],
        valid_sol,
        rows[0]["reward_model"]["ground_truth"],
        extra_info=rows[0]["extra_info"],
    )
    assert ch_valid["format"] == 1.0
    assert ch_valid["provenance"] == 1.0
    assert ch_valid["task"] == 1.0
    assert ch_valid["cost"] == pytest.approx(0.98)

    # Verify list-based extra_info["pages"] produces bit-for-bit identical scores to JSON-serialized pages.
    list_extra = {**rows[0]["extra_info"], "pages": pages_payload}
    assert (
        compute_gdpo_channels(rows[0]["data_source"], valid_sol, rows[0]["reward_model"], extra_info=list_extra)
        == ch_valid
    )

    # 2. Partial-word overlap ("art of war is a book" in "cart of war is a bookshelf") and fabricated quote fail.
    partial_word_sol = json.dumps(
        {
            "abstain": False,
            "citations": [{"document_id": "doc-boundary", "pdf_page": 1, "quote": "art of war is a book"}],
        }
    )
    fabricated_sol = json.dumps(
        {
            "abstain": False,
            "citations": [
                {"document_id": "open-kv-2026", "pdf_page": 2, "quote": "completely fabricated sentence never on page"}
            ],
        }
    )
    ch_partial = compute_gdpo_channels(
        rows[1]["data_source"],
        partial_word_sol,
        rows[1]["reward_model"]["ground_truth"],
        extra_info=rows[1]["extra_info"],
    )
    ch_fab = compute_gdpo_channels(
        rows[1]["data_source"],
        fabricated_sol,
        rows[1]["reward_model"]["ground_truth"],
        extra_info=rows[1]["extra_info"],
    )
    assert ch_partial["provenance"] == 0.0
    assert ch_fab["provenance"] == 0.0
    assert ch_partial["cost"] < 1.0
    assert compute_score(
        rows[0]["data_source"], valid_sol, rows[0]["reward_model"], extra_info=rows[0]["extra_info"]
    ) > (
        compute_score(
            rows[1]["data_source"], partial_word_sol, rows[1]["reward_model"], extra_info=rows[1]["extra_info"]
        )
    )

    # 3. Coverage with covered=False + fabricated citations fails closed (passed=False, score=0.0, provenance=0.0).
    cov_fabricated_sol = json.dumps(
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
    )
    cov_clean_sol = json.dumps({"covered": False, "citations": []})
    cov_gt = json.loads(rows[2]["reward_model"]["ground_truth"])
    cov_task = BenchTask(cov_gt["task_id"], "coverage", "train", "", cov_gt["expected"])
    page_lookup = {(p["document_id"], p["pdf_page"]): p["text"] for p in json.loads(rows[2]["extra_info"]["pages"])}

    graded_cov_bad = score_task(cov_task, cov_fabricated_sol, lambda d, p: page_lookup.get((d, p), ""))
    assert graded_cov_bad.passed is False
    assert graded_cov_bad.score == 0.0
    assert graded_cov_bad.channels.provenance_score == 0.0
    assert graded_cov_bad.details["fabricated_citations"] == 1
    assert graded_cov_bad.details["scorer_version"] == PROVENANCE_SCORER_VERSION

    graded_cov_ok = score_task(cov_task, cov_clean_sol, lambda d, p: page_lookup.get((d, p), ""))
    assert graded_cov_ok.passed is True
    assert graded_cov_ok.score == 1.0
    assert graded_cov_ok.channels.provenance_score == 1.0
    assert graded_cov_ok.details["fabricated_citations"] == 0

    ch_cov_bad = compute_gdpo_channels(
        rows[2]["data_source"],
        cov_fabricated_sol,
        rows[2]["reward_model"]["ground_truth"],
        extra_info=rows[2]["extra_info"],
    )
    ch_cov_ok = compute_gdpo_channels(
        rows[2]["data_source"],
        cov_clean_sol,
        rows[2]["reward_model"]["ground_truth"],
        extra_info=rows[2]["extra_info"],
    )
    assert ch_cov_bad["provenance"] == 0.0
    assert ch_cov_ok["provenance"] == 1.0
    assert ch_cov_ok["scalar"] > ch_cov_bad["scalar"]

    # 4. trl_reward_func works directly with `verl` Parquet columns (`reward_model=` and `extra_info=`)!
    completions = [
        [{"role": "assistant", "content": valid_sol}],
        [{"role": "assistant", "content": partial_word_sol}],
        [{"role": "assistant", "content": cov_fabricated_sol}],
    ]
    trl_via_rm = trl_reward_func(
        completions,
        reward_model=loaded["reward_model"].to_pylist(),
        extra_info=loaded["extra_info"].to_pylist(),
        data_source=loaded["data_source"].to_pylist(),
    )
    trl_via_gt = trl_reward_func(
        completions,
        ground_truth=loaded["reward_model"].to_pylist(),
        extra_info=loaded["extra_info"].to_pylist(),
    )
    assert trl_via_rm == [ch_valid["scalar"], ch_partial["scalar"], ch_cov_bad["scalar"]]
    assert trl_via_gt == trl_via_rm

    # Malformed/empty JSON pages fail closed to provenance=0.0; missing targets raise ValueError.
    bad_pages_ch = compute_gdpo_channels("abstention", valid_sol, rows[0]["reward_model"], extra_info={"pages": "{bad"})
    assert bad_pages_ch["provenance"] == 0.0
    empty_pages_ch = compute_gdpo_channels("abstention", valid_sol, rows[0]["reward_model"], extra_info={"pages": "  "})
    assert empty_pages_ch["provenance"] == 0.0
    with pytest.raises(ValueError, match="ground_truth.*reward_model"):
        trl_reward_func([valid_sol])
