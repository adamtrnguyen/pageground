"""Targeted behavioral tests for error paths, edge cases, async Inspect scorer, and serving contracts."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from inspect_ai.log import EvalConfig, EvalDataset, EvalError, EvalLog, EvalSample, EvalSpec
from inspect_ai.model import ChatMessageUser, ModelName, ModelOutput
from inspect_ai.scorer import Score, Target
from inspect_ai.solver import TaskState
from typer.testing import CliRunner

from pageground_bench.cli import app as bench_cli
from pageground_bench.cli import create_app as create_bench_cli
from pageground_bench.hf_publish import plan_hf_targets, publish_hf_artifacts
from pageground_bench.inspect_io import compare_eval_logs, load_samples_from_eval_log, summarize_eval_log
from pageground_bench.report import render_compare_markdown, render_pareto_markdown
from pageground_bench.scaffold import verify_scaffold
from pageground_bench.tasks import build_suite_task
from pageground_core.abstention import (
    AbstentionConfig,
    AbstentionDecision,
    CalibrationObservation,
    QppFeatureVector,
    calibrate_mondrian_gate,
)
from pageground_core.corpus import CorpusSource, chunk_page, export_corpus_parquet, verify_built_corpus
from pageground_core.pairwise import PairwiseInput, SinglePassJudgment, evaluate_pair
from pageground_core.provenance import gdpo_channel_advantages, score_task
from pageground_core.reliability import (
    ParetoPoint,
    evaluate_calibration,
    mcnemar_exact,
    mondrian_sgr_bounds,
    quantile,
)
from pageground_core.retrieval import FusionParams, ParquetChunkIndex, reciprocal_rank_fusion
from pageground_core.schema import (
    BenchTask,
    CorpusBundle,
    DocumentRecord,
    PageRecord,
    RewardChannels,
    SectionRecord,
    WebTierDoc,
    coerce_int,
    load_sample_bundle,
    load_tasks_file,
)
from pageground_core.sources import (
    ArxivCcBySource,
    CorpusManifest,
    DownloadCache,
    ManifestTarget,
    OpenStaxSource,
    PinnedDocsSource,
    build_corpus_from_manifest,
    extract_pdf_pages_and_toc,
    load_corpus_manifest,
    parse_html_sections,
    read_pdf_page_labels,
)
from pageground_env.app import create_app as create_env_app
from pageground_env.env import EnvAction, PageGroundOpenEnv
from pageground_env.retrieval import BM25MemoryBackend, LanceDBEnvBackend, ParquetCorpusBackend, open_corpus_backend
from pageground_env.verl_bridge import compute_gdpo_channels, trl_reward_func
from pageground_serve import (
    CorpusRegistry,
    CorpusSpec,
    Embedder,
    EmbeddingSpace,
    InMemoryCorpusStore,
    LanceDBBackend,
    ServeSettings,
    ServingRuntime,
    best_sentence,
    best_sentence_from,
    best_sentence_lexical,
)
from pageground_serve import (
    create_app as create_serve_app,
)
from pageground_serve.server import cli as serve_cli
from tests.fakes import FakeLanceDBModule

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_BUNDLE_PATH = REPO_ROOT / "data" / "sample" / "mini_corpus.json"


class _TinyEmbedder(Embedder):
    def space(self) -> EmbeddingSpace:
        return EmbeddingSpace(model_id="test/tiny-2d", dim=2, normalize=True)

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        del is_query
        return [[1.0, 0.0] if "alpha" in t.lower() else [0.0, 1.0] for t in texts]


class _DenseOnlyStore(InMemoryCorpusStore):
    def has_text_index(self) -> bool:
        return False


def test_provenance_edge_cases_all_suites_cost_and_gdpo() -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE_PATH)

    # Unparsable reply and <think>-only reply fail format cleanly.
    t_abs = BenchTask("a1", "abstention", "dev", "?", {"absent": False, "local_sufficient": True})
    bad_parse = score_task(t_abs, "no json here", bundle.lookup_page, t3_calls=2, turns=4)
    assert not bad_parse.passed
    assert bad_parse.channels.format_score == 0.0
    assert bad_parse.channels.cost_score < 0.5
    assert not score_task(t_abs, "<think>internal only</think>", bundle.lookup_page).passed

    # Prose-wrapped raw JSON fallback + abstention positive (absent=False) branches.
    raw_abstain = score_task(t_abs, 'Here is my answer: {"abstain": true, "citations": []}', bundle.lookup_page)
    assert not raw_abstain.passed
    assert raw_abstain.score == 0.0
    ok_quote = "Automatic prefix caching reuses KV blocks across shared system prompts"
    pos_ok = score_task(
        t_abs,
        json.dumps(
            {"abstain": False, "citations": [{"document_id": "open-kv-2026", "pdf_page": 2, "quote": ok_quote}]}
        ),
        bundle.lookup_page,
    )
    assert pos_ok.passed
    assert pos_ok.score == 1.0

    # Coverage with covered=False expects no citations.
    t_cov = BenchTask("c1", "coverage", "dev", "?", {"covered": False, "answering_pages": []})
    cov_false = score_task(t_cov, json.dumps({"covered": False, "citations": []}), bundle.lookup_page)
    assert cov_false.passed
    assert cov_false.channels.provenance_score == 1.0

    # Factcheck empty verdicts fails closed.
    t_fc_empty = BenchTask("f0", "factcheck", "dev", "?", {"verdicts": {}})
    assert not score_task(t_fc_empty, json.dumps({"claims": []}), bundle.lookup_page).passed

    # Section with valid page but fabricated quote fails provenance; doc+page without section gets partial credit.
    t_sec = BenchTask("s1", "section", "dev", "?", {"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4"})
    bad_sec_q = score_task(
        t_sec,
        json.dumps(
            {"document_id": "open-rl-2026", "pdf_page": 2, "section": "2.4", "quote": "fabricated five words here now"}
        ),
        bundle.lookup_page,
    )
    assert not bad_sec_q.passed
    assert bad_sec_q.channels.provenance_score == 0.0
    wrong_sec = score_task(
        t_sec,
        json.dumps({"document_id": "open-rl-2026", "pdf_page": 2, "section": "9.9"}),
        bundle.lookup_page,
    )
    assert not wrong_sec.passed
    assert wrong_sec.channels.task_score == 0.5

    # Syntopical with insufficient distinct verified documents fails.
    t_syn = BenchTask("sy1", "syntopical", "dev", "?", {"min_docs": 2, "min_issues": 1})
    one_doc = score_task(
        t_syn,
        json.dumps(
            {
                "issues": [
                    {"positions": [{"support": [{"document_id": "open-kv-2026", "pdf_page": 2, "quote": ok_quote}]}]}
                ]
            }
        ),
        bundle.lookup_page,
    )
    assert not one_doc.passed
    assert one_doc.details["verified_docs"] == 1

    # Bool `pdf_page=True` must NEVER match `want_page=1` in section or coverage scoring.
    t_sec_p1 = BenchTask("s-bool", "section", "dev", "?", {"document_id": "open-rl-2026", "pdf_page": 1, "section": ""})
    bool_sec = score_task(t_sec_p1, json.dumps({"document_id": "open-rl-2026", "pdf_page": True}), bundle.lookup_page)
    assert not bool_sec.passed
    assert bool_sec.details["page_ok"] is False

    t_cov_p1 = BenchTask("c-bool", "coverage", "dev", "?", {"covered": True, "answering_pages": [["open-kv-2026", 1]]})
    bool_cov = score_task(
        t_cov_p1,
        json.dumps(
            {"covered": True, "citations": [{"document_id": "open-kv-2026", "pdf_page": True, "quote": ok_quote}]}
        ),
        bundle.lookup_page,
    )
    assert not bool_cov.passed
    assert bool_cov.details["answering_page"] is False

    # GDPO empty group and zero-variance group return clean zero lists.
    assert gdpo_channel_advantages([]) == []
    same = RewardChannels(1.0, 1.0, 1.0, 1.0)
    assert gdpo_channel_advantages([same, same]) == [0.0, 0.0]


def test_pairwise_reliability_schema_and_abstention_validation_errors(tmp_path: Path) -> None:
    # Pairwise short-circuit paths (B wins, both fail -> tie, short_circuit disabled).
    called = 0

    def counting_judge(_item: object) -> SinglePassJudgment:
        nonlocal called
        called += 1
        return SinglePassJudgment("tie", {"grounding": 3.0}, {"grounding": 3.0})

    v_b = evaluate_pair(PairwiseInput("c1", "p", "a", "b", gate_pass_a=False, gate_pass_b=True), counting_judge)
    v_tie = evaluate_pair(PairwiseInput("c2", "p", "a", "b", gate_pass_a=False, gate_pass_b=False), counting_judge)
    assert v_b.winner == "B"
    assert v_b.short_circuited is True
    assert v_tie.winner == "tie"
    assert v_tie.short_circuited is True
    assert called == 0

    v_no_sc = evaluate_pair(
        PairwiseInput("c3", "p", "a", "b", gate_pass_a=False, gate_pass_b=True),
        counting_judge,
        short_circuit_gate=False,
    )
    assert v_no_sc.short_circuited is False
    assert called == 2

    # Schema coerce_int & load_tasks_file formats (empty, JSON list, JSONL, invalid).
    assert coerce_int(True, default=7) == 7
    assert coerce_int("12", default=0) == 12
    assert coerce_int("nope", default=5) == 5
    assert coerce_int({}, default=9) == 9

    empty_file = tmp_path / "empty.json"
    empty_file.write_text("", encoding="utf-8")
    assert load_tasks_file(empty_file) == ()

    list_file = tmp_path / "tasks.json"
    list_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "t1",
                    "suite": "abstention",
                    "split": "dev",
                    "prompt": "p",
                    "expected_json": '{"absent": true}',
                }
            ]
        ),
        encoding="utf-8",
    )
    assert load_tasks_file(list_file)[0].expected == {"absent": True}

    jsonl_file = tmp_path / "tasks.jsonl"
    jsonl_file.write_text(
        json.dumps({"task_id": "t2", "suite": "section", "split": "holdout", "prompt": "q"}) + "\n",
        encoding="utf-8",
    )
    assert load_tasks_file(jsonl_file)[0].split == "holdout"

    bad_tasks = tmp_path / "bad.json"
    bad_tasks.write_text('"not-a-list-or-dict"', encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported task manifest"):
        load_tasks_file(bad_tasks)

    # Reliability & abstention validation errors + fail-closed calibration fallback.
    subnormal_pair = [1.523347951708478e-245, 1.523347951708478e-245]
    assert quantile(subnormal_pair, 0.2742331546161388) == subnormal_pair[0]
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_exact([True], [True, False])
    with pytest.raises(ValueError, match="non-empty"):
        evaluate_calibration([], [])
    with pytest.raises(ValueError, match="identical length"):
        mondrian_sgr_bounds(["a"], [True, False], [False])
    with pytest.raises(ValueError, match="target_risk"):
        AbstentionConfig(target_risk=1.0)
    with pytest.raises(ValueError, match="confidence"):
        AbstentionConfig(confidence=0.0)
    with pytest.raises(ValueError, match="expected 20 QPP"):
        QppFeatureVector(values=(0.0,))
    with pytest.raises(ValueError, match="finite floats"):
        QppFeatureVector(values=(float("nan"),) + (0.0,) * 19)
    with pytest.raises(ValueError, match="RRF k"):
        reciprocal_rank_fusion([["a"]], key=lambda x: x, limit=1, k=0)
    with pytest.raises(ValueError, match="lam"):
        FusionParams(lam=1.5)
    with pytest.raises(ValueError, match="kappa"):
        FusionParams(kappa=0.0)

    # Finite calibration data where no threshold meets target_risk=0.01 fails closed.
    cal = calibrate_mondrian_gate(
        [CalibrationObservation("books", 0.5, True), CalibrationObservation("books", 0.4, False)],
        target_risk=0.01,
        confidence=0.95,
    )
    assert cal.by_corpus["books"].accept_threshold >= 0.65


def test_corpus_chunking_manifest_and_sources_error_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="chunk_chars"):
        chunk_page(PageRecord("d1", 1, "hello"), corpus="docs", chunk_chars=10, overlap_chars=10)
    assert chunk_page(PageRecord("d1", 1, "   "), corpus="docs") == []

    # verify_built_corpus fail-closed error paths.
    empty_dir = tmp_path / "empty_corpus"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="no build_manifest.json"):
        verify_built_corpus(empty_dir)

    bad_manifest = empty_dir / "manifest.json"
    bad_manifest.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        verify_built_corpus(bad_manifest)

    bad_manifest.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="missing manifest_sha256"):
        verify_built_corpus(bad_manifest)

    bad_manifest.write_text(json.dumps({"manifest_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        verify_built_corpus(bad_manifest)

    # Manifest & DownloadCache edge cases (bad schema, duplicate target, cache URL invalidation).
    bad_schema = tmp_path / "bad_schema.toml"
    bad_schema.write_text('schema_version = "99"\nmanifest_id = "x"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_corpus_manifest(bad_schema)

    dup_toml = tmp_path / "dup.toml"
    dup_entry = (
        '[[targets]]\ntarget_id = "d1"\nsource_kind = "docs"\ncorpus = "docs"\n'
        'title = "T"\nspdx_license = "MIT"\ntier = "smoke"\nurl = "https://e.org/1"\nsource_url = "https://e.org/1"\n'
    )
    dup_toml.write_text(f'schema_version = "1"\nmanifest_id = "m"\n{dup_entry}\n{dup_entry}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate target_id"):
        load_corpus_manifest(dup_toml)

    calls: list[str] = []
    cache = DownloadCache(tmp_path / "cache", fetch_bytes=lambda u: (calls.append(u), u.encode("utf-8"))[1])
    t1 = ManifestTarget("d1", "docs", "docs", "Doc", "MIT", "smoke", "https://example.org/v1", "https://example.org/v1")
    t2 = ManifestTarget("d1", "docs", "docs", "Doc", "MIT", "smoke", "https://example.org/v2", "https://example.org/v2")
    r1 = cache.get(t1)
    assert not r1.cache_hit
    assert len(calls) == 1
    # URL change invalidates cached bytes and triggers fresh fetch.
    r2 = cache.get(t2)
    assert not r2.cache_hit
    assert len(calls) == 2
    assert r2.payload == b"https://example.org/v2"
    # Corrupt .meta.json falls back safely to cached file when sha matches.
    cache.meta_path_for(t2).write_text("{corrupt", encoding="utf-8")
    r3 = cache.get(t2)
    assert r3.cache_hit
    assert len(calls) == 2

    # Build format error & jsonl + --build-index error (using unlocked 1-target manifest).
    unlocked_single = CorpusManifest(
        schema_version="1",
        manifest_id="single-unlocked",
        description="Unlocked single target for jsonl + index error check",
        targets=(t1,),
        sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="--build-index requires --format parquet"):
        build_corpus_from_manifest(
            manifest=unlocked_single,
            profile="smoke",
            limit=1,
            out_dir=tmp_path / "jsonl_build",
            cache_dir=tmp_path / "jsonl_cache",
            output_format="jsonl",
            build_index=True,
            fetch_bytes=lambda _u: b"<html><body><h1>Title</h1><p>Body text.</p></body></html>",
        )

    # ArXiv, OpenStax, PDF, and HTML edge cases.
    with pytest.raises(ValueError, match="max_results"):
        ArxivCcBySource(max_results=0)
    with pytest.raises(ValueError, match="limit"):
        OpenStaxSource(limit=-1)
    with pytest.raises(ValueError, match="limit"):
        PinnedDocsSource(limit=-1)
    assert ArxivCcBySource(limit=0, fetch_text=lambda _u: "").planned_targets()
    assert list(ArxivCcBySource(limit=0, fetch_text=lambda _u: "").iter_documents()) == []

    # PDF page labels edge cases + blank page skipping + out-of-range TOC.
    assert read_pdf_page_labels(b"not-a-pdf", 0) == []
    assert read_pdf_page_labels(b"not-a-pdf", 2) == [None, None]
    doc = pymupdf.open()
    doc.new_page()  # blank page
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Only non-blank page text.")
    pdf_raw = doc.tobytes()
    doc.close()
    extracted = extract_pdf_pages_and_toc(pdf_raw, "blank-test")
    assert extracted.page_count == 2
    assert len(extracted.pages) == 1
    assert extracted.pages[0].pdf_page == 2
    assert extracted.has_toc is False

    # HTML without headings falls back to #document; empty HTML yields empty pages/sections; duplicate headings dedupe.
    plain = parse_html_sections("<html><body><p>Body without headings.</p></body></html>", document_id="plain")
    assert len(plain.pages) == 1
    assert plain.sections[0].anchor == "document"
    empty_html = parse_html_sections("<html><body><script>ignored()</script></body></html>", document_id="empty")
    assert empty_html.pages == ()
    assert empty_html.sections == ()
    duped = parse_html_sections(
        "<html><body><main><h2>Overview</h2><p>First.</p><h2>Overview</h2><p>Second.</p></main></body></html>",
        document_id="duped",
    )
    assert [s.anchor for s in duped.sections] == ["overview", "overview-2"]


def test_openenv_error_timeout_t1_and_verl_bridge_contracts(tmp_path: Path) -> None:
    bundle = load_sample_bundle(SAMPLE_BUNDLE_PATH)

    # Empty bundle reset fails fast; step before reset fails fast.
    empty_env = PageGroundOpenEnv(CorpusBundle(documents=(), pages=(), tasks=()))
    with pytest.raises(ValueError, match="no tasks"):
        empty_env.reset()
    unstarted = PageGroundOpenEnv(bundle)
    with pytest.raises(RuntimeError, match="reset"):
        unstarted.step(EnvAction("read_toc", {"document_id": "open-kv-2026"}))

    # Full lifecycle: search_web_t2, T1 hit via search_local & read_page, unknown tool, timeout, post-done no-op.
    shared_cache: dict[str, WebTierDoc] = {}
    env = PageGroundOpenEnv(bundle, write_through_cache=shared_cache, max_turns=4)
    env.reset(task_id="pg-abstention-001")
    obs_t2 = env.step(EnvAction("search_web_t2", {"query": "speculative decoding"}))
    assert json.loads(obs_t2.content)["tier"] == "T2_free_noisy"
    env.step(EnvAction("search_web_t3", {"query": "grammar-masked speculative decoding"}))
    obs_loc = env.step(EnvAction("search_local", {"question": "grammar-masked speculative decoding"}))
    assert json.loads(obs_loc.content)["t1_cache_hits"]
    # Turn 4 hits max_turns timeout -> reward = -0.25, done = True.
    obs_timeout = env.step(EnvAction("read_page", {"document_id": "missing-doc", "pdf_page": 99}))
    assert obs_timeout.done is True
    assert obs_timeout.reward == -0.25
    assert json.loads(obs_timeout.content)["timeout"] is True
    # Subsequent step after done is an immutable no-op.
    obs_after = env.step(EnvAction("unknown_tool", {}))
    assert obs_after.done is True
    assert obs_after.reward == 0.0

    # FastAPI OpenEnv error routes (404 on unknown task_id / episode_id) & non-shared cache isolation.
    client = TestClient(create_env_app(bundle))
    assert client.post("/reset", json={"task_id": "no-such-task"}).status_code == 404
    assert client.post("/step", json={"episode_id": "no-such-ep", "tool_name": "read_toc"}).status_code == 404
    assert client.get("/state/no-such-ep").status_code == 404

    iso = client.post("/reset", json={"task_id": "pg-abstention-001", "share_write_through": False})
    assert iso.status_code == 200
    client.post(
        "/step",
        json={
            "episode_id": iso.json()["episode_id"],
            "tool_name": "search_web_t3",
            "arguments": {"query": "grammar-masked speculative decoding"},
        },
    )
    assert client.get("/healthz").json()["t1_write_through_docs"] == 0

    # verl_bridge JSON string ground_truth, extra_info pages/cost, TRL chat messages, and non-object error.
    gt_str = json.dumps({"suite": "abstention", "expected": {"absent": False, "local_sufficient": True}})
    page_text = "Exact verifiable sentence with enough words on page one."
    sol = json.dumps({"abstain": False, "citations": [{"document_id": "doc-x", "pdf_page": 1, "quote": page_text}]})
    extra = {"pages": [{"document_id": "doc-x", "pdf_page": 1, "text": page_text}], "t3_calls": 1, "turns": 2}
    ch = compute_gdpo_channels("abstention", sol, gt_str, extra_info=extra)
    assert ch["provenance"] == 1.0
    assert ch["task"] == 1.0
    assert ch["cost"] < 1.0
    chat_rewards = trl_reward_func([[{"role": "assistant", "content": sol}]], [gt_str], extra_info=[extra])
    assert chat_rewards == [ch["scalar"]]
    with pytest.raises(ValueError, match="JSON object"):
        compute_gdpo_channels("abstention", sol, "[1, 2, 3]")

    # Retrieval backend edge cases: BM25 blank query, Parquet lexical-only, LanceDBEnvBackend empty/missing.
    bm25 = BM25MemoryBackend.from_bundle(bundle)
    assert bm25.search("   ") == []
    assert bm25.read_page("missing", 1) is None
    with pytest.raises(FileNotFoundError, match="missing LanceDB"):
        open_corpus_backend(tmp_path, mode="lancedb")

    fake_lance = FakeLanceDBModule()
    lance_backend = LanceDBEnvBackend(tmp_path / "empty.lance", lancedb_module=fake_lance)
    assert lance_backend.search("query", k=5) == []
    assert lance_backend.search("   ", k=5) == []
    assert lance_backend.read_page("doc", 1) is None
    assert lance_backend.read_toc("doc") == []


def test_inspect_scorer_async_io_report_scaffold_and_serve_edge_cases(tmp_path: Path) -> None:
    # 1. Execute the real async Inspect AI provenance scorer directly (zero network).
    task = build_suite_task("abstention")
    sample = task.dataset[0]
    raw_scorer = task.scorer
    assert raw_scorer is not None
    scorer_fn = raw_scorer[0] if isinstance(raw_scorer, list) else raw_scorer

    state_ok = TaskState(
        model=ModelName("mock/offline"),
        sample_id=str(sample.id),
        epoch=1,
        input=str(sample.input),
        messages=[ChatMessageUser(content=str(sample.input))],
        metadata=dict(sample.metadata or {}),
        output=ModelOutput.from_content(model="mock/offline", content='{"abstain": true, "citations": []}'),
    )
    score_ok = asyncio.run(scorer_fn(state_ok, Target("")))
    assert score_ok is not None
    assert score_ok.value == 1.0
    assert (score_ok.metadata or {})["passed"] is True

    state_bad = TaskState(
        model=ModelName("mock/offline"),
        sample_id=str(sample.id),
        epoch=1,
        input=str(sample.input),
        messages=[ChatMessageUser(content=str(sample.input))],
        metadata=dict(sample.metadata or {}),
        output=ModelOutput.from_content(model="mock/offline", content='{"abstain": false, "citations": []}'),
    )
    score_bad = asyncio.run(scorer_fn(state_bad, Target("")))
    assert score_bad is not None
    assert score_bad.value == 0.0

    # 2. Inspect I/O score coercions, EvalError handling, in-memory EvalLog, and report Markdown renderers.
    log_a = EvalLog(
        status="success",
        eval=EvalSpec(
            task="pg/test", model="model-a", created="2026-12-25T00:00:00Z", dataset=EvalDataset(), config=EvalConfig()
        ),
        samples=[
            EvalSample(id="s1", epoch=1, input="p1", target="", scores={"s": Score(value=True)}),
            EvalSample(id="s2", epoch=1, input="p2", target="", scores={"s": Score(value="P")}),
            EvalSample(id="s3", epoch=1, input="p3", target="", scores={"s": Score(value={"a": 1.0, "b": 0.0})}),
            EvalSample(
                id="s4",
                epoch=1,
                input="p4",
                target="",
                scores={"s": Score(value="1.0")},
                error=EvalError(message="boom", traceback="", traceback_ansi=""),
            ),
            EvalSample(
                id="s5",
                epoch=1,
                input="p5",
                target="",
                scores={"s": Score(value="not-a-num", metadata={"passed": False})},
            ),
        ],
    )
    _, chosen, rows = load_samples_from_eval_log(log_a)
    assert chosen == "s"
    assert [r.score for r in rows] == [1.0, 0.5, 0.5, 0.0, 0.0]
    assert rows[3].has_error is True
    assert rows[3].passed is False
    rep_a = summarize_eval_log(log_a)
    assert rep_a.log_path == "<memory>"

    log_b = EvalLog(
        status="success",
        eval=EvalSpec(
            task="pg/test", model="model-b", created="2026-12-25T00:00:00Z", dataset=EvalDataset(), config=EvalConfig()
        ),
        samples=[EvalSample(id="s1", epoch=1, input="p1", target="", scores={"s": Score(value="I")})],
    )
    diff = compare_eval_logs(log_a, log_b, n_resamples=200, seed=1)
    assert diff.newly_wrong_ids == ("s1",)
    cmp_md = render_compare_markdown(diff)
    assert "Newly Wrong" in cmp_md
    pareto_md = render_pareto_markdown([ParetoPoint("m1", cost_x=1.0, quality_y=0.8, stage="sft", pass_pow_k=0.75)])
    assert "m1" in pareto_md
    assert "75.0%" in pareto_md

    # 3. Scaffold error detection + HF publish blank namespace + CLI error exit codes.
    corpus_dir = tmp_path / "mini_pq"
    doc = DocumentRecord("d1", "docs", "Doc One", "MIT", "https://example.org/d1")
    page = PageRecord("d1", 1, "PagedAttention maps logical KV blocks cleanly into physical memory.")
    export_corpus_parquet([], corpus_dir)

    # Build minimal valid Parquet corpus with 1 doc.
    class _OneDoc(CorpusSource):
        @property
        def source_name(self) -> str:
            return "one"

        def iter_documents(self) -> list[tuple[DocumentRecord, list[PageRecord], list[SectionRecord]]]:
            return [(doc, [page], [])]

    export_corpus_parquet([_OneDoc()], corpus_dir)
    pq_lex = ParquetCorpusBackend.from_corpus_dir(corpus_dir, hybrid=False)
    assert pq_lex.search("PagedAttention", k=2)

    bad_scaff = tmp_path / "bad_scaffold.json"
    bad_scaff.write_text(
        json.dumps(
            {
                "status": "draft_scaffold",
                "human_verified": False,
                "tasks": [
                    {
                        "task_id": "hole-leak",
                        "suite": "abstention",
                        "split": "dev",
                        "corpus": "docs",
                        "prompt": "Does corpus mention PagedAttention?",
                        "expected": {"absent": True},
                        "negative_verification": {"forbidden_patterns": ["pagedattention"]},
                    },
                    {
                        "task_id": "pos-missing-quote",
                        "suite": "factcheck",
                        "split": "holdout",
                        "corpus": "docs",
                        "prompt": "Does corpus mention PagedAttention?",
                        "expected": {"verdicts": {"C1": "correct"}},
                        "reference_citations": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    bad_report = verify_scaffold(bad_scaff, corpus_dir)
    assert not bad_report.ok
    assert any("matched" in e for e in bad_report.errors)
    assert any("missing reference_citations" in e for e in bad_report.errors)
    assert any("decontamination" in e for e in bad_report.errors)

    with pytest.raises(ValueError, match="non-empty"):
        plan_hf_targets(REPO_ROOT, namespace="   ")

    verified_tasks = tmp_path / "verified_tasks.json"
    verified_tasks.write_text(
        json.dumps(
            {
                "status": "frozen",
                "human_verified": True,
                "tasks": [
                    {
                        "task_id": "v1",
                        "suite": "abstention",
                        "split": "dev",
                        "prompt": "p1",
                        "expected": {"absent": True},
                    },
                    {
                        "task_id": "v2",
                        "suite": "abstention",
                        "split": "holdout",
                        "prompt": "p2",
                        "expected": {"absent": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    publish_hf_artifacts(
        REPO_ROOT, namespace="demo", apply=False, staging_root=tmp_path / "hf_v", tasks_path=verified_tasks
    )
    assert (tmp_path / "hf_v" / "demo__pageground-bench" / "data" / "dev.jsonl").is_file()
    assert (tmp_path / "hf_v" / "demo__pageground-bench" / "data" / "holdout.jsonl").is_file()

    runner = CliRunner()
    assert runner.invoke(bench_cli, ["validate-corpus", "--path", str(tmp_path / "missing.json")]).exit_code != 0
    assert (
        runner.invoke(
            bench_cli,
            ["verify-scaffold", "--scaffold-path", str(bad_scaff), "--corpus-dir", str(corpus_dir), "--json"],
        ).exit_code
        != 0
    )
    assert (
        runner.invoke(
            create_bench_cli(fetch_bytes=lambda _u: b"wrong"),
            [
                "build-corpus",
                "--profile",
                "smoke",
                "--out-dir",
                str(tmp_path / "b"),
                "--cache-dir",
                str(tmp_path / "c"),
                "--no-dry-run",
            ],
        ).exit_code
        != 0
    )

    # 4. Serving config, highlighter, dense-only store, and server error contracts.
    with pytest.raises(ValueError, match="blank"):
        CorpusSpec(name="  ", db_path=":memory:")
    with pytest.raises(ValueError, match="fetch_k"):
        CorpusSpec(name="c", db_path=":memory:", fetch_k=0)
    with pytest.raises(ValueError, match="nprobes"):
        CorpusSpec(name="c", db_path=":memory:", nprobes=-1)
    with pytest.raises(ValueError, match="service_name"):
        ServeSettings(service_name=" ")
    with pytest.raises(ValueError, match="port"):
        ServeSettings(port=70000)
    with pytest.raises(ValueError, match="idle_timeout_s"):
        ServeSettings(idle_timeout_s=-1.0)
    with pytest.raises(ValueError, match="model_id"):
        EmbeddingSpace(model_id=" ", dim=4)
    with pytest.raises(ValueError, match="dim"):
        EmbeddingSpace(model_id="m", dim=0)

    reg = CorpusRegistry([CorpusSpec(name="c1", db_path=":memory:")])
    assert len(reg) == 1
    assert reg.get("c1") is not None
    assert len(reg.specs()) == 1

    assert best_sentence_from([], []) is None
    assert best_sentence_from(["only"], [1.0]) == "only"
    with pytest.raises(ValueError, match="must match"):
        best_sentence_from(["a", "b"], [1.0])
    assert best_sentence("q", "   ", lambda _q, _s: []) is None
    assert best_sentence("q", "Only one sentence.", lambda _q, _s: [1.0]) == "Only one sentence."
    assert best_sentence_lexical("q", "Only one sentence.") == "Only one sentence."

    emb = _TinyEmbedder()
    dense_store = _DenseOnlyStore("demo", [doc], [page], embedder=emb)
    assert dense_store.dense_search([1.0, 0.0], k=0) == []
    assert dense_store.lexical_search("alpha", k=0) == []
    backend = LanceDBBackend(store=dense_store, embedder=emb, reranker=None)
    dense_resp = backend.search("alpha", k=2, rerank=False)
    assert dense_resp.retrieval_mode == "dense-only (no FTS index)"
    no_hits_resp = backend.search("alpha", document_id="nonexistent-doc", k=2)
    assert no_hits_resp.hits == ()
    assert no_hits_resp.abstention.decision is AbstentionDecision.REJECT_ESCALATE

    rt = ServingRuntime(
        settings=ServeSettings(corpora=(CorpusSpec(name="demo", db_path=":memory:"),)),
        registry=CorpusRegistry([CorpusSpec(name="demo", db_path=":memory:")]),
        backends={"demo": backend},
        embedder=emb,
        reranker=None,
    )
    sclient = TestClient(create_serve_app(rt))
    assert sclient.post("/read_page", json={"corpus": "missing", "document_id": "d1", "pdf_page": 1}).status_code == 404
    assert sclient.post("/query", content="{not json", headers={"content-type": "application/json"}).status_code == 400
    assert runner.invoke(serve_cli, ["info"]).exit_code == 0

    # Verify ParquetChunkIndex empty/k<=0 guards (lexical, dense proxy, and hybrid).
    idx = ParquetChunkIndex([doc], [page], [], [], build_dense_proxy=False)
    assert idx.search_lexical("PagedAttention", k=0) == []
    assert idx.search_dense_proxy("PagedAttention", k=5) == []
    empty_hybrid = idx.search_hybrid("PagedAttention", k=0)
    assert empty_hybrid.ranked_hits == ()
    assert empty_hybrid.lexical_hits == ()
    assert empty_hybrid.dense_hits == ()
    assert empty_hybrid.fused_hits == ()
    assert idx.chunk_count == 1
    assert idx.page_count == 1
    assert idx.document_count == 1
