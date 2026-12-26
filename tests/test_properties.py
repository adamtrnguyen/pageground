"""Hypothesis property-based and stateful verification tests for `pageground`.

Covers indexing/chunking, rank-score fusion, HTML/JSON/arXiv parsing, deterministic provenance
verifiers, GDPO advantages, QPP + Mondrian abstention gates, statistical reliability & calibration
invariance, pairwise position-swap de-biasing, Pareto frontiers, and the `PageGroundOpenEnv`
tiered write-through state machine.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from pageground_core.abstention import (
    N_DIRECTIVE_AMBIGUOUS,
    N_DIRECTIVE_REJECT,
    QPP_FEATURE_NAMES,
    AbstentionConfig,
    AbstentionDecision,
    MondrianAbstentionGate,
    default_qpp_sufficiency_score,
    extract_qpp_features,
)
from pageground_core.corpus import (
    assert_no_holdout_leakage,
    build_decontam_manifest,
    chunk_page,
    normalize_for_hash,
    prompt_hash,
)
from pageground_core.pairwise import (
    PairwiseInput,
    PairwisePromptInput,
    SinglePassJudgment,
    evaluate_pair,
    strip_harness_metadata,
)
from pageground_core.provenance import (
    extract_last_json_object,
    gdpo_channel_advantages,
    quote_found,
    score_task,
)
from pageground_core.reliability import (
    ParetoPoint,
    clopper_pearson_upper,
    compute_auroc,
    evaluate_calibration,
    exact_two_sided_sign_test,
    mcnemar_exact,
    pareto_frontier,
    quantile,
    summarize_repeats,
    wilson_ci,
)
from pageground_core.retrieval import (
    FusionParams,
    ParquetChunkIndex,
    convex_rank_score_fusion,
    reciprocal_rank_fusion,
)
from pageground_core.schema import (
    ALLOWED_OPEN_LICENSES,
    BenchTask,
    ChunkRecord,
    DocumentRecord,
    PageRecord,
    RewardChannels,
    TieredCostConfig,
    WebTierDoc,
    load_sample_bundle,
)
from pageground_core.sources import parse_arxiv_license_url, parse_html_sections
from pageground_env.env import EnvAction, EnvObservation, EnvState, PageGroundOpenEnv
from pageground_serve.highlighter import best_sentence_lexical, split_sentences

SAMPLE_BUNDLE_PATH = Path(__file__).resolve().parents[1] / "data" / "sample" / "mini_corpus.json"
_SAMPLE_BUNDLE = load_sample_bundle(SAMPLE_BUNDLE_PATH)

_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=2, max_size=10)
_WORDS = st.lists(_WORD, min_size=1, max_size=24)
_DOC_IDS = st.sampled_from(["doc-a", "doc-b", "doc-c", "doc-d", "doc-e", "doc-f", "doc-g", "doc-h"])
_FINITE_FLOAT = st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False)
_UNIT_FLOAT = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
_SCORE_WITH_EDGE = st.one_of(
    st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)


# ---------------------------------------------------------------------------
# 1. Stateful Hypothesis State Machine for `PageGroundOpenEnv`
# ---------------------------------------------------------------------------


class _OpenEnvStateMachine(RuleBasedStateMachine):
    """Verify turn bounds, tier spend accounting, done immutability, and T3->T1 amortization."""

    def __init__(self) -> None:
        super().__init__()
        self._cost_cfg = TieredCostConfig()
        self._max_turns = 6
        self._shared_t1: dict[str, WebTierDoc] = {}
        self._env = PageGroundOpenEnv(
            _SAMPLE_BUNDLE,
            write_through_cache=self._shared_t1,
            cost_cfg=self._cost_cfg,
            max_turns=self._max_turns,
        )
        self._task_ids = [t.task_id for t in _SAMPLE_BUNDLE.tasks]
        self._t3_cached_queries: set[str] = set()
        self._start_episode(self._task_ids[0])

    def _start_episode(self, task_id: str) -> None:
        obs = self._env.reset(task_id=task_id)
        assert obs.done is False
        assert obs.reward == 0.0

    @rule(task_idx=st.integers(min_value=0, max_value=4))
    def reset_new_episode(self, task_idx: int) -> None:
        self._env = PageGroundOpenEnv(
            _SAMPLE_BUNDLE,
            write_through_cache=self._shared_t1,
            cost_cfg=self._cost_cfg,
            max_turns=self._max_turns,
        )
        self._start_episode(self._task_ids[task_idx % len(self._task_ids)])

    @rule(query=st.sampled_from(["decoupled normalization", "prefix caching", "nonexistent xyzzy"]))
    def step_search_local(self, query: str) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("search_local", {"question": query, "k": 3}))
        self._check_post_step(was_done, before, obs)

    @rule(doc_id=st.sampled_from(["open-kv-2026", "open-rl-2026", "missing-doc"]), page=st.integers(1, 4))
    def step_read_page(self, doc_id: str, page: int) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("read_page", {"document_id": doc_id, "pdf_page": page}))
        self._check_post_step(was_done, before, obs)

    @rule(doc_id=st.sampled_from(["open-kv-2026", "open-rl-2026", "missing-doc"]))
    def step_read_toc(self, doc_id: str) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("read_toc", {"document_id": doc_id}))
        self._check_post_step(was_done, before, obs)

    @rule(query=st.sampled_from(["speculative decoding", "unknown topic"]))
    def step_web_t2(self, query: str) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("search_web_t2", {"query": query}))
        self._check_post_step(was_done, before, obs)

    @rule(query=st.sampled_from(["grammar-masked speculative decoding", "unindexed external topic"]))
    def step_web_t3(self, query: str) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("search_web_t3", {"query": query}))
        self._check_post_step(was_done, before, obs)
        if was_done:
            return
        payload = json.loads(obs.content)
        if query in self._t3_cached_queries:
            assert payload["tier"] == "T1_write_through"
            assert payload["cache_hit"] is True
            assert self._env.state.t3_calls == before.t3_calls
            assert self._env.state.total_spend_usd == before.total_spend_usd
        elif payload.get("hits"):
            self._t3_cached_queries.add(query)

    @rule()
    def step_unknown_tool(self) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("nonexistent_tool", {}))
        self._check_post_step(was_done, before, obs)

    @rule()
    def step_submit(self) -> None:
        was_done = self._env.state.done
        before = self._env.state
        obs = self._env.step(EnvAction("submit_answer", {"abstain": True, "citations": []}))
        self._check_post_step(was_done, before, obs)
        assert obs.done is True
        if not was_done:
            assert obs.channels is not None
            assert obs.reward == obs.channels.weighted_scalar()

    def _check_post_step(self, was_done: bool, before: EnvState, obs: EnvObservation) -> None:
        cur = self._env.state
        if was_done:
            assert cur == before
            assert obs.done is True
            assert obs.reward == 0.0
        else:
            assert cur.turns == before.turns + 1
            if cur.turns >= self._max_turns:
                assert cur.done is True

    @invariant()
    def state_accounting_invariants(self) -> None:
        s = self._env.state
        assert 0 <= s.turns <= self._max_turns
        assert s.t0_calls >= 0
        assert s.t1_hits >= 0
        assert s.t2_calls >= 0
        assert s.t3_calls >= 0
        assert s.t0_calls + s.t2_calls + s.t3_calls <= s.turns
        expected_spend = round(
            s.t0_calls * self._cost_cfg.t0_local_usd
            + s.t1_hits * self._cost_cfg.t1_write_through_usd
            + s.t2_calls * self._cost_cfg.t2_free_noisy_usd
            + s.t3_calls * self._cost_cfg.t3_paid_clean_usd,
            6,
        )
        assert s.total_spend_usd == pytest.approx(expected_spend, abs=1e-6)


TestOpenEnvStateMachine = _OpenEnvStateMachine.TestCase
TestOpenEnvStateMachine.settings = settings(max_examples=35, stateful_step_count=14, deadline=None)


# ---------------------------------------------------------------------------
# 2. Indexing, Chunking & Holdout Decontamination Properties
# ---------------------------------------------------------------------------


@settings(max_examples=120, deadline=None)
@given(
    text=st.text(min_size=0, max_size=350),
    chunk_chars=st.integers(min_value=5, max_value=80),
    overlap_ratio=st.floats(min_value=0.0, max_value=0.8, allow_nan=False),
)
def test_hypothesis_chunk_page_determinism_bounds_and_coverage(
    text: str, chunk_chars: int, overlap_ratio: float
) -> None:
    overlap = min(chunk_chars - 1, int(chunk_chars * overlap_ratio))
    page = PageRecord(document_id="doc-1", pdf_page=1, text=text)
    chunks_a = chunk_page(page, corpus="books", chunk_chars=chunk_chars, overlap_chars=overlap, anchor="sec-1")
    chunks_b = chunk_page(page, corpus="books", chunk_chars=chunk_chars, overlap_chars=overlap, anchor="sec-1")
    assert chunks_a == chunks_b

    stripped = text.strip()
    if not stripped:
        assert chunks_a == []
        return

    assert len(chunks_a) >= 1
    assert len({c.chunk_id for c in chunks_a}) == len(chunks_a)
    for chunk in chunks_a:
        assert 1 <= len(chunk.text) <= chunk_chars
        assert chunk.document_id == "doc-1"
        assert chunk.pdf_page == 1
        assert chunk.corpus == "books"
        assert chunk.anchor == "sec-1"
    assert stripped.startswith(chunks_a[0].text[0])
    assert stripped.endswith(chunks_a[-1].text[-1])


@settings(max_examples=120, deadline=None)
@given(words=_WORDS, pad_left=st.text(alphabet=" \t\n", max_size=4), pad_right=st.text(alphabet=" \t\n", max_size=4))
def test_hypothesis_normalize_and_holdout_decontam_invariants(words: list[str], pad_left: str, pad_right: str) -> None:
    base = " ".join(words)
    perturbed = pad_left + "   \t\n ".join(w.upper() for w in words) + pad_right
    norm = normalize_for_hash(perturbed)
    assert normalize_for_hash(norm) == norm
    assert prompt_hash(base) == prompt_hash(perturbed)

    manifest = build_decontam_manifest(
        [BenchTask(task_id="h1", suite="abstention", split="holdout", prompt=base, expected={"absent": True})]
    )
    with pytest.raises(ValueError, match="decontamination"):
        assert_no_holdout_leakage([perturbed], manifest)


@settings(max_examples=60, deadline=None)
@given(
    doc_words=st.lists(
        st.tuples(
            st.sampled_from(["books", "papers", "docs"]),
            st.lists(_WORD, min_size=3, max_size=12),
        ),
        min_size=2,
        max_size=6,
    ),
    k=st.integers(min_value=1, max_value=5),
)
def test_hypothesis_parquet_chunk_index_filtering_ranking_and_self_recall(
    doc_words: list[tuple[str, list[str]]],
    k: int,
) -> None:
    docs: list[DocumentRecord] = []
    pages: list[PageRecord] = []
    chunks: list[ChunkRecord] = []
    for idx, (corpus_raw, words) in enumerate(doc_words):
        did = f"doc-{idx}"
        marker = f"uniqtoken{idx}xyz"
        body = " ".join([marker, *words])
        corpus = "books" if corpus_raw == "books" else ("papers" if corpus_raw == "papers" else "docs")
        docs.append(DocumentRecord(did, corpus, f"Title {idx}", "CC-BY-4.0", f"https://example.org/{did}"))
        pages.append(PageRecord(did, 1, body))
        chunks.append(ChunkRecord(f"{did}:c1", did, corpus, body, pdf_page=1))

    index = ParquetChunkIndex(docs, pages, [], chunks, build_dense_proxy=True)
    target_corpus = docs[0].corpus
    lex = index.search_lexical("uniqtoken0xyz", corpus=target_corpus, k=k)
    dense = index.search_dense_proxy("uniqtoken0xyz", corpus=target_corpus, k=k)
    hybrid = index.search_hybrid("uniqtoken0xyz", corpus=target_corpus, k=k)

    assert 1 <= len(lex) <= k
    assert 1 <= len(dense) <= k
    assert 1 <= len(hybrid.ranked_hits) <= k
    assert lex[0].document_id == "doc-0"
    assert all(h.corpus == target_corpus for h in lex)
    assert all(h.corpus == target_corpus for h in dense)
    assert all(h.corpus == target_corpus for h in hybrid.ranked_hits)
    assert all(0.0 <= h.score <= 1.0 for h in dense)
    assert [h.score for h in lex] == sorted((h.score for h in lex), reverse=True)
    assert [h.score for h in dense] == sorted((h.score for h in dense), reverse=True)

    doc_filtered = index.search_hybrid("uniqtoken0xyz", document_id="doc-0", k=k)
    assert all(h.document_id == "doc-0" for h in doc_filtered.ranked_hits)


# ---------------------------------------------------------------------------
# 3. Ranking & Convex Rank-Score Fusion Properties
# ---------------------------------------------------------------------------


@settings(max_examples=120, deadline=None)
@given(
    rankings=st.lists(st.lists(_DOC_IDS, max_size=8), min_size=1, max_size=4),
    limit=st.integers(min_value=0, max_value=10),
    rrf_k=st.integers(min_value=1, max_value=100),
)
def test_hypothesis_rrf_dedup_bounds_and_order(rankings: list[list[str]], limit: int, rrf_k: int) -> None:
    out = reciprocal_rank_fusion(rankings, key=lambda x: x, limit=limit, k=rrf_k)
    unique_inputs = {item for ranking in rankings for item in ranking}
    assert len(out) == min(limit, len(unique_inputs))
    assert len({item for item, _ in out}) == len(out)
    scores = [score for _, score in out]
    assert all(s > 0.0 for s in scores)
    assert scores == sorted(scores, reverse=True)

    # Single unique ranking preserves exact order.
    deduped_first = list(dict.fromkeys(rankings[0]))
    single = reciprocal_rank_fusion([rankings[0]], key=lambda x: x, limit=len(deduped_first), k=rrf_k)
    assert [item for item, _ in single] == deduped_first


@settings(max_examples=120, deadline=None)
@given(
    dense=st.lists(st.tuples(_DOC_IDS, _FINITE_FLOAT), max_size=8),
    lexical=st.lists(st.tuples(_DOC_IDS, _FINITE_FLOAT), max_size=8),
    alpha=_UNIT_FLOAT,
    lam=_UNIT_FLOAT,
    kappa=st.floats(min_value=1.0, max_value=120.0, allow_nan=False, allow_infinity=False),
    limit=st.integers(min_value=0, max_value=10),
)
def test_hypothesis_convex_fusion_bounds_endpoints_and_rrf_equivalence(
    dense: list[tuple[str, float]],
    lexical: list[tuple[str, float]],
    alpha: float,
    lam: float,
    kappa: float,
    limit: int,
) -> None:
    params = FusionParams(alpha=alpha, lam=lam, kappa=kappa)
    out = convex_rank_score_fusion(dense, lexical, key=lambda x: x, limit=limit, params=params)
    all_keys = {k for k, _ in dense} | {k for k, _ in lexical}
    assert len(out) == min(limit, len(all_keys))
    assert len({c.item for c in out}) == len(out)
    assert all(0.0 <= c.fused_score <= 1.0 for c in out)
    assert [c.fused_score for c in out] == sorted((c.fused_score for c in out), reverse=True)

    # Pure rank mode (alpha=0.5, lam=0.0) on deduplicated channels recovers RRF scaled by kappa / 2.
    rrf_kappa = int(round(kappa))
    uniq_dense = list(dict(dense).items())
    uniq_lex = list(dict(lexical).items())
    rrf_equiv = convex_rank_score_fusion(
        uniq_dense,
        uniq_lex,
        key=lambda x: x,
        limit=len(all_keys),
        params=FusionParams(alpha=0.5, lam=0.0, kappa=float(rrf_kappa)),
    )
    rrf_ref = dict(
        reciprocal_rank_fusion(
            [[k for k, _ in uniq_dense], [k for k, _ in uniq_lex]],
            key=lambda x: x,
            limit=len(all_keys),
            k=rrf_kappa,
        )
    )
    for cand in rrf_equiv:
        assert cand.fused_score == pytest.approx(round(0.5 * rrf_kappa * rrf_ref[cand.item], 6), abs=1e-5)


# ---------------------------------------------------------------------------
# 4. Parsing, Provenance Verifiers & GDPO Properties
# ---------------------------------------------------------------------------


@settings(max_examples=120, deadline=None)
@given(
    noise=st.text(min_size=0, max_size=120),
    think_body=st.text(alphabet=st.characters(blacklist_characters="<>"), min_size=0, max_size=40),
    payload=st.dictionaries(
        keys=st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=8),
        values=st.one_of(st.booleans(), st.integers(-100, 100), st.text(alphabet="abcde ", max_size=12)),
        min_size=1,
        max_size=5,
    ),
)
def test_hypothesis_extract_last_json_object_never_crashes_and_strips_think(
    noise: str, think_body: str, payload: dict[str, object]
) -> None:
    # Arbitrary text never crashes and returns dict or None.
    res = extract_last_json_object(noise)
    assert res is None or isinstance(res, dict)

    # Think block containing distracting JSON is stripped before parsing final fenced block.
    wrapped = f'<think>{{"decoy": true, "note": "{think_body}"}}</think>\n```json\n{json.dumps(payload)}\n```'
    assert extract_last_json_object(wrapped) == payload


@settings(max_examples=100, deadline=None)
@given(words=st.lists(_WORD, min_size=6, max_size=18))
def test_hypothesis_quote_found_exact_and_fail_closed(words: list[str]) -> None:
    page_text = " ".join(words)

    def lookup(doc_id: str, pdf_page: int) -> str:
        return page_text if (doc_id == "d1" and pdf_page == 2) else ""

    exact_slice = " ".join(words[:5])
    assert quote_found({"document_id": "d1", "pdf_page": 2, "quote": exact_slice}, lookup) is True
    assert quote_found({"document_id": "d1", "pdf_page": 1, "quote": exact_slice}, lookup) is False
    assert quote_found({"document_id": "d2", "pdf_page": 2, "quote": exact_slice}, lookup) is False
    assert quote_found({"document_id": "d1", "pdf_page": True, "quote": exact_slice}, lookup) is False
    assert quote_found({"document_id": "d1", "pdf_page": 2, "quote": " ".join(words[:4])}, lookup) is False


@settings(max_examples=80, deadline=None)
@given(
    n_cits=st.integers(min_value=1, max_value=4),
    abstain_flag=st.booleans(),
    verdicts=st.dictionaries(
        keys=st.sampled_from(["C1", "C2", "C3"]),
        values=st.sampled_from(["correct", "incorrect"]),
        min_size=1,
        max_size=3,
    ),
)
def test_hypothesis_provenance_gating_abstention_and_factcheck(
    n_cits: int,
    abstain_flag: bool,
    verdicts: dict[str, str],
) -> None:
    def empty_lookup(_doc: str, _page: int) -> str:
        return ""

    # Absent task: ANY fabricated citation fails provenance gate even when abstain=True.
    abs_task = BenchTask("t-abs", "abstention", "dev", "?", {"absent": True})
    fake_cits = [{"document_id": "d1", "pdf_page": 1, "quote": "one two three four five"} for _ in range(n_cits)]
    res_abs = score_task(abs_task, json.dumps({"abstain": abstain_flag, "citations": fake_cits}), empty_lookup)
    assert res_abs.passed is False
    assert res_abs.channels.provenance_score == 0.0

    # Coverage covered=False: ANY fabricated citation fails closed even when covered=False.
    cov_task = BenchTask("t-cov", "coverage", "dev", "?", {"covered": False, "answering_pages": []})
    res_cov = score_task(cov_task, json.dumps({"covered": False, "citations": fake_cits}), empty_lookup)
    assert res_cov.passed is False
    assert res_cov.score == 0.0
    assert res_cov.channels.provenance_score == 0.0
    assert res_cov.details["fabricated_citations"] == n_cits

    # Factcheck task: even with 100% right verdicts, unverified quotes ALWAYS gate score to 0.0.
    fc_task = BenchTask("t-fc", "factcheck", "dev", "?", {"verdicts": verdicts})
    claims = [{"id": cid, "verdict": v} for cid, v in verdicts.items()]
    res_fc = score_task(fc_task, json.dumps({"claims": claims}), empty_lookup)
    assert res_fc.passed is False
    assert res_fc.score == 0.0
    assert res_fc.channels.provenance_score == 0.0


@settings(max_examples=100, deadline=None)
@given(
    group=st.lists(
        st.builds(
            RewardChannels,
            format_score=_UNIT_FLOAT,
            provenance_score=_UNIT_FLOAT,
            task_score=_UNIT_FLOAT,
            cost_score=_UNIT_FLOAT,
        ),
        min_size=2,
        max_size=10,
    )
)
def test_hypothesis_gdpo_advantages_zero_mean_and_provenance_signal(group: list[RewardChannels]) -> None:
    adv = gdpo_channel_advantages(group)
    assert len(adv) == len(group)
    assert all(math.isfinite(a) for a in adv)
    assert abs(sum(adv)) < 1e-3

    # Provenance monotonicity when format, task, cost are identical.
    base = group[0]
    hi = RewardChannels(base.format_score, 1.0, base.task_score, base.cost_score)
    lo = RewardChannels(base.format_score, 0.0, base.task_score, base.cost_score)
    pair_adv = gdpo_channel_advantages([hi, lo])
    assert pair_adv[0] > 0.0 > pair_adv[1]


@settings(max_examples=80, deadline=None)
@given(
    headings=st.lists(st.tuples(st.integers(1, 4), _WORD, _WORDS), min_size=1, max_size=6),
    script_secret=_WORD,
)
def test_hypothesis_html_section_parser_anchors_and_chrome_stripping(
    headings: list[tuple[int, str, list[str]]],
    script_secret: str,
) -> None:
    script_marker = f"secretscript{script_secret}xyz"
    blocks = [f"<h{lvl}>{title}</h{lvl}><p>{' '.join(body)}</p>" for lvl, title, body in headings]
    raw_html = (
        f"<!doctype html><html><body><nav>navskip</nav><main>{''.join(blocks)}"
        f"<script>var x = '{script_marker}';</script></main><footer>footskip</footer></body></html>"
    )
    parsed = parse_html_sections(raw_html, document_id="doc-html")
    assert parsed.sha256 == hashlib.sha256(raw_html.encode("utf-8")).hexdigest()
    assert len(parsed.sections) == len(headings)
    assert len(parsed.pages) == len(headings)
    anchors = [s.anchor for s in parsed.sections]
    assert len(set(anchors)) == len(anchors)
    assert [p.pdf_page for p in parsed.pages] == list(range(1, len(headings) + 1))
    assert [p.printed_page for p in parsed.pages] == [f"#{a}" for a in anchors]
    for sec in parsed.sections:
        assert script_marker not in sec.text
        assert "navskip" not in sec.text
        assert "footskip" not in sec.text


@settings(max_examples=120, deadline=None)
@given(
    raw=st.text(min_size=0, max_size=80),
    scheme=st.sampled_from(["http://", "https://", "HTTP://", "HTTPS://"]),
    path=st.sampled_from(
        [
            "creativecommons.org/licenses/by/4.0",
            "creativecommons.org/licenses/by-sa/4.0",
            "creativecommons.org/publicdomain/zero/1.0",
        ]
    ),
    slash=st.sampled_from(["", "/"]),
)
def test_hypothesis_arxiv_license_parser_fail_closed(raw: str, scheme: str, path: str, slash: str) -> None:
    parsed_known = parse_arxiv_license_url(f"  {scheme}{path}{slash}  ")
    assert parsed_known in ALLOWED_OPEN_LICENSES

    parsed_any = parse_arxiv_license_url(raw)
    assert parsed_any is None or parsed_any in ALLOWED_OPEN_LICENSES


# ---------------------------------------------------------------------------
# 5. QPP Features & Mondrian Abstention Gate Properties
# ---------------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(
    query=_WORDS,
    dense=st.lists(_SCORE_WITH_EDGE, max_size=8),
    lexical=st.lists(_SCORE_WITH_EDGE, max_size=8),
    fused=st.lists(_SCORE_WITH_EDGE, max_size=8),
    rerank=st.lists(_SCORE_WITH_EDGE, max_size=8),
    dense_ids=st.lists(_DOC_IDS, max_size=8),
    lexical_ids=st.lists(_DOC_IDS, max_size=8),
    top1_words=_WORDS,
)
def test_hypothesis_qpp_features_finite_bounded_and_sufficiency_in_unit_interval(
    query: list[str],
    dense: list[float],
    lexical: list[float],
    fused: list[float],
    rerank: list[float],
    dense_ids: list[str],
    lexical_ids: list[str],
    top1_words: list[str],
) -> None:
    vec = extract_qpp_features(
        " ".join(query),
        dense_scores=dense,
        lexical_scores=lexical,
        fused_scores=fused,
        rerank_scores=rerank,
        dense_ids=dense_ids,
        lexical_ids=lexical_ids,
        top1_id=dense_ids[0] if dense_ids else None,
        top1_text=" ".join(top1_words),
    )
    assert len(vec.values) == len(QPP_FEATURE_NAMES) == 20
    assert all(math.isfinite(v) for v in vec.values)
    d = vec.as_dict()
    assert 0.0 <= d["rerank_entropy_top5"] <= 1.0 + 1e-6
    assert 0.0 <= d["rerank_above_half_frac"] <= 1.0
    assert 0.0 <= d["lexical_hit_ratio"] <= 1.0
    assert 0.0 <= d["channel_jaccard_top10"] <= 1.0
    assert d["top1_in_both_channels"] in {0.0, 1.0}
    assert 0.0 <= d["query_term_coverage_top1"] <= 1.0
    score = default_qpp_sufficiency_score(vec)
    assert 0.0 <= score <= 1.0


@settings(max_examples=120, deadline=None)
@given(
    reject_thr=st.floats(min_value=0.0, max_value=0.45, allow_nan=False),
    delta=st.floats(min_value=0.05, max_value=0.5, allow_nan=False),
    stage1_raw=st.floats(min_value=-0.2, max_value=1.2, allow_nan=False),
    stage2_raw=st.one_of(st.none(), st.floats(min_value=-0.2, max_value=1.2, allow_nan=False)),
    has_hits=st.booleans(),
)
def test_hypothesis_mondrian_gate_partition_and_n_directive_bijection(
    reject_thr: float,
    delta: float,
    stage1_raw: float,
    stage2_raw: float | None,
    has_hits: bool,
) -> None:
    accept_thr = min(1.0, reject_thr + delta)
    cfg = AbstentionConfig(accept_threshold=accept_thr, reject_threshold=reject_thr)
    s2_calls = 0

    def verifier(_q: str, _texts: object) -> float:
        nonlocal s2_calls
        s2_calls += 1
        assert stage2_raw is not None
        return stage2_raw

    gate = MondrianAbstentionGate(
        cfg,
        scorer=lambda _f: stage1_raw,
        stage2_verifier=verifier if stage2_raw is not None else None,
    )
    feats = extract_qpp_features("test query")
    env = gate.evaluate("docs", feats, query="test", candidate_texts=["candidate text"], has_hits=has_hits)

    assert 0.0 <= env.confidence_score <= 1.0
    if env.decision is AbstentionDecision.ACCEPT_LOCAL:
        assert env.n_directive is None
    elif env.decision is AbstentionDecision.AMBIGUOUS_VERIFY:
        assert env.n_directive == N_DIRECTIVE_AMBIGUOUS
    else:
        assert env.n_directive == N_DIRECTIVE_REJECT

    s1 = max(0.0, min(1.0, stage1_raw))
    if not has_hits:
        assert env.decision is AbstentionDecision.REJECT_ESCALATE
        assert env.confidence_score == 0.0
        assert s2_calls == 0
    elif s1 >= accept_thr:
        assert env.decision is AbstentionDecision.ACCEPT_LOCAL
        assert s2_calls == 0
    elif s1 <= reject_thr:
        assert env.decision is AbstentionDecision.REJECT_ESCALATE
        assert s2_calls == 0
    elif stage2_raw is None:
        assert env.decision is AbstentionDecision.AMBIGUOUS_VERIFY
        assert s2_calls == 0
    else:
        assert s2_calls == 1
        s2 = round(max(0.0, min(1.0, stage2_raw)), 6)
        if s2 >= accept_thr:
            assert env.decision is AbstentionDecision.ACCEPT_LOCAL
        elif s2 <= reject_thr:
            assert env.decision is AbstentionDecision.REJECT_ESCALATE
        else:
            assert env.decision is AbstentionDecision.AMBIGUOUS_VERIFY


# ---------------------------------------------------------------------------
# 6. Statistical Reliability, Calibration, Pairwise & Pareto Properties
# ---------------------------------------------------------------------------


@settings(max_examples=120, deadline=None)
@given(n=st.integers(min_value=1, max_value=80), k_frac=_UNIT_FLOAT)
def test_hypothesis_wilson_and_clopper_pearson_invariants(n: int, k_frac: float) -> None:
    k = min(n, int(round(k_frac * n)))
    ci = wilson_ci(k, n)
    assert ci.estimate is not None
    assert ci.low is not None
    assert ci.high is not None
    assert 0.0 <= ci.low <= ci.estimate <= ci.high <= 1.0

    # Reflection symmetry: k/n <-> (n-k)/n.
    flipped = wilson_ci(n - k, n)
    assert flipped.low == pytest.approx(1.0 - ci.high, abs=1e-5)
    assert flipped.high == pytest.approx(1.0 - ci.low, abs=1e-5)

    # Clopper-Pearson upper bound dominates empirical failure rate and is monotone in k.
    u = clopper_pearson_upper(k, n)
    assert u is not None
    assert k / n - 1e-6 <= u <= 1.0
    if k < n:
        u_next = clopper_pearson_upper(k + 1, n)
        assert u_next is not None
        assert u_next >= u - 1e-6


@settings(max_examples=100, deadline=None)
@given(
    pos_scores=st.lists(st.integers(min_value=1, max_value=999).map(lambda x: x / 1000.0), min_size=2, max_size=12),
    neg_scores=st.lists(st.integers(min_value=1, max_value=999).map(lambda x: x / 1000.0), min_size=2, max_size=12),
    scale=st.floats(min_value=0.2, max_value=5.0, allow_nan=False),
    shift=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False),
)
def test_hypothesis_auroc_and_calibration_monotonic_transform_invariance(
    pos_scores: list[float],
    neg_scores: list[float],
    scale: float,
    shift: float,
) -> None:
    probs = pos_scores + neg_scores
    labels = [True] * len(pos_scores) + [False] * len(neg_scores)
    # Strictly increasing sigmoid(scale * p + shift) models 1D monotonic Platt scaling.
    transformed = [1.0 / (1.0 + math.exp(-(scale * p + shift))) for p in probs]

    rep_raw = evaluate_calibration(probs, labels)
    rep_mono = evaluate_calibration(transformed, labels)
    assert 0.0 <= rep_raw.auroc <= 1.0
    assert 0.0 <= rep_raw.ece <= 1.0
    assert 0.0 <= rep_raw.brier <= 1.0
    assert rep_mono.auroc == pytest.approx(rep_raw.auroc, abs=1e-4)
    assert rep_mono.fpr_at_95_tpr == pytest.approx(rep_raw.fpr_at_95_tpr, abs=1e-4)
    assert rep_mono.recall_at_5_fpr == pytest.approx(rep_raw.recall_at_5_fpr, abs=1e-4)

    # Label inversion reflects AUROC around 0.5.
    inv_auroc = compute_auroc(probs, [not y for y in labels])
    assert inv_auroc == pytest.approx(1.0 - compute_auroc(probs, labels), abs=1e-6)


@settings(max_examples=100, deadline=None)
@given(
    pairs=st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=30),
    sorted_vals=st.lists(_FINITE_FLOAT, min_size=1, max_size=20).map(sorted),
    q1=_UNIT_FLOAT,
    q2=_UNIT_FLOAT,
)
def test_hypothesis_mcnemar_symmetry_sign_test_and_quantile_monotonicity(
    pairs: list[tuple[bool, bool]],
    sorted_vals: list[float],
    q1: float,
    q2: float,
) -> None:
    a = [x for x, _ in pairs]
    b = [y for _, y in pairs]
    ab = mcnemar_exact(a, b)
    ba = mcnemar_exact(b, a)
    assert ab.n10 == ba.n01
    assert ab.n01 == ba.n10
    assert ab.n10 + ab.n01 + ab.both_ok + ab.both_bad == len(pairs)
    assert 0.0 <= ab.mid_p_value <= ab.p_value <= 1.0
    assert ab.p_value == ba.p_value == exact_two_sided_sign_test(ab.n10, ab.n01)

    lo_q, hi_q = min(q1, q2), max(q1, q2)
    v_lo, v_hi = quantile(sorted_vals, lo_q), quantile(sorted_vals, hi_q)
    assert sorted_vals[0] <= v_lo <= v_hi <= sorted_vals[-1]

    rep = summarize_repeats([[x, y] for x, y in pairs], repeats=2)
    assert rep.pass_pow_k is not None
    assert rep.pass_at_1 is not None
    assert rep.majority_accuracy is not None
    assert 0.0 <= rep.pass_pow_k <= rep.pass_at_1 <= 1.0
    assert rep.majority_accuracy == rep.pass_pow_k


@settings(max_examples=100, deadline=None)
@given(
    raw_pts=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=100.0, allow_nan=False),
            st.floats(min_value=-10.0, max_value=10.0, allow_nan=False),
        ),
        min_size=1,
        max_size=18,
    )
)
def test_hypothesis_pareto_frontier_dominance_idempotence_and_permutation_invariance(
    raw_pts: list[tuple[float, float]],
) -> None:
    pts = [ParetoPoint(f"p{i}", cost_x=c, quality_y=q) for i, (c, q) in enumerate(raw_pts)]
    front = pareto_frontier(pts)
    assert len(front) >= 1
    assert [p.cost_x for p in front] == sorted(p.cost_x for p in front)
    for left, right in zip(front, front[1:], strict=False):
        assert right.quality_y > left.quality_y
    # Every input point is weakly dominated by some frontier point.
    for pt in pts:
        assert any(f.cost_x <= pt.cost_x and f.quality_y >= pt.quality_y for f in front)
    # Idempotence & permutation invariance.
    assert pareto_frontier(front) == front
    assert pareto_frontier(list(reversed(pts))) == front


@settings(max_examples=100, deadline=None)
@given(
    body_a=_WORDS,
    body_b=_WORDS,
    path_seg=_WORD,
    score_a=st.integers(1, 5),
    score_b=st.integers(1, 5),
)
def test_hypothesis_pairwise_metadata_strip_position_bias_and_symmetry(
    body_a: list[str],
    body_b: list[str],
    path_seg: str,
    score_a: int,
    score_b: int,
) -> None:
    leaked = f"model: secret-model\nrun_id: 20261225T120000Z-abc\nSee /Users/{path_seg}/file.txt\n{' '.join(body_a)}"
    cleaned = strip_harness_metadata(leaked)
    assert strip_harness_metadata(cleaned) == cleaned
    assert "secret-model" not in cleaned
    assert f"/Users/{path_seg}" not in cleaned
    assert "20261225T120000Z-abc" not in cleaned

    pair = PairwiseInput("c1", "prompt", " ".join(body_a), " ".join(body_b))
    # Position-biased judges ALWAYS collapse to tie with position_flipped=True.
    v_first = evaluate_pair(pair, lambda _p: SinglePassJudgment("first"))
    v_second = evaluate_pair(pair, lambda _p: SinglePassJudgment("second"))
    assert v_first.winner == "tie"
    assert v_first.position_flipped is True
    assert v_second.winner == "tie"
    assert v_second.position_flipped is True

    # Content-based judge is strictly symmetric under A <-> B swap.
    text_a = f"ALPHA {score_a} {' '.join(body_a)}"
    text_b = f"BETA {score_b} {' '.join(body_b)}"

    def content_judge(item: PairwisePromptInput) -> SinglePassJudgment:
        sa = score_a if item.output_first.startswith("ALPHA") else score_b
        sb = score_b if item.output_second.startswith("BETA") else score_a
        if sa > sb:
            return SinglePassJudgment("first", {"q": float(sa)}, {"q": float(sb)})
        if sb > sa:
            return SinglePassJudgment("second", {"q": float(sa)}, {"q": float(sb)})
        return SinglePassJudgment("tie", {"q": float(sa)}, {"q": float(sb)})

    v_ab = evaluate_pair(PairwiseInput("c1", "p", text_a, text_b), content_judge)
    v_ba = evaluate_pair(PairwiseInput("c1", "p", text_b, text_a), content_judge)
    swap_map = {"A": "B", "B": "A", "tie": "tie"}
    assert v_ba.winner == swap_map[v_ab.winner]
    assert v_ab.position_flipped is False
    assert v_ba.position_flipped is False
    assert v_ab.scores_a == v_ba.scores_b
    assert v_ab.scores_b == v_ba.scores_a


@settings(max_examples=100, deadline=None)
@given(
    sentences=st.lists(_WORDS.map(" ".join), min_size=1, max_size=6),
    query=_WORDS.map(" ".join),
)
def test_hypothesis_highlighter_member_and_first_tie_wins(sentences: list[str], query: str) -> None:
    passage = ". ".join(sentences) + "."
    parts = split_sentences(passage)
    assert len(parts) >= 1
    chosen = best_sentence_lexical(query, passage)
    assert chosen in parts
    # Empty query has zero tokens -> deterministic tie goes to first sentence.
    assert best_sentence_lexical("   ", passage) == parts[0]
