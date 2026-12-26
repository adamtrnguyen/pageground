"""Offline unit and FastAPI contract tests for `pageground-serve` (zero network, typed fakes)."""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pageground_core.schema import DocumentRecord, PageRecord
from pageground_serve import (
    N_DIRECTIVE_AMBIGUOUS,
    N_DIRECTIVE_REJECT,
    QPP_FEATURE_NAMES,
    AbstentionConfig,
    AbstentionDecision,
    CalibrationObservation,
    CorpusRegistry,
    CorpusSpec,
    CorpusStore,
    Embedder,
    EmbeddingSpace,
    FusionParams,
    InMemoryCorpusStore,
    LanceDBBackend,
    LanceDBStore,
    MondrianAbstentionGate,
    PageContent,
    PassageRecord,
    Reranker,
    ServeSettings,
    ServingRuntime,
    TocEntry,
    best_sentence,
    best_sentence_lexical,
    calibrate_mondrian_gate,
    convex_rank_score_fusion,
    create_app,
    default_qpp_sufficiency_score,
    extract_qpp_features,
    reciprocal_rank_fusion,
    split_sentences,
)
from tests.fakes import FakeLanceDBModule, FakeMatchQuery


class _KeywordEmbedder(Embedder):
    """Deterministic unit-norm bag-of-concepts embedder for offline tests."""

    _CONCEPTS = ("attention", "kvcache", "paged", "calibrat", "mondrian", "clopper", "vector", "quantiz")

    def space(self) -> EmbeddingSpace:
        return EmbeddingSpace(model_id="BAAI/bge-m3", dim=len(self._CONCEPTS), normalize=True)

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        del is_query
        out: list[list[float]] = []
        for text in texts:
            low = text.lower()
            vec = [1.0 if stem in low else 0.05 for stem in self._CONCEPTS]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([round(v / norm, 6) for v in vec])
        return out


class _OverlapReranker(Reranker):
    """Deterministic sigmoid token-overlap cross-encoder fake."""

    def model_id(self) -> str:
        return "BAAI/bge-reranker-v2-m3"

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_words = {w for w in query.lower().split() if len(w) > 2}
            d_words = {w for w in doc.lower().split() if len(w) > 2}
            if not q_words:
                scores.append(0.1)
                continue
            overlap = len(q_words & d_words) / len(q_words)
            logit = 6.0 * overlap - 2.5
            scores.append(round(1.0 / (1.0 + math.exp(-logit)), 6))
        return scores


def _sample_docs_and_pages() -> tuple[list[DocumentRecord], list[PageRecord]]:
    docs = [
        DocumentRecord(
            document_id="vllm-paged-attn",
            corpus="papers",
            title="Efficient Memory Management for LLM Serving with PagedAttention",
            license="CC-BY-4.0",
            source_url="https://arxiv.org/abs/2309.06180",
            year=2023,
            page_count=2,
            has_toc=True,
        ),
        DocumentRecord(
            document_id="sgr-mondrian",
            corpus="docs",
            title="Mondrian Selective Prediction and Conformal Bounds",
            license="Apache-2.0",
            source_url="https://example.org/mondrian",
            year=2025,
            page_count=1,
            has_toc=False,
        ),
    ]
    pages = [
        PageRecord(
            document_id="vllm-paged-attn",
            pdf_page=1,
            printed_page="1",
            text=(
                "Large language model serving is memory bound. "
                "PagedAttention partitions the KV-cache into fixed-size blocks so non-contiguous "
                "memory eliminates fragmentation. "
                "This increases batch throughput substantially."
            ),
        ),
        PageRecord(
            document_id="vllm-paged-attn",
            pdf_page=2,
            printed_page="2",
            text=(
                "Block tables map logical KV-cache tokens to physical GPU blocks. "
                "Copy-on-write enables parallel beam search sharing."
            ),
        ),
        PageRecord(
            document_id="sgr-mondrian",
            pdf_page=1,
            printed_page="i",
            text=(
                "Selective classification guarantees bounded false-positive risk per slice. "
                "Mondrian Clopper-Pearson bounds calibrate each corpus threshold independently."
            ),
        ),
    ]
    return docs, pages


def test_config_registry_and_env_settings() -> None:
    spec_a = CorpusSpec(name="open_papers", db_path="/data/open_papers.lance", fetch_k=25)
    spec_b = CorpusSpec(name="tech_docs", db_path="/data/tech_docs.lance", readable=False)
    reg = CorpusRegistry([spec_b, spec_a])
    assert reg.names() == ("open_papers", "tech_docs")
    assert reg.readable_names() == ("open_papers",)
    assert reg.require("open_papers").fetch_k == 25
    assert "open_papers" in reg
    assert "missing" not in reg

    with pytest.raises(ValueError, match="duplicate corpus"):
        CorpusRegistry([spec_a, spec_a])
    with pytest.raises(KeyError, match="unknown corpus"):
        reg.require("unknown")

    settings = ServeSettings.from_env(
        corpora=[spec_a],
        environ={
            "PAGEGROUND_SERVE_NAME": "pg-serve-test",
            "PAGEGROUND_SERVE_HOST": "127.0.0.1",
            "PAGEGROUND_SERVE_PORT": "8301",
            "PAGEGROUND_SERVE_RERANK": "false",
        },
    )
    assert settings.service_name == "pg-serve-test"
    assert settings.port == 8301
    assert settings.rerank is False
    assert settings.registry().names() == ("open_papers",)

    with pytest.raises(ValueError, match="alpha"):
        FusionParams(alpha=1.5)
    with pytest.raises(ValueError, match="abstention thresholds"):
        AbstentionConfig(accept_threshold=0.3, reject_threshold=0.4)


def test_rrf_and_convex_rank_score_fusion() -> None:
    rrf = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], key=lambda x: x, limit=3, k=60)
    assert [item for item, _ in rrf[:2]] == ["a", "b"]
    assert math.isclose(rrf[0][1], rrf[1][1])

    dense = [("d1", 0.95), ("d2", 0.60), ("d3", 0.20)]
    lexical = [("d2", 12.0), ("d3", 5.0), ("d4", 1.0)]

    # Equal-weight pure rank mode (lam=0, alpha=0.5) ranks d2 highest because it leads lexical and is #2 dense.
    rank_only = convex_rank_score_fusion(dense, lexical, key=lambda x: x, limit=4, params=FusionParams(0.5, 0.0, 60.0))
    assert rank_only[0].item in {"d1", "d2"}
    by_id = {c.item: c for c in rank_only}
    assert by_id["d2"].dense_rank == 1
    assert by_id["d2"].lexical_rank == 0
    assert by_id["d1"].lexical_rank is None

    # Dense-only weighting (alpha=1.0, lam=1.0) strictly follows normalized dense score.
    dense_only = convex_rank_score_fusion(dense, lexical, key=lambda x: x, limit=4, params=FusionParams(1.0, 1.0, 60.0))
    assert [c.item for c in dense_only[:3]] == ["d1", "d2", "d3"]
    assert dense_only[0].fused_score == 1.0

    # Lexical-only weighting (alpha=0.0, lam=1.0) strictly follows normalized lexical score.
    lex_only = convex_rank_score_fusion(dense, lexical, key=lambda x: x, limit=4, params=FusionParams(0.0, 1.0, 60.0))
    assert lex_only[0].item == "d2"
    assert lex_only[0].fused_score == 1.0


def test_lexical_and_pluggable_highlighter() -> None:
    passage = (
        "Memory bandwidth limits autoregressive decoding. "
        "PagedAttention stores KV-cache blocks non-contiguously to avoid fragmentation. "
        "Throughput scales with larger effective batch sizes."
    )
    sentences = split_sentences(passage)
    assert len(sentences) == 3

    best = best_sentence_lexical("How does PagedAttention prevent KV-cache fragmentation?", passage)
    assert best is not None
    assert "PagedAttention" in best
    assert "fragmentation" in best

    custom = best_sentence("throughput", passage, lambda _q, sents: [0.1, 0.2, 0.9][: len(sents)])
    assert custom is not None
    assert "Throughput" in custom
    assert best_sentence_lexical("query", "   ") is None


def test_qpp_20_features_and_mondrian_abstention_cascade() -> None:
    strong_qpp = extract_qpp_features(
        "How does PagedAttention eliminate fragmentation?",
        terms="KV-cache blocks",
        dense_scores=[0.92, 0.55, 0.40],
        lexical_scores=[11.4, 3.2],
        fused_scores=[0.95, 0.42, 0.30],
        rerank_scores=[0.96, 0.20, 0.08],
        dense_ids=["c1", "c2", "c3"],
        lexical_ids=["c1", "c4"],
        top1_id="c1",
        top1_text="PagedAttention eliminates KV-cache fragmentation using fixed-size blocks.",
    )
    assert len(QPP_FEATURE_NAMES) == 20
    as_dict = strong_qpp.as_dict()
    assert tuple(as_dict.keys()) == QPP_FEATURE_NAMES
    assert as_dict["top1_in_both_channels"] == 1.0
    assert as_dict["query_term_coverage_top1"] > 0.7
    assert default_qpp_sufficiency_score(strong_qpp) >= 0.70

    # Near-domain absence: high dense score, zero lexical overlap, flat low rerank, missing terms.
    hole_qpp = extract_qpp_features(
        "What is the CUDA kernel warp size in FlashMLA?",
        terms="FlashMLA warp",
        dense_scores=[0.81, 0.79, 0.78],
        lexical_scores=[],
        fused_scores=[0.40, 0.39, 0.38],
        rerank_scores=[0.18, 0.16, 0.15],
        dense_ids=["c9", "c10", "c11"],
        lexical_ids=[],
        top1_id="c9",
        top1_text="PagedAttention partitions KV-cache into fixed-size blocks.",
    )
    assert default_qpp_sufficiency_score(hole_qpp) < 0.25

    # Calibrate per-corpus Mondrian SGR bounds (65 clean positives -> Clopper-Pearson U95 < 0.05).
    obs = [CalibrationObservation("papers", 0.85, True) for _ in range(65)] + [
        CalibrationObservation("papers", 0.15, False) for _ in range(20)
    ]
    profile = calibrate_mondrian_gate(obs, target_risk=0.05, confidence=0.95)
    papers_cal = profile.by_corpus["papers"]
    assert papers_cal.bound.risk_upper_bound is not None
    assert papers_cal.bound.risk_upper_bound <= 0.05
    assert papers_cal.accept_threshold == 0.85

    # Gate decisions: ACCEPT_LOCAL, REJECT_ESCALATE, AMBIGUOUS_VERIFY + Stage-2 override.
    gate = MondrianAbstentionGate(
        AbstentionConfig(accept_threshold=0.65, reject_threshold=0.25),
        calibration=profile,
    )
    accept_env = gate.evaluate("docs", strong_qpp, has_hits=True)
    assert accept_env.decision is AbstentionDecision.ACCEPT_LOCAL
    assert accept_env.n_directive is None

    reject_env = gate.evaluate("docs", hole_qpp, has_hits=True)
    assert reject_env.decision is AbstentionDecision.REJECT_ESCALATE
    assert reject_env.n_directive == N_DIRECTIVE_REJECT

    empty_env = gate.evaluate("docs", strong_qpp, has_hits=False)
    assert empty_env.decision is AbstentionDecision.REJECT_ESCALATE
    assert empty_env.n_directive == N_DIRECTIVE_REJECT

    mid_qpp = extract_qpp_features(
        "PagedAttention throughput",
        dense_scores=[0.60, 0.50],
        lexical_scores=[4.0],
        fused_scores=[0.50],
        rerank_scores=[0.50, 0.45],
        dense_ids=["c1", "c2"],
        lexical_ids=["c2"],
        top1_id="c1",
        top1_text="PagedAttention improves batch decoding latency.",
    )
    amb_env = gate.evaluate("docs", mid_qpp, has_hits=True)
    assert amb_env.decision is AbstentionDecision.AMBIGUOUS_VERIFY
    assert amb_env.n_directive == N_DIRECTIVE_AMBIGUOUS

    # Stage-2 verifier resolves ambiguous band upward or downward.
    promoting_gate = MondrianAbstentionGate(
        AbstentionConfig(accept_threshold=0.65, reject_threshold=0.25),
        stage2_verifier=lambda _q, _texts: 0.91,
    )
    promoted = promoting_gate.evaluate("docs", mid_qpp, query="PagedAttention", candidate_texts=["PagedAttention..."])
    assert promoted.decision is AbstentionDecision.ACCEPT_LOCAL
    assert promoted.stage2_score == 0.91

    rejecting_gate = MondrianAbstentionGate(
        AbstentionConfig(accept_threshold=0.65, reject_threshold=0.25),
        stage2_verifier=lambda _q, _texts: 0.08,
    )
    rejected = rejecting_gate.evaluate("docs", mid_qpp, query="PagedAttention", candidate_texts=["Unrelated text"])
    assert rejected.decision is AbstentionDecision.REJECT_ESCALATE
    assert rejected.n_directive == N_DIRECTIVE_REJECT


def _build_test_runtime(*, with_reranker: bool = True) -> ServingRuntime:
    docs, pages = _sample_docs_and_pages()
    embedder = _KeywordEmbedder()
    reranker = _OverlapReranker() if with_reranker else None
    store = InMemoryCorpusStore("open_library", docs, pages, embedder=embedder)
    backend = LanceDBBackend(store=store, embedder=embedder, reranker=reranker, fetch_k=10)
    spec = CorpusSpec(name="open_library", db_path=":memory:", description="Test open-license corpus")
    settings = ServeSettings(
        service_name="pageground-serve",
        host="127.0.0.1",
        port=8300,
        device="cpu",
        embed_model=embedder.space().model_id,
        rerank_model=reranker.model_id() if reranker is not None else "",
        rerank=with_reranker,
        corpora=(spec,),
    )
    return ServingRuntime(
        settings=settings,
        registry=settings.registry(),
        backends={"open_library": backend},
        embedder=embedder,
        reranker=reranker,
        commit="test-sha",
    )


def test_fastapi_serving_routes_and_wire_contracts() -> None:
    runtime = _build_test_runtime(with_reranker=True)
    client = TestClient(create_app(runtime))

    # 1. /healthcheck
    health = client.get("/healthcheck")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert body["service"] == "pageground-serve"
    assert body["corpora"] == ["open_library"]
    assert body["readable"] == ["open_library"]
    assert body["embed_model"] == "BAAI/bge-m3"
    assert body["rerank_model"] == "BAAI/bge-reranker-v2-m3"
    assert "model_api" in body["capabilities"]

    # 2. /query (hybrid + rerank + lexical highlight + abstention envelope)
    q_resp = client.post(
        "/query",
        json={
            "corpus": "open_library",
            "queries": [{"question": "How does PagedAttention eliminate KV-cache fragmentation?", "terms": "blocks"}],
            "k": 2,
            "rerank": True,
        },
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["corpus"] == "open_library"
    first_result = q_data["results"][0]
    assert first_result["retrieval_mode"] == "hybrid"
    assert len(first_result["hits"]) == 2
    assert first_result["hits"][0]["document_id"] == "vllm-paged-attn"
    assert first_result["hits"][0]["pdf_page"] == 1
    assert "PagedAttention" in first_result["hits"][0]["highlight"]
    assert len(first_result["abstention"]["qpp_features"]) == 20
    assert first_result["abstention"]["decision"] in {
        "ACCEPT_LOCAL",
        "AMBIGUOUS_VERIFY",
        "REJECT_ESCALATE",
    }

    # Unknown corpus -> 404; blank query or extra field -> 400
    assert client.post("/query", json={"corpus": "missing", "queries": [{"question": "hi"}]}).status_code == 404
    assert client.post("/query", json={"corpus": "open_library", "queries": [{"question": "   "}]}).status_code == 400
    bad_extra = client.post("/query", json={"corpus": "open_library", "queries": [{"question": "hi"}], "extra": 1})
    assert bad_extra.status_code == 400

    # 3. /read_page
    page_resp = client.post(
        "/read_page",
        json={"corpus": "open_library", "document_id": "vllm-paged-attn", "pdf_page": 2},
    )
    assert page_resp.status_code == 200
    page_data = page_resp.json()
    assert page_data["printed_page"] == "2"
    assert "Copy-on-write" in page_data["text"]
    assert (
        client.post(
            "/read_page",
            json={"corpus": "open_library", "document_id": "vllm-paged-attn", "pdf_page": 99},
        ).status_code
        == 404
    )

    # 4. /embeddings (exact :8300 wire contract)
    emb_resp = client.post(
        "/embeddings",
        json={"texts": ["PagedAttention memory blocks", "Mondrian bounds"], "input_type": "document"},
    )
    assert emb_resp.status_code == 200
    emb_data = emb_resp.json()
    assert emb_data["embedding_space"] == {"model_id": "BAAI/bge-m3", "dim": 8, "normalize": True}
    assert len(emb_data["vectors"]) == 2
    assert len(emb_data["vectors"][0]) == 8
    assert client.post("/embeddings", json={"texts": [""], "input_type": "document"}).status_code == 400
    assert client.post("/embeddings", json={"texts": ["ok"], "unknown_field": True}).status_code == 400

    # 5. /score-pairs (exact :8300 wire contract)
    pair_resp = client.post(
        "/score-pairs",
        json={
            "pairs": [
                ["PagedAttention fragmentation", "PagedAttention eliminates fragmentation with KV-cache blocks"],
                ["PagedAttention fragmentation", "Cooking pasta in boiling salted water"],
            ]
        },
    )
    assert pair_resp.status_code == 200
    pair_data = pair_resp.json()
    assert pair_data["model_id"] == "BAAI/bge-reranker-v2-m3"
    assert len(pair_data["scores"]) == 2
    assert pair_data["scores"][0] > pair_data["scores"][1]
    assert client.post("/score-pairs", json={"pairs": [["only-one"]]}).status_code == 400

    # 6. Reranker disabled -> /score-pairs returns 501
    no_rerank_client = TestClient(create_app(_build_test_runtime(with_reranker=False)))
    assert no_rerank_client.post("/score-pairs", json={"pairs": [["a", "b"]]}).status_code == 501


def test_store_filtering_toc_unreranked_and_optional_lancedb_extra() -> None:
    from pageground_serve import LanceDBStore

    docs, pages = _sample_docs_and_pages()
    embedder = _KeywordEmbedder()
    store = InMemoryCorpusStore("open_library", docs, pages, embedder=embedder)

    # read_toc honors DocumentRecord.has_toc
    assert len(store.read_toc("vllm-paged-attn")) == 2
    assert store.read_toc("sgr-mondrian") == []

    # document_id filter isolates results cleanly, and rerank=False preserves fused order
    backend = LanceDBBackend(store=store, embedder=embedder, reranker=_OverlapReranker(), fetch_k=10)
    filtered = backend.search("selective conformal risk", document_id="sgr-mondrian", k=3, rerank=False)
    assert len(filtered.hits) == 1
    assert filtered.hits[0].document_id == "sgr-mondrian"
    assert filtered.hits[0].printed_page == "i"

    # Empty query yields empty hits with REJECT_ESCALATE + N-directive
    empty = backend.search("   ", k=3)
    assert empty.hits == ()
    assert empty.abstention.decision is AbstentionDecision.REJECT_ESCALATE
    assert empty.abstention.n_directive == N_DIRECTIVE_REJECT

    # LanceDBStore raises an actionable ImportError when optional `lancedb` extra is absent
    with pytest.raises(ImportError, match="lancedb"):
        LanceDBStore("open_library", ":memory:")


def test_lancedb_store_distance_metrics_fts_and_pages(tmp_path: Path) -> None:
    fake_lancedb = FakeLanceDBModule(with_query_module=True, strict_fts_syntax=True)
    db_path = str(tmp_path / "serve.lance")
    conn = fake_lancedb.connect(db_path)
    chunks_tbl = conn.create_table(
        "chunks",
        [
            {
                "chunk_id": "c1",
                "document_id": "vllm-paged-attn",
                "title": "PagedAttention",
                "pdf_page": 1,
                "printed_page": "1",
                "text": "PagedAttention partitions the KV-cache into fixed-size blocks.",
                "vector": [1.0, 0.0],
            },
            {
                "chunk_id": "c2",
                "document_id": "sgr-mondrian",
                "title": "Mondrian Bounds",
                "pdf_page": 1,
                "printed_page": "i",
                "text": "Mondrian Clopper-Pearson bounds calibrate each corpus threshold.",
                "vector": [3.0, 0.0],
            },
        ],
    )
    conn.create_table(
        "pages",
        [
            {
                "document_id": "vllm-paged-attn",
                "title": "PagedAttention",
                "pdf_page": 1,
                "printed_page": "1",
                "text": "Verbatim page one text.",
            }
        ],
    )
    conn.create_table(
        "toc",
        [
            {
                "document_id": "vllm-paged-attn",
                "title": "1 Introduction",
                "pdf_page": 1,
                "printed_page": "1",
                "level": 1,
            }
        ],
    )

    # Without FTS index, lexical_search returns [] cleanly.
    l2_store = LanceDBStore("open_library", db_path, distance_metric="l2", lancedb_module=fake_lancedb)
    assert l2_store.has_text_index() is False
    assert l2_store.lexical_search("PagedAttention", k=2) == []

    # L2 distance converts via 1 / (1 + dist) so dist=0 -> 1.0 and dist=4 -> 0.2 (never negative!).
    l2_hits = l2_store.dense_search([1.0, 0.0], k=2)
    assert [h.chunk_id for h in l2_hits] == ["c1", "c2"]
    assert l2_hits[0].score == pytest.approx(1.0)
    assert l2_hits[1].score == pytest.approx(1.0 / (1.0 + 4.0))

    # Cosine distance converts via 1 - dist.
    cos_store = LanceDBStore("open_library", db_path, distance_metric="cosine", lancedb_module=fake_lancedb)
    cos_hits = cos_store.dense_search([0.0, 1.0], k=2)
    assert all(h.score == pytest.approx(0.0) for h in cos_hits)

    # After creating FTS index, lexical_search uses MatchQuery and survives operator syntax.
    chunks_tbl.create_fts_index("text", replace=True)
    assert l2_store.has_text_index() is True
    lex_hits = l2_store.lexical_search('PagedAttention: (KV-cache) AND "blocks"', k=2, document_id="vllm-paged-attn")
    assert len(lex_hits) == 1
    assert lex_hits[0].chunk_id == "c1"
    last_q, last_type = chunks_tbl.search_calls[-1]
    assert last_type == "fts"
    assert isinstance(last_q, FakeMatchQuery)

    page = l2_store.read_page("vllm-paged-attn", 1)
    assert page is not None
    assert page.text == "Verbatim page one text."
    toc = l2_store.read_toc("vllm-paged-attn")
    assert len(toc) == 1
    assert toc[0].title == "1 Introduction"


class _ConcurrencyProbe:
    """Thread-safe concurrency tracker for store I/O vs. model inference mutual exclusion tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.io_in_flight = 0
        self.max_io_in_flight = 0
        self.model_in_flight = 0
        self.max_model_in_flight = 0
        self.first_entered_io = threading.Event()
        self.two_in_io = threading.Event()
        self.release_io = threading.Event()

    def enter_model(self) -> None:
        with self._lock:
            self.model_in_flight += 1
            self.max_model_in_flight = max(self.max_model_in_flight, self.model_in_flight)

    def exit_model(self) -> None:
        with self._lock:
            self.model_in_flight -= 1

    def enter_io(self) -> None:
        with self._lock:
            self.io_in_flight += 1
            self.max_io_in_flight = max(self.max_io_in_flight, self.io_in_flight)
            if self.io_in_flight >= 1:
                self.first_entered_io.set()
            if self.io_in_flight >= 2:
                self.two_in_io.set()

    def exit_io(self) -> None:
        with self._lock:
            self.io_in_flight -= 1


class _TrackingEmbedder(_KeywordEmbedder):
    def __init__(self, probe: _ConcurrencyProbe) -> None:
        self._probe = probe

    def encode(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        self._probe.enter_model()
        try:
            time.sleep(0.015)
            return super().encode(texts, is_query=is_query)
        finally:
            self._probe.exit_model()


class _TrackingReranker(_OverlapReranker):
    def __init__(self, probe: _ConcurrencyProbe) -> None:
        self._probe = probe

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        self._probe.enter_model()
        try:
            time.sleep(0.015)
            return super().score_pairs(pairs)
        finally:
            self._probe.exit_model()


class _BlockingIOStore(CorpusStore):
    def __init__(self, inner: InMemoryCorpusStore, probe: _ConcurrencyProbe) -> None:
        self._inner = inner
        self._probe = probe

    def corpus_name(self) -> str:
        return self._inner.corpus_name()

    def has_text_index(self) -> bool:
        return self._inner.has_text_index()

    def dense_search(
        self,
        query_vector: Sequence[float],
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        self._probe.enter_io()
        try:
            assert self._probe.release_io.wait(timeout=5.0), "timed out waiting for I/O barrier release"
            return self._inner.dense_search(query_vector, k=k, document_id=document_id)
        finally:
            self._probe.exit_io()

    def lexical_search(
        self,
        query_text: str,
        *,
        k: int,
        document_id: str | None = None,
    ) -> list[PassageRecord]:
        return self._inner.lexical_search(query_text, k=k, document_id=document_id)

    def read_page(self, document_id: str, pdf_page: int) -> PageContent | None:
        return self._inner.read_page(document_id, pdf_page)

    def read_toc(self, document_id: str) -> list[TocEntry]:
        return self._inner.read_toc(document_id)


def test_model_lock_scoped_to_inference_not_lancedb_io() -> None:
    """Verify slow store I/O does not block `/embeddings`, `/score-pairs`, or concurrent `/query` I/O,
    while model inference calls (`encode` + `score_pairs`) remain strictly mutually excluded.
    """
    docs, pages = _sample_docs_and_pages()
    probe = _ConcurrencyProbe()
    inner_store = InMemoryCorpusStore("open_library", docs, pages, embedder=_KeywordEmbedder())
    embedder = _TrackingEmbedder(probe)
    reranker = _TrackingReranker(probe)
    backend = LanceDBBackend(
        store=_BlockingIOStore(inner_store, probe), embedder=embedder, reranker=reranker, fetch_k=10
    )
    settings = ServeSettings(corpora=(CorpusSpec(name="open_library", db_path=":memory:"),))
    runtime = ServingRuntime(
        settings=settings,
        registry=settings.registry(),
        backends={"open_library": backend},
        embedder=embedder,
        reranker=reranker,
    )
    app = create_app(runtime)
    query_payload = {
        "corpus": "open_library",
        "queries": [{"question": "How does PagedAttention prevent fragmentation?"}],
        "k": 2,
        "rerank": True,
    }

    def _run_query() -> int:
        with TestClient(app) as client:
            return client.post("/query", json=query_payload).status_code

    def _run_embeddings() -> int:
        with TestClient(app) as client:
            return client.post(
                "/embeddings",
                json={"texts": ["PagedAttention blocks"], "input_type": "query"},
            ).status_code

    def _run_score_pairs() -> int:
        with TestClient(app) as client:
            return client.post(
                "/score-pairs",
                json={"pairs": [["PagedAttention", "PagedAttention partitions KV-cache blocks"]]},
            ).status_code

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        fut_q1 = pool.submit(_run_query)
        assert probe.first_entered_io.wait(timeout=5.0), "first /query never entered store I/O"

        # While fut_q1 is parked inside store.dense_search, /embeddings and /score-pairs MUST complete!
        assert _run_embeddings() == 200
        assert _run_score_pairs() == 200

        # A second /query MUST also embed and enter store.dense_search concurrently with fut_q1!
        fut_q2 = pool.submit(_run_query)
        assert probe.two_in_io.wait(timeout=5.0), "second /query was blocked from entering concurrent store I/O"

        # Release both /query I/O calls while firing concurrent model calls to verify strict mutual exclusion.
        probe.release_io.set()
        extra_futs = [
            pool.submit(_run_embeddings),
            pool.submit(_run_score_pairs),
            pool.submit(_run_embeddings),
            pool.submit(_run_score_pairs),
        ]
        statuses = [
            fut_q1.result(timeout=5.0),
            fut_q2.result(timeout=5.0),
            *(f.result(timeout=5.0) for f in extra_futs),
        ]

    assert all(code == 200 for code in statuses)
    assert probe.max_io_in_flight >= 2
    assert probe.max_model_in_flight == 1
