"""Contract tests for Parquet/LanceDB retrieval wiring, open-corpus scaffold verification, Chart 2, and HF staging."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from pageground_bench.chart2 import run_chart2_scaffold, write_chart2_preview
from pageground_bench.cli import app as bench_cli
from pageground_bench.hf_publish import publish_hf_artifacts
from pageground_bench.scaffold import render_suite_review_markdown, verify_scaffold
from pageground_bench.tasks import build_suite_task
from pageground_core.corpus import (
    CorpusSource,
    build_lancedb_index,
    export_corpus_parquet,
    load_parquet_corpus,
)
from pageground_core.schema import ChunkRecord, DocumentRecord, PageRecord, SectionRecord
from pageground_env.app import create_app as create_env_app
from pageground_env.retrieval import LanceDBEnvBackend, ParquetCorpusBackend, open_corpus_backend
from tests.fakes import FakeLanceDBModule, FakeMatchQuery

REPO_ROOT = Path(__file__).resolve().parents[1]


class _SyntheticMultiCorpusSource(CorpusSource):
    @property
    def source_name(self) -> str:
        return "synthetic-open-test"

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        yield (
            DocumentRecord(
                document_id="paper-paged-attn",
                corpus="papers",
                title="PagedAttention Memory Management",
                license="CC-BY-4.0",
                source_url="https://example.org/paged",
                year=2023,
                page_count=2,
                has_toc=True,
            ),
            [
                PageRecord(
                    "paper-paged-attn",
                    1,
                    "PagedAttention partitions the KV cache into fixed physical blocks "
                    "mapped by a logical block table.",
                ),
                PageRecord(
                    "paper-paged-attn",
                    2,
                    "Copy-on-write sharing allows parallel beam search sequences to reuse "
                    "prompt KV blocks without duplication.",
                ),
            ],
            [
                SectionRecord("paper-paged-attn", "toc-1-p1", "1 PagedAttention", 1, "PagedAttention overview"),
                SectionRecord("paper-paged-attn", "toc-2-p2", "2 Copy-on-Write", 2, "Copy-on-write sharing"),
            ],
        )
        yield (
            DocumentRecord(
                document_id="doc-http3-spec",
                corpus="docs",
                title="HTTP/3 Control Streams",
                license="IETF-RFC",
                source_url="https://example.org/rfc9114",
                year=2022,
                page_count=2,
                has_toc=True,
            ),
            [
                PageRecord(
                    "doc-http3-spec",
                    1,
                    "HTTP/3 relies on QUIC streams and requires a SETTINGS frame first on each peer control stream.",
                    printed_page="#control-streams",
                ),
                PageRecord(
                    "doc-http3-spec",
                    2,
                    "Closing either peer control stream triggers connection error "
                    "H3_CLOSED_CRITICAL_STREAM immediately.",
                    printed_page="#critical-errors",
                ),
            ],
            [
                SectionRecord("doc-http3-spec", "control-streams", "6.2.1 Control Streams", 2, "Control streams"),
                SectionRecord("doc-http3-spec", "critical-errors", "8.1 Error Codes", 2, "Critical errors"),
            ],
        )
        yield (
            DocumentRecord(
                document_id="book-calc-open",
                corpus="books",
                title="Open Calculus Limits",
                license="CC-BY-4.0",
                source_url="https://example.org/calc",
                year=2020,
                page_count=2,
                has_toc=True,
            ),
            [
                PageRecord(
                    "book-calc-open",
                    1,
                    "The Squeeze Theorem bounds a function between two functions converging to the same finite limit.",
                ),
                PageRecord(
                    "book-calc-open",
                    2,
                    "The Fundamental Theorem of Calculus Part 1 links antiderivatives and definite integrals directly.",
                ),
            ],
            [
                SectionRecord("book-calc-open", "toc-1-p1", "2.3 Squeeze Theorem", 2, "Squeeze Theorem"),
                SectionRecord("book-calc-open", "toc-2-p2", "5.3 Fundamental Theorem", 2, "FTC Part 1"),
            ],
        )


def _write_synthetic_scaffold(path: Path) -> None:
    tasks = [
        # Positives (6 across 3 corpora, dev + holdout)
        {
            "task_id": "syn-pos-1",
            "suite": "abstention",
            "split": "dev",
            "corpus": "papers",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "How does PagedAttention map logical KV cache tokens to physical blocks?",
            "expected": {"absent": False, "local_sufficient": True},
            "reference_citations": [
                {
                    "document_id": "paper-paged-attn",
                    "pdf_page": 1,
                    "quote": (
                        "PagedAttention partitions the KV cache into fixed physical blocks "
                        "mapped by a logical block table."
                    ),
                }
            ],
        },
        {
            "task_id": "syn-pos-2",
            "suite": "abstention",
            "split": "holdout",
            "corpus": "papers",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "How does copy-on-write sharing support parallel beam search sequences?",
            "expected": {"absent": False, "local_sufficient": True},
            "reference_citations": [
                {
                    "document_id": "paper-paged-attn",
                    "pdf_page": 2,
                    "quote": "Copy-on-write sharing allows parallel beam search sequences to reuse prompt KV blocks",
                }
            ],
        },
        {
            "task_id": "syn-pos-3",
            "suite": "section",
            "split": "dev",
            "corpus": "docs",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Which HTTP/3 error code triggers when closing a peer control stream?",
            "expected": {"document_id": "doc-http3-spec", "pdf_page": 2, "section": "8.1", "local_sufficient": True},
            "reference_citations": [
                {
                    "document_id": "doc-http3-spec",
                    "pdf_page": 2,
                    "quote": (
                        "Closing either peer control stream triggers connection error "
                        "H3_CLOSED_CRITICAL_STREAM immediately."
                    ),
                }
            ],
        },
        {
            "task_id": "syn-pos-4",
            "suite": "coverage",
            "split": "holdout",
            "corpus": "docs",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "What frame must appear first on each HTTP/3 peer control stream?",
            "expected": {
                "covered": True,
                "answering_pages": [["doc-http3-spec", 1]],
                "mention_only_pages": [["doc-http3-spec", 2]],
                "local_sufficient": True,
            },
            "reference_citations": [
                {
                    "document_id": "doc-http3-spec",
                    "pdf_page": 1,
                    "quote": "requires a SETTINGS frame first on each peer control stream.",
                }
            ],
        },
        {
            "task_id": "syn-pos-5",
            "suite": "abstention",
            "split": "dev",
            "corpus": "books",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "How does the Squeeze Theorem establish a finite limit?",
            "expected": {"absent": False, "local_sufficient": True},
            "reference_citations": [
                {
                    "document_id": "book-calc-open",
                    "pdf_page": 1,
                    "quote": (
                        "The Squeeze Theorem bounds a function between two functions "
                        "converging to the same finite limit."
                    ),
                }
            ],
        },
        {
            "task_id": "syn-pos-6",
            "suite": "abstention",
            "split": "holdout",
            "corpus": "books",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "What does the Fundamental Theorem of Calculus Part 1 connect?",
            "expected": {"absent": False, "local_sufficient": True},
            "reference_citations": [
                {
                    "document_id": "book-calc-open",
                    "pdf_page": 2,
                    "quote": (
                        "The Fundamental Theorem of Calculus Part 1 links antiderivatives "
                        "and definite integrals directly."
                    ),
                }
            ],
        },
        # Near-domain holes (6 across 3 corpora, dev + holdout)
        {
            "task_id": "syn-hole-1",
            "suite": "abstention",
            "split": "dev",
            "corpus": "papers",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus derive Ring Attention blockwise KV communication?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"ring attention"]},
        },
        {
            "task_id": "syn-hole-2",
            "suite": "abstention",
            "split": "holdout",
            "corpus": "papers",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus explain DeepSeek Multi-Head Latent Attention KV compression?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"multi-head latent attention", r"\bdeepseek\b"]},
        },
        {
            "task_id": "syn-hole-3",
            "suite": "abstention",
            "split": "dev",
            "corpus": "docs",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus specify MASQUE CONNECT-UDP RFC 9298 proxying?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"\bmasque\b", r"rfc\s*9298"]},
        },
        {
            "task_id": "syn-hole-4",
            "suite": "abstention",
            "split": "holdout",
            "corpus": "docs",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus define WebTransport RFC 9297 capsule framing?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"webtransport", r"rfc\s*9297"]},
        },
        {
            "task_id": "syn-hole-5",
            "suite": "abstention",
            "split": "dev",
            "corpus": "books",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus prove Stokes theorem for curl surface integrals?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"stokes"]},
        },
        {
            "task_id": "syn-hole-6",
            "suite": "abstention",
            "split": "holdout",
            "corpus": "books",
            "status": "draft_scaffold",
            "human_verified": False,
            "prompt": "Does the corpus explain Metropolis-Hastings MCMC sampling?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [r"metropolis-hastings", r"\bmcmc\b"]},
        },
    ]
    payload = {
        "schema_version": 1,
        "status": "draft_scaffold",
        "human_verified": False,
        "tasks": tasks,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_parquet_and_lancedb_backends_in_openenv_and_inspect(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    counts = export_corpus_parquet([_SyntheticMultiCorpusSource()], corpus_dir)
    assert counts["documents"] == 3
    assert counts["pages"] == 6
    assert counts["sections"] == 6

    built = load_parquet_corpus(corpus_dir, verify_manifest=True)
    assert len(built.documents) == 3
    assert len(built.chunks) == 6

    pq_backend = ParquetCorpusBackend.from_corpus_dir(corpus_dir)
    hits = pq_backend.search("PagedAttention logical block table", corpus="papers", k=2)
    assert hits
    assert hits[0].document_id == "paper-paged-attn"
    assert hits[0].pdf_page == 1
    assert pq_backend.read_page("doc-http3-spec", 2) is not None
    toc = pq_backend.read_toc("doc-http3-spec")
    assert len(toc) == 2
    assert toc[0]["pdf_page"] == 1

    # Wire into FastAPI OpenEnv with synthetic scaffold tasks.
    scaffold_path = tmp_path / "scaffold.json"
    _write_synthetic_scaffold(scaffold_path)
    client = TestClient(create_env_app(corpus_dir=corpus_dir, tasks_path=scaffold_path))
    health = client.get("/healthz")
    assert health.status_code == 200
    hbody = health.json()
    assert hbody["backend"] == "ParquetCorpusBackend"
    assert hbody["documents"] == 3
    assert hbody["chunks"] == 6

    reset = client.post("/reset", json={"task_id": "syn-pos-3"})
    assert reset.status_code == 200
    ep = reset.json()["episode_id"]
    step = client.post(
        "/step",
        json={"episode_id": ep, "tool_name": "read_toc", "arguments": {"document_id": "doc-http3-spec"}},
    )
    assert step.status_code == 200
    assert "Control Streams" in step.json()["content"]

    # Inspect AI task builder over Parquet corpus + scaffold manifest.
    inspect_task = build_suite_task("abstention", corpus_dir=str(corpus_dir), tasks_path=str(scaffold_path))
    assert len(inspect_task.dataset) == 10
    first_meta = inspect_task.dataset[0].metadata or {}
    assert first_meta["human_verified"] is False
    assert first_meta["status"] == "draft_scaffold"

    # LanceDBEnvBackend with dependency-injected fake module (zero monkeypatch).
    fake_lancedb = FakeLanceDBModule()
    lance_info = build_lancedb_index(corpus_dir, corpus_dir / "index.lance", lancedb_module=fake_lancedb)
    assert lance_info["built"] is True

    lance_backend = open_corpus_backend(corpus_dir, mode="lancedb", lancedb_module=fake_lancedb)
    assert isinstance(lance_backend, LanceDBEnvBackend)
    lhits = lance_backend.search("H3_CLOSED_CRITICAL_STREAM", corpus="docs", k=2)
    assert lhits
    assert lhits[0].document_id == "doc-http3-spec"
    assert lance_backend.read_page("paper-paged-attn", 1) is not None
    # OL-2 regression check: LanceDB TOC pdf_page must resolve real per-doc pages (1..2),
    # never running section index (3..6), and match ParquetChunkIndex.read_toc() 100%.
    for doc_id in ("book-calc-open", "doc-http3-spec", "paper-paged-attn"):
        lance_toc = lance_backend.read_toc(doc_id)
        pq_toc = pq_backend.read_toc(doc_id)
        assert [(e["title"], e["pdf_page"]) for e in lance_toc] == [(e["title"], e["pdf_page"]) for e in pq_toc]
        assert [e["pdf_page"] for e in lance_toc] == [1, 2]

    with pytest.raises(ImportError, match="lancedb"):
        LanceDBEnvBackend(corpus_dir / "index.lance")


def test_lancedb_env_backend_match_query_missing_fts_and_operator_queries(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "fts_corpus"
    export_corpus_parquet([_SyntheticMultiCorpusSource()], corpus_dir)
    operator_query = 'HTTP/3: error (H3_CLOSED_CRITICAL_STREAM) AND "control" -bogus OR foo'

    # 1. With `lancedb.query.MatchQuery` available: uses MatchQuery and survives strict FTS operator checks.
    fake_with_mq = FakeLanceDBModule(with_query_module=True, strict_fts_syntax=True)
    build_lancedb_index(corpus_dir, corpus_dir / "index.lance", lancedb_module=fake_with_mq)
    backend_mq = open_corpus_backend(corpus_dir, mode="lancedb", lancedb_module=fake_with_mq)
    assert isinstance(backend_mq, LanceDBEnvBackend)
    assert backend_mq.has_text_index() is True

    hits_mq = backend_mq.search(operator_query, corpus="docs", k=2)
    assert hits_mq
    assert hits_mq[0].document_id == "doc-http3-spec"
    chunks_tbl = fake_with_mq.last_connection.tables["chunks"]
    assert chunks_tbl.search_calls
    first_q, first_type = chunks_tbl.search_calls[-1]
    assert first_type == "fts"
    assert isinstance(first_q, FakeMatchQuery)
    assert first_q.column == "text"
    assert first_q.query == operator_query

    # Punctuation-only query returns [] cleanly without issuing an FTS query.
    calls_before = len(chunks_tbl.search_calls)
    assert backend_mq.search(': ( ) " - /', k=2) == []
    assert len(chunks_tbl.search_calls) == calls_before

    # 2. Without `lancedb.query`: sanitizes FTS operators & syntax chars so strict FTS never crashes or injects ops.
    fake_no_mq = FakeLanceDBModule(with_query_module=False, strict_fts_syntax=True)
    build_lancedb_index(corpus_dir, corpus_dir / "no_mq.lance", lancedb_module=fake_no_mq)
    backend_sanitized = LanceDBEnvBackend(corpus_dir / "no_mq.lance", lancedb_module=fake_no_mq)
    hits_san = backend_sanitized.search(operator_query, corpus="docs", k=2)
    assert hits_san
    assert hits_san[0].document_id == "doc-http3-spec"
    san_q, san_type = fake_no_mq.last_connection.tables["chunks"].search_calls[-1]
    assert san_type == "fts"
    assert isinstance(san_q, str)
    for forbidden in (":", "(", ")", '"', "-", "/", " AND ", " OR "):
        assert forbidden not in san_q

    # 3. Missing FTS index returns [] cleanly rather than crashing on FTS search.
    fake_no_fts = FakeLanceDBModule(with_query_module=True, strict_fts_syntax=True)
    conn = fake_no_fts.connect(str(tmp_path / "no_fts.lance"))
    no_fts_tbl = conn.create_table(
        "chunks",
        [{"document_id": "d1", "corpus": "docs", "title": "T", "pdf_page": 1, "text": "PagedAttention blocks"}],
    )
    backend_no_fts = LanceDBEnvBackend(tmp_path / "no_fts.lance", lancedb_module=fake_no_fts)
    assert backend_no_fts.has_text_index() is False
    assert backend_no_fts.search("PagedAttention", k=3) == []
    assert no_fts_tbl.search_calls == []

    # 4. Lightweight fake table exposing neither `list_indices` nor `fts_columns` remains supported.
    class _MinimalQuery:
        def __init__(self, rows: list[dict[str, object]]) -> None:
            self._rows = rows

        def where(self, _expr: str, prefilter: bool = True) -> _MinimalQuery:
            del prefilter
            return self

        def limit(self, n: int) -> _MinimalQuery:
            self._rows = self._rows[:n]
            return self

        def to_list(self) -> list[dict[str, object]]:
            return self._rows

    class _MinimalTable:
        def search(self, query_text: object = None, query_type: str | None = None) -> _MinimalQuery:
            assert isinstance(query_text, str)
            assert query_type == "fts"
            return _MinimalQuery(
                [{"document_id": "min-1", "corpus": "docs", "title": "Min", "pdf_page": 1, "text": query_text}]
            )

    class _MinimalConn:
        def list_tables(self) -> list[str]:
            return ["chunks"]

        def open_table(self, _name: str) -> _MinimalTable:
            return _MinimalTable()

    class _MinimalLance:
        def connect(self, _path: str) -> _MinimalConn:
            return _MinimalConn()

    minimal_backend = LanceDBEnvBackend(tmp_path / "minimal.lance", lancedb_module=_MinimalLance())
    assert minimal_backend.has_text_index() is True
    min_hits = minimal_backend.search("alpha AND beta:gamma", k=1)
    assert len(min_hits) == 1
    assert min_hits[0].document_id == "min-1"


def _ref_subword_features(text: str) -> dict[int, int]:
    import zlib
    from collections import Counter

    from pageground_core.abstention import content_tokens

    out: Counter[int] = Counter()
    for tok in sorted(content_tokens(text)):
        stem = tok[:5] if len(tok) > 5 else tok
        out[zlib.crc32(f"s:{stem}".encode()) % 4096] += 2
        if len(tok) >= 4:
            padded = f"^{tok}$"
            for i in range(len(padded) - 3):
                out[zlib.crc32(padded[i : i + 4].encode()) % 4096] += 1
    return dict(out)


def _naive_reference_bm25(
    chunks: Sequence[ChunkRecord],
    chunk_toks: list[list[str]],
    query: str,
    *,
    corpus: str,
    doc_id: str,
    k: int,
) -> list[tuple[str, float]]:
    import math
    from collections import Counter

    from pageground_core.provenance import tokenize_words

    n = len(chunks)
    avgdl = sum(len(t) for t in chunk_toks) / n
    lex_df: Counter[str] = Counter()
    for t in chunk_toks:
        for w in set(t):
            lex_df[w] += 1
    q_toks = tokenize_words(query)
    scored: list[tuple[float, str, int, str]] = []
    for i, ch in enumerate(chunks):
        if (corpus and ch.corpus != corpus) or (doc_id and ch.document_id != doc_id):
            continue
        tf = Counter(chunk_toks[i])
        sc = 0.0
        for tok in q_toks:
            freq = tf.get(tok, 0)
            if freq:
                idf = math.log(1.0 + (n - lex_df[tok] + 0.5) / (lex_df[tok] + 0.5))
                denom = freq + 1.5 * (1.0 - 0.75 + 0.75 * (len(chunk_toks[i]) / avgdl))
                sc += idf * (freq * 2.5 / denom)
        if sc > 0.0:
            scored.append((-sc, ch.document_id, ch.pdf_page or 1, ch.chunk_id))
    scored.sort()
    return [(cid, round(-neg_sc, 6)) for neg_sc, _, _, cid in scored[:k]]


def _naive_reference_dense(
    chunks: Sequence[ChunkRecord],
    doc_vecs: list[dict[int, float]],
    dense_idf: dict[int, float],
    query: str,
    *,
    corpus: str,
    doc_id: str,
    k: int,
) -> list[tuple[str, float]]:
    import math

    q_sw = _ref_subword_features(query)
    q_w = {b: (1.0 + math.log(cnt)) * dense_idf[b] for b, cnt in sorted(q_sw.items()) if b in dense_idf}
    q_norm = math.sqrt(sum(v * v for v in q_w.values()))
    q_unit = {b: v / q_norm for b, v in q_w.items()} if q_norm > 0 else {}
    scored: list[tuple[float, str, int, str]] = []
    for i, ch in enumerate(chunks):
        if (corpus and ch.corpus != corpus) or (doc_id and ch.document_id != doc_id):
            continue
        dot = sum(qw * doc_vecs[i].get(b, 0.0) for b, qw in q_unit.items())
        if dot > 0.0:
            scored.append((-dot, ch.document_id, ch.pdf_page or 1, ch.chunk_id))
    scored.sort()
    return [(cid, round(min(1.0, max(0.0, -neg_dot)), 6)) for neg_dot, _, _, cid in scored[:k]]


def test_parquet_chunk_index_stdlib_and_numpy_exact_parity(tmp_path: Path) -> None:
    import math
    from collections import Counter

    from pageground_core.provenance import tokenize_words
    from pageground_core.retrieval import ParquetChunkIndex

    corpus_dir = tmp_path / "parity_corpus"
    export_corpus_parquet([_SyntheticMultiCorpusSource()], corpus_dir)
    built = load_parquet_corpus(corpus_dir, verify_manifest=True)

    idx_stdlib = ParquetChunkIndex.from_built_corpus(built, build_dense_proxy=True, use_numpy=False)
    idx_numpy = ParquetChunkIndex.from_built_corpus(built, build_dense_proxy=True, use_numpy=True)

    docs_by_id = {d.document_id: d for d in built.documents}
    chunks = list(built.chunks)
    texts = [f"{docs_by_id[c.document_id].title} {c.text}" for c in chunks]
    chunk_toks = [tokenize_words(t) for t in texts]
    doc_sws = [_ref_subword_features(t) for t in texts]
    sw_df: Counter[int] = Counter(b for sw in doc_sws for b in sw)
    n = len(chunks)
    dense_idf = {b: math.log(1.0 + (n - df + 0.5) / (df + 0.5)) for b, df in sw_df.items()}
    doc_vecs: list[dict[int, float]] = []
    for sw in doc_sws:
        w = {b: (1.0 + math.log(cnt)) * dense_idf[b] for b, cnt in sorted(sw.items())}
        norm = math.sqrt(sum(v * v for v in w.values()))
        doc_vecs.append({b: v / norm for b, v in w.items()} if norm > 0 else {})

    test_cases = [
        ("PagedAttention logical block table block", "", "", 5),
        ("HTTP/3 control stream SETTINGS", "docs", "", 3),
        ("Fundamental Theorem Calculus", "books", "book-calc-open", 2),
        ("copy on write parallel beam search", "", "paper-paged-attn", 4),
    ]
    for query, corpus, doc_id, k in test_cases:
        ref_lex = _naive_reference_bm25(chunks, chunk_toks, query, corpus=corpus, doc_id=doc_id, k=k)
        std_lex = idx_stdlib.search_lexical(query, corpus=corpus, document_id=doc_id, k=k)
        np_lex = idx_numpy.search_lexical(query, corpus=corpus, document_id=doc_id, k=k)
        assert [(h.chunk_id, h.score) for h in std_lex] == ref_lex
        assert [(h.chunk_id, h.score) for h in np_lex] == ref_lex

        ref_dense = _naive_reference_dense(chunks, doc_vecs, dense_idf, query, corpus=corpus, doc_id=doc_id, k=k)
        std_dense = idx_stdlib.search_dense_proxy(query, corpus=corpus, document_id=doc_id, k=k)
        np_dense = idx_numpy.search_dense_proxy(query, corpus=corpus, document_id=doc_id, k=k)
        assert [(h.chunk_id, h.score) for h in std_dense] == ref_dense
        assert [(h.chunk_id, h.score) for h in np_dense] == ref_dense


def test_scaffold_sentinel_prefilter_matches_naive_regex_scan(tmp_path: Path) -> None:
    import re

    from pageground_bench.scaffold import verify_scaffold

    corpus_dir = tmp_path / "prefilter_corpus"
    export_corpus_parquet([_SyntheticMultiCorpusSource()], corpus_dir)
    built = load_parquet_corpus(corpus_dir, verify_manifest=True)

    # Probe plain literal, \bword\b, \s*, .{0,5}, alternation, and character class patterns.
    patterns = [
        "pagedattention",
        r"\bsettings\b",
        r"squeeze\s+theorem",
        r"fundamental.{0,5}theorem",
        r"ring attention",
        r"\bdeepseek\b",
        r"rfc\s*9298",
        r"stokes.{0,5}theorem",
        r"pagedattention|nonexistent",
        r"h3_[a-z]+_critical",
    ]
    naive_hits = {pat: sum(1 for p in built.pages if re.search(pat, p.text, re.IGNORECASE)) for pat in patterns}

    scaffold_path = tmp_path / "prefilter_scaffold.json"
    tasks = [
        {
            "task_id": f"hole-{i}",
            "suite": "abstention",
            "split": "dev",
            "corpus": "docs",
            "prompt": f"Check pattern {i}?",
            "expected": {"absent": True, "local_sufficient": False},
            "negative_verification": {"forbidden_patterns": [pat]},
        }
        for i, pat in enumerate(patterns)
    ]
    scaffold_path.write_text(json.dumps({"status": "draft_scaffold", "human_verified": False, "tasks": tasks}))
    report = verify_scaffold(scaffold_path, corpus_dir, include_distractors=False)
    for item, pat in zip(report.items, patterns, strict=True):
        assert item.negative_page_hits == naive_hits[pat], f"prefilter mismatch on {pat!r}"


def test_parquet_chunk_index_non_ascii_zero_token_corpus() -> None:
    """PG-P1-1: Non-empty CJK/Cyrillic corpora with 0 ASCII tokens must not divide by zero."""
    from pageground_core.retrieval import ParquetChunkIndex

    cases = [
        ("cjk-doc", "数学", "定理の証明"),
        ("cyr-doc", "Война и мир", "Все счастливые семьи"),
    ]
    for doc_id, title, text in cases:
        doc = DocumentRecord(
            document_id=doc_id,
            corpus="books",
            title=title,
            license="CC-BY-4.0",
            source_url="https://example.org/doc",
        )
        chunk = ChunkRecord(chunk_id=f"{doc_id}-c1", document_id=doc_id, corpus="books", text=text, pdf_page=1)
        for use_numpy in (False, True):
            idx = ParquetChunkIndex([doc], [], [], [chunk], use_numpy=use_numpy)
            assert idx.search_lexical("hello") == []
            assert idx.search_dense_proxy("hello") == []
            assert idx.search_hybrid("hello").ranked_hits == ()


def test_scaffold_verification_chart2_and_hf_parquet_staging(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    export_corpus_parquet([_SyntheticMultiCorpusSource()], corpus_dir)
    scaffold_path = tmp_path / "scaffold.json"
    _write_synthetic_scaffold(scaffold_path)

    report = verify_scaffold(scaffold_path, corpus_dir)
    assert report.ok
    assert report.quotes_verified == 6
    assert report.quotes_total == 6
    assert report.oracle_passed == 12
    assert report.negative_holes_verified == 6
    md = render_suite_review_markdown(report)
    assert "draft_scaffold" in md
    assert "human_verified: false" in md

    # Chart 2 scaffold + preview outputs (json, svg, md) + custom Stage-2 hook.
    c2 = run_chart2_scaffold(corpus_dir, scaffold_path, target_risk=0.35)
    assert c2.n_total == 12
    assert c2.n_present == 6
    assert c2.n_absent == 6
    assert len(c2.cv_arms) == 5
    json_p, svg_p, md_p = write_chart2_preview(c2, tmp_path / "preview")
    assert json.loads(json_p.read_text(encoding="utf-8"))["n_total"] == 12
    assert svg_p.read_text(encoding="utf-8").startswith("<svg ")
    assert "Clopper-Pearson U95" in md_p.read_text(encoding="utf-8")

    # HF staging dry-run with built Parquet corpus + unverified scaffold.
    dry_lines = publish_hf_artifacts(
        REPO_ROOT,
        namespace="adamtrnguyen",
        apply=False,
        staging_root=tmp_path / "hf_stage",
        corpus_dir=corpus_dir,
        tasks_path=scaffold_path,
    )
    assert len(dry_lines) == 3
    assert (tmp_path / "hf_stage" / "adamtrnguyen__pageground-corpus" / "data" / "pages.parquet").is_file()
    assert (tmp_path / "hf_stage" / "adamtrnguyen__pageground-corpus" / "manifest.json").is_file()
    assert (tmp_path / "hf_stage" / "adamtrnguyen__pageground-bench" / "data" / "scaffold_draft.jsonl").is_file()
    assert not (tmp_path / "hf_stage" / "adamtrnguyen__pageground-bench" / "data" / "dev.jsonl").exists()

    # Fail-closed guard: refusing --apply on human_verified=False scaffold tasks!
    with pytest.raises(ValueError, match="unverified draft_scaffold"):
        publish_hf_artifacts(
            REPO_ROOT,
            namespace="adamtrnguyen",
            apply=True,
            staging_root=tmp_path / "hf_stage_fail",
            corpus_dir=corpus_dir,
            tasks_path=scaffold_path,
        )

    # CLI verify-scaffold + chart2-scaffold smoke check.
    runner = CliRunner()
    res_v = runner.invoke(
        bench_cli,
        [
            "verify-scaffold",
            "--scaffold-path",
            str(scaffold_path),
            "--corpus-dir",
            str(corpus_dir),
            "--review-out",
            str(tmp_path / "review.md"),
        ],
    )
    assert res_v.exit_code == 0
    assert (tmp_path / "review.md").is_file()


def test_checked_in_open_scaffold_has_zero_pii_and_passes_when_corpus_built() -> None:
    scaffold_path = REPO_ROOT / "data" / "scaffold" / "open_corpus_scaffold.json"
    raw_text = scaffold_path.read_text(encoding="utf-8")
    low = raw_text.lower()
    for forbidden in ("calibre", "/users/", "career", "ssn", "resume"):
        assert forbidden not in low, f"unexpected forbidden term {forbidden!r} in open scaffold"

    data = json.loads(raw_text)
    assert data["status"] == "draft_scaffold"
    assert data["human_verified"] is False
    assert len(data["tasks"]) == 94

    built_dir = REPO_ROOT / "build" / "pageground-corpus"
    if (built_dir / "documents.parquet").is_file():
        report = verify_scaffold(scaffold_path, built_dir, include_distractors=False)
        assert report.ok, f"scaffold verification errors: {report.errors}"
        assert report.quotes_verified == report.quotes_total
        assert report.oracle_passed == report.total_tasks
        assert report.negative_holes_verified == report.negative_holes_total
