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
from pageground_core.schema import DocumentRecord, PageRecord, SectionRecord
from pageground_env.app import create_app as create_env_app
from pageground_env.retrieval import LanceDBEnvBackend, ParquetCorpusBackend, open_corpus_backend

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


class _FakeLanceQuery:
    def __init__(self, rows: list[dict[str, object]], query_text: str = "") -> None:
        self._rows = list(rows)
        self._query_text = query_text.lower()
        self._limit = len(rows)

    def where(self, expr: str, prefilter: bool = True) -> _FakeLanceQuery:
        del prefilter
        filtered = self._rows
        for clause in expr.split(" AND "):
            key, val = [part.strip() for part in clause.split("=", maxsplit=1)]
            if val.startswith("'") and val.endswith("'"):
                target: object = val[1:-1]
                filtered = [r for r in filtered if str(r.get(key)) == target]
            else:
                target_int = int(val)
                filtered = [r for r in filtered if int(str(r.get(key, -1))) == target_int]
        self._rows = filtered
        return self

    def limit(self, n: int) -> _FakeLanceQuery:
        self._limit = n
        return self

    def to_list(self) -> list[dict[str, object]]:
        if not self._query_text:
            return self._rows[: self._limit]
        q_toks = {t for t in self._query_text.split() if len(t) > 2}
        scored: list[tuple[float, dict[str, object]]] = []
        for row in self._rows:
            txt = str(row.get("text", "")).lower()
            hits = sum(1 for tok in q_toks if tok in txt)
            if hits > 0:
                scored.append((float(hits), {**row, "_score": float(hits)}))
        scored.sort(key=lambda pair: -pair[0])
        return [r for _, r in scored[: self._limit]]


class _FakeLanceTable:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = list(rows)
        self.fts_columns: list[str] = []

    def create_fts_index(self, col: str, replace: bool = True) -> None:
        del replace
        self.fts_columns.append(col)

    def search(self, query_text: str | None = None, query_type: str | None = None) -> _FakeLanceQuery:
        del query_type
        return _FakeLanceQuery(self.rows, query_text or "")


class _FakeLanceDBConnection:
    def __init__(self) -> None:
        self.tables: dict[str, _FakeLanceTable] = {}

    def create_table(self, name: str, data: list[dict[str, object]], mode: str = "overwrite") -> _FakeLanceTable:
        del mode
        tbl = _FakeLanceTable(data)
        self.tables[name] = tbl
        return tbl

    def open_table(self, name: str) -> _FakeLanceTable:
        return self.tables[name]

    def list_tables(self) -> list[str]:
        return sorted(self.tables)


class _FakeLanceDBModule:
    def __init__(self) -> None:
        self.connections: dict[str, _FakeLanceDBConnection] = {}

    def connect(self, path: str) -> _FakeLanceDBConnection:
        Path(path).mkdir(parents=True, exist_ok=True)
        return self.connections.setdefault(path, _FakeLanceDBConnection())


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
    fake_lancedb = _FakeLanceDBModule()
    lance_info = build_lancedb_index(corpus_dir, corpus_dir / "index.lance", lancedb_module=fake_lancedb)
    assert lance_info["built"] is True

    lance_backend = open_corpus_backend(corpus_dir, mode="lancedb", lancedb_module=fake_lancedb)
    assert isinstance(lance_backend, LanceDBEnvBackend)
    lhits = lance_backend.search("H3_CLOSED_CRITICAL_STREAM", corpus="docs", k=2)
    assert lhits
    assert lhits[0].document_id == "doc-http3-spec"
    assert lance_backend.read_page("paper-paged-attn", 1) is not None
    assert len(lance_backend.read_toc("paper-paged-attn")) == 2

    with pytest.raises(ImportError, match="lancedb"):
        LanceDBEnvBackend(corpus_dir / "index.lance")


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
