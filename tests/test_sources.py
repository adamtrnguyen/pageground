"""Offline tests for PDF/TOC/page-label extraction, open-license CorpusSources, Parquet export, and build-corpus CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pymupdf
import pytest
from typer.testing import CliRunner

from pageground_bench.cli import app
from pageground_core.corpus import export_corpus_bundle, export_corpus_parquet
from pageground_core.schema import LicenseViolationError
from pageground_core.sources import (
    ArxivCcBySource,
    OpenStaxEntry,
    OpenStaxSource,
    PinnedDocSpec,
    PinnedDocsSource,
    extract_pdf_pages_and_toc,
    parse_arxiv_license_url,
    parse_html_sections,
)


def _build_pdf_bytes(*, with_page_labels: bool = False) -> bytes:
    """Create a real 3-page PDF with embedded TOC in memory (zero network or disk fixture needed)."""
    doc = pymupdf.open()
    page_texts = [
        "Preface: Open educational resources guarantee reproducible provenance.",
        "Chapter 1: Limits and continuity define the derivative rigorously.",
        "Chapter 2: Integration computes accumulated change across intervals.",
    ]
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.set_toc(
        [
            [1, "Preface", 1],
            [1, "Chapter 1: Limits", 2],
            [1, "Chapter 2: Integration", 3],
        ]
    )
    if with_page_labels:
        doc.set_page_labels(
            [
                {"startpage": 0, "style": "r", "firstpagenum": 1},
                {"startpage": 1, "style": "D", "firstpagenum": 1},
            ]
        )
    raw = doc.tobytes()
    doc.close()
    return raw


def test_extract_pdf_pages_and_toc_without_page_labels_returns_none() -> None:
    pdf_bytes = _build_pdf_bytes(with_page_labels=False)
    extracted = extract_pdf_pages_and_toc(pdf_bytes, "demo-book")

    assert extracted.page_count == 3
    assert extracted.has_toc is True
    assert extracted.sha256 == hashlib.sha256(pdf_bytes).hexdigest()
    assert [p.pdf_page for p in extracted.pages] == [1, 2, 3]
    # Must NEVER guess printed page numbers when /PageLabels is absent.
    assert [p.printed_page for p in extracted.pages] == [None, None, None]
    assert "Limits and continuity" in extracted.pages[1].text
    assert [entry.title for entry in extracted.toc] == [
        "Preface",
        "Chapter 1: Limits",
        "Chapter 2: Integration",
    ]
    assert [entry.printed_page for entry in extracted.toc] == [None, None, None]
    assert len(extracted.sections) == 3
    assert "Integration computes" in extracted.sections[2].text


def test_extract_pdf_pages_and_toc_with_explicit_page_labels() -> None:
    pdf_bytes = _build_pdf_bytes(with_page_labels=True)
    extracted = extract_pdf_pages_and_toc(pdf_bytes, "labeled-book")

    assert extracted.page_count == 3
    assert [p.printed_page for p in extracted.pages] == ["i", "1", "2"]
    assert [entry.printed_page for entry in extracted.toc] == ["i", "1", "2"]
    assert extracted.sections[1].anchor == "toc-2-p2"


def test_read_pdf_page_labels_pdf17_spec_edge_cases() -> None:
    """PG-P1-2: Verify PDF 1.7 §12.4.2 /PageLabels parsing across tricky spec-valid dicts and number trees."""
    from pageground_core.sources import read_pdf_page_labels

    def _pdf_with_nums(n_pages: int, nums: str, *, indirect: bool = False) -> bytes:
        doc = pymupdf.open()
        for _ in range(n_pages):
            doc.new_page()
        catalog = doc.pdf_catalog()
        if indirect:
            xref = doc.get_new_xref()
            doc.update_object(xref, f"<</Nums[{nums}]>>")
            doc.xref_set_key(catalog, "PageLabels", f"{xref} 0 R")
        else:
            doc.xref_set_key(catalog, "PageLabels", f"<</Nums[{nums}]>>")
        raw = doc.tobytes()
        doc.close()
        return raw

    cases: list[tuple[str, int, str, list[str | None]]] = [
        ("type_key", 3, "0<</Type/PageLabel/S/D>>", ["1", "2", "3"]),
        ("type_key_prefix", 3, "0<</Type/PageLabel/S/D/P(B-)>>", ["B-1", "B-2", "B-3"]),
        ("slash_prefix", 3, "0<</S/D/P(A/B-)>>", ["A/B-1", "A/B-2", "A/B-3"]),
        ("utf16_hex_prefix", 3, "0<</S/D/P<FEFF00410070007000200041>>>", ["App A1", "App A2", "App A3"]),
        ("escaped_parens", 3, r"0<</S/D/P(\(x\) )>>", ["(x) 1", "(x) 2", "(x) 3"]),
        ("prefix_only", 3, "0<</P(Cover)>>1<</S/D>>", ["Cover", "1", "2"]),
        ("non_zero_start", 4, "2<</S/D>>", ["1", "2", "1", "2"]),
        ("malformed", 3, "0 7", [None, None, None]),
    ]
    for name, n_pages, nums, expected in cases:
        for indirect in (False, True):
            got = read_pdf_page_labels(_pdf_with_nums(n_pages, nums, indirect=indirect), n_pages)
            assert got == expected, f"{name} (indirect={indirect}): got {got!r}, want {expected!r}"

    # PDF 1.7 §12.4.2 uppercase letters repeat past 26: Z -> AA, BB, CC, DD (never AB).
    alpha30 = read_pdf_page_labels(_pdf_with_nums(30, "0<</S/A>>"), 30)
    assert alpha30[25:30] == ["Z", "AA", "BB", "CC", "DD"]

    # /Kids number tree + indirect rule dict.
    kids_doc = pymupdf.open()
    for _ in range(4):
        kids_doc.new_page()
    k1 = kids_doc.get_new_xref()
    kids_doc.update_object(k1, "<</Limits[0 0]/Nums[0<</S/r>>]>>")
    k2 = kids_doc.get_new_xref()
    kids_doc.update_object(k2, "<</Limits[2 2]/Nums[2<</S/D>>]>>")
    kids_doc.xref_set_key(kids_doc.pdf_catalog(), "PageLabels", f"<</Kids[{k1} 0 R {k2} 0 R]>>")
    kids_bytes = kids_doc.tobytes()
    kids_doc.close()
    assert read_pdf_page_labels(kids_bytes, 4) == ["i", "ii", "1", "2"]

    ind_doc = pymupdf.open()
    for _ in range(3):
        ind_doc.new_page()
    rule_xref = ind_doc.get_new_xref()
    ind_doc.update_object(rule_xref, "<</S/D/P(Z-)>>")
    ind_doc.xref_set_key(ind_doc.pdf_catalog(), "PageLabels", f"<</Nums[0 {rule_xref} 0 R]>>")
    ind_bytes = ind_doc.tobytes()
    ind_doc.close()
    assert read_pdf_page_labels(ind_bytes, 3) == ["Z-1", "Z-2", "Z-3"]


def test_openstax_source_offline_and_license_gate() -> None:
    pdf_bytes = _build_pdf_bytes(with_page_labels=True)
    seen_urls: list[str] = []

    def fake_fetch_bytes(url: str) -> bytes:
        seen_urls.append(url)
        return pdf_bytes

    src = OpenStaxSource(limit=2, fetch_bytes=fake_fetch_bytes)
    assert len(src.planned_targets()) == 2
    docs = list(src.iter_documents())
    assert len(docs) == 2
    assert len(seen_urls) == 2

    first_doc, first_pages, first_sections = docs[0]
    assert first_doc.corpus == "books"
    assert first_doc.license == "CC-BY-4.0"
    assert first_doc.has_toc is True
    assert first_doc.page_count == 3
    assert first_doc.sha256 == hashlib.sha256(pdf_bytes).hexdigest()
    assert len(first_pages) == 3
    assert len(first_sections) == 3

    with pytest.raises(LicenseViolationError):
        OpenStaxEntry(
            document_id="bad-book",
            title="Restricted Book",
            pdf_url="https://example.org/bad.pdf",
            source_url="https://example.org/bad",
            year=2025,
            license="All-Rights-Reserved",
        )


def test_arxiv_license_parser_and_fail_closed_filtering() -> None:
    assert parse_arxiv_license_url("http://creativecommons.org/licenses/by/4.0/") == "CC-BY-4.0"
    assert parse_arxiv_license_url("https://creativecommons.org/licenses/by-sa/4.0") == "CC-BY-SA-4.0"
    assert parse_arxiv_license_url("http://creativecommons.org/publicdomain/zero/1.0/") == "CC0-1.0"
    assert parse_arxiv_license_url("http://arxiv.org/licenses/nonexclusive-distrib/1.0/") is None
    assert parse_arxiv_license_url("http://creativecommons.org/licenses/by-nc-sa/4.0/") is None
    assert parse_arxiv_license_url("http://creativecommons.org/licenses/by-nc-nd/4.0/") is None
    assert parse_arxiv_license_url(None) is None

    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.00001v1</id>
        <published>2025-01-10T00:00:00Z</published>
        <title>Open Provenance Verification for Long-Document RAG</title>
        <link title="pdf" href="https://arxiv.org/pdf/2501.00001v1.pdf" type="application/pdf"/>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2501.00002v1</id>
        <published>2025-01-11T00:00:00Z</published>
        <title>Non-Exclusive License Paper Must Be Skipped</title>
        <link title="pdf" href="https://arxiv.org/pdf/2501.00002v1.pdf" type="application/pdf"/>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2501.00003v1</id>
        <published>2025-01-12T00:00:00Z</published>
        <title>Non-Commercial CC-BY-NC-SA Paper Must Be Skipped</title>
        <link title="pdf" href="https://arxiv.org/pdf/2501.00003v1.pdf" type="application/pdf"/>
      </entry>
      <entry>
        <id>http://arxiv.org/abs/2501.00004v1</id>
        <published>2025-01-13T00:00:00Z</published>
        <title>Missing License Metadata Paper Must Be Skipped</title>
        <link title="pdf" href="https://arxiv.org/pdf/2501.00004v1.pdf" type="application/pdf"/>
      </entry>
    </feed>
    """

    def _oai_wrap(inner: str) -> str:
        return f"<OAI-PMH><record><metadata><arXiv>{inner}</arXiv></metadata></record></OAI-PMH>"

    oai_responses = {
        "2501.00001": _oai_wrap("<license>http://creativecommons.org/licenses/by/4.0/</license>"),
        "2501.00002": _oai_wrap("<license>http://arxiv.org/licenses/nonexclusive-distrib/1.0/</license>"),
        "2501.00003": _oai_wrap("<license>http://creativecommons.org/licenses/by-nc-sa/4.0/</license>"),
        "2501.00004": _oai_wrap("<title>No license tag</title>"),
    }

    pdf_bytes = _build_pdf_bytes(with_page_labels=False)
    fetched_pdfs: list[str] = []

    def fake_fetch_text(url: str) -> str:
        if "export.arxiv.org" in url:
            return atom_xml
        for paper_id, payload in oai_responses.items():
            if paper_id in url:
                return payload
        raise AssertionError(f"unexpected URL requested: {url}")

    def fake_fetch_bytes(url: str) -> bytes:
        fetched_pdfs.append(url)
        return pdf_bytes

    src = ArxivCcBySource(
        query="cat:cs.CL",
        max_results=10,
        fetch_text=fake_fetch_text,
        fetch_bytes=fake_fetch_bytes,
    )
    results = list(src.iter_documents())
    assert len(results) == 1
    doc, pages, _ = results[0]
    assert doc.document_id == "arxiv-2501.00001v1"
    assert doc.corpus == "papers"
    assert doc.license == "CC-BY-4.0"
    assert doc.year == 2025
    assert len(pages) == 3
    # Non-open papers must NEVER have their PDFs downloaded.
    assert fetched_pdfs == ["https://arxiv.org/pdf/2501.00001v1.pdf"]
    assert [paper_id for paper_id, _ in src.skipped_licenses] == [
        "2501.00002v1",
        "2501.00003v1",
        "2501.00004v1",
    ]

    strict_src = ArxivCcBySource(
        query="cat:cs.CL",
        max_results=10,
        strict_license=True,
        fetch_text=fake_fetch_text,
        fetch_bytes=fake_fetch_bytes,
    )
    with pytest.raises(LicenseViolationError, match="2501.00002v1"):
        list(strict_src.iter_documents())


def test_pinned_docs_source_parses_html_anchors_and_strips_chrome() -> None:
    sample_html = """<!doctype html>
    <html>
      <body>
        <nav>Sidebar links that must be stripped</nav>
        <main>
          <section id="automatic-prefix-caching">
            <h1>Automatic Prefix Caching<a class="headerlink" href="#automatic-prefix-caching">¶</a></h1>
            <p>APC reuses KV-cache blocks across multi-turn prompts sharing a prefix.</p>
          </section>
          <section id="block-hashing">
            <h2>Block Hashing<a class="headerlink" href="#block-hashing">¶</a></h2>
            <p>Each fixed-size token block is keyed by its prefix hash.</p>
          </section>
          <h3 id="memory-overhead">Memory Overhead</h3>
          <p>Prefix cache eviction uses LRU over inactive blocks.</p>
          <script>console.log("must not appear");</script>
        </main>
        <footer>Copyright footer stripped</footer>
      </body>
    </html>
    """
    parsed = parse_html_sections(sample_html, document_id="vllm-apc")
    assert parsed.sha256 == hashlib.sha256(sample_html.encode("utf-8")).hexdigest()
    assert [sec.anchor for sec in parsed.sections] == [
        "automatic-prefix-caching",
        "block-hashing",
        "memory-overhead",
    ]
    assert [sec.heading for sec in parsed.sections] == [
        "Automatic Prefix Caching",
        "Block Hashing",
        "Memory Overhead",
    ]
    assert [sec.level for sec in parsed.sections] == [1, 2, 3]
    assert "KV-cache blocks" in parsed.sections[0].text
    assert "Sidebar links" not in parsed.sections[0].text
    assert "must not appear" not in parsed.sections[2].text
    assert [p.printed_page for p in parsed.pages] == [
        "#automatic-prefix-caching",
        "#block-hashing",
        "#memory-overhead",
    ]

    spec = PinnedDocSpec(
        document_id="vllm-apc-test",
        title="vLLM APC",
        url="https://docs.vllm.ai/en/v0.7.3/features/automatic_prefix_caching.html",
        license="Apache-2.0",
        version="v0.7.3",
        year=2025,
    )
    src = PinnedDocsSource([spec], fetch_text=lambda _url: sample_html)
    docs = list(src.iter_documents())
    assert len(docs) == 1
    doc, pages, sections = docs[0]
    assert doc.corpus == "docs"
    assert doc.license == "Apache-2.0"
    assert doc.has_toc is True
    assert doc.page_count == 3
    assert len(pages) == 3
    assert len(sections) == 3


def test_export_corpus_parquet_and_jsonl_roundtrip(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_bytes(with_page_labels=True)
    html_text = """<html><body><main>
      <h1 id="intro">Intro</h1><p>Pinned documentation section text for retrieval chunking.</p>
    </main></body></html>"""

    sources = [
        OpenStaxSource(limit=1, fetch_bytes=lambda _url: pdf_bytes),
        PinnedDocsSource(
            [
                PinnedDocSpec(
                    document_id="rfc-9110-test",
                    title="IETF RFC 9110",
                    url="https://www.rfc-editor.org/rfc/rfc9110.html",
                    license="IETF-RFC",
                    version="RFC9110",
                    year=2022,
                )
            ],
            fetch_text=lambda _url: html_text,
        ),
    ]

    pq_dir = tmp_path / "parquet_out"
    pq_counts = export_corpus_parquet(sources, pq_dir)
    assert pq_counts["documents"] == 2
    assert pq_counts["pages"] == 4
    assert pq_counts["sections"] == 4
    assert pq_counts["chunks"] >= 4

    docs_tbl = pq.read_table(pq_dir / "documents.parquet")
    pages_tbl = pq.read_table(pq_dir / "pages.parquet")
    sections_tbl = pq.read_table(pq_dir / "sections.parquet")
    chunks_tbl = pq.read_table(pq_dir / "chunks.parquet")
    assert docs_tbl.num_rows == 2
    assert pages_tbl.num_rows == 4
    assert sections_tbl.num_rows == 4
    assert chunks_tbl.num_rows == pq_counts["chunks"]

    chunk_rows = chunks_tbl.to_pylist()
    doc_chunks = [row for row in chunk_rows if row["corpus"] == "docs"]
    assert doc_chunks
    assert all(row["anchor"] == "intro" for row in doc_chunks)

    manifest = json.loads((pq_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "parquet"
    assert manifest["license_counts"] == {"CC-BY-4.0": 1, "IETF-RFC": 1}
    assert manifest["counts"] == pq_counts
    for filename, meta in manifest["files"].items():
        actual_sha = hashlib.sha256((pq_dir / filename).read_bytes()).hexdigest()
        assert meta["sha256"] == actual_sha
        assert meta["bytes"] > 0

    jsonl_dir = tmp_path / "jsonl_out"
    jsonl_counts = export_corpus_bundle(sources, jsonl_dir)
    assert jsonl_counts == pq_counts
    assert (jsonl_dir / "documents.jsonl").is_file()

    # Empty source list must still produce valid typed empty Parquet files.
    empty_dir = tmp_path / "empty_pq"
    empty_counts = export_corpus_parquet([], empty_dir)
    assert empty_counts == {"documents": 0, "pages": 0, "sections": 0, "chunks": 0}
    assert pq.read_table(empty_dir / "documents.parquet").num_rows == 0


def test_build_corpus_cli_dry_run_and_validation(tmp_path: Path) -> None:
    runner = CliRunner()

    # Default (no --no-dry-run) and explicit --dry-run must never touch the network.
    res_default = runner.invoke(app, ["build-corpus", "--out-dir", str(tmp_path / "out"), "--limit", "2"])
    assert res_default.exit_code == 0
    assert "[DRY-RUN]" in res_default.stdout
    assert "openstax" in res_default.stdout
    assert "arxiv" in res_default.stdout
    assert "docs" in res_default.stdout

    res_dry = runner.invoke(
        app,
        ["build-corpus", "--source", "openstax", "--limit", "2", "--format", "jsonl", "--dry-run"],
    )
    assert res_dry.exit_code == 0
    assert "openstax-calculus-volume-1" in res_dry.stdout
    assert "CC-BY-4.0" in res_dry.stdout

    res_bad_src = runner.invoke(app, ["build-corpus", "--source", "pirated", "--dry-run"])
    assert res_bad_src.exit_code != 0

    res_bad_fmt = runner.invoke(app, ["build-corpus", "--format", "csv", "--dry-run"])
    assert res_bad_fmt.exit_code != 0
