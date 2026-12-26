"""Offline tests for pinned `manifest.toml`, SHA-256 download cache, deterministic Parquet rebuild, and CLI."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import pymupdf
import pytest
from typer.testing import CliRunner

from pageground_bench.cli import create_app
from pageground_core.corpus import verify_built_corpus
from pageground_core.schema import ALLOWED_OPEN_LICENSES, LicenseViolationError
from pageground_core.sources import (
    DEFAULT_OPENSTAX_CATALOG,
    ChecksumMismatchError,
    CorpusManifest,
    DownloadCache,
    FetchBytesFn,
    ManifestTarget,
    build_corpus_from_manifest,
    load_corpus_manifest,
    parse_html_sections,
    render_locked_manifest_toml,
)
from tests.fakes import FakeLanceDBModule

_ARXIV_VERSION_RE = re.compile(r"v\d+$")


def _make_pdf(title: str) -> bytes:
    doc = pymupdf.open()
    for idx, body in enumerate(
        (
            f"{title}: Page 1 discusses deterministic page provenance and open licensing.",
            f"{title}: Page 2 evaluates verifiable quote spans and retrieval recall.",
        ),
        start=1,
    ):
        page = doc.new_page()
        page.insert_text((72, 72), f"Section {idx}: {body}")
    doc.set_toc([[1, "Section 1", 1], [1, "Section 2", 2]])
    raw = doc.tobytes()
    doc.close()
    return raw


def _make_html(title: str, anchor: str) -> bytes:
    html = (
        "<!doctype html><html><body><main>"
        f"<section id='{anchor}'><h1>{title}</h1>"
        f"<p>{title} provides version-pinned specification semantics for grounded retrieval.</p>"
        "</section>"
        "<section id='details'><h2>Details</h2>"
        "<p>Every section anchor maps deterministically to a synthetic page coordinate.</p>"
        "</section>"
        "</main></body></html>"
    )
    return html.encode("utf-8")


def _fake_fetcher_factory() -> tuple[FetchBytesFn, list[str]]:
    pdf_cache = {
        "openstax": _make_pdf("OpenStax Textbook"),
        "arxiv": _make_pdf("arXiv Paper"),
    }
    calls: list[str] = []

    def fetch(url: str) -> bytes:
        calls.append(url)
        if "openstax.org" in url:
            return pdf_cache["openstax"]
        if "arxiv.org" in url:
            return pdf_cache["arxiv"]
        if "rfc9110" in url:
            return _make_html("IETF RFC 9110", "http-semantics")
        if "cuda.html" in url:
            return _make_html("PyTorch CUDA Semantics", "cuda-semantics")
        return _make_html("Pinned Technical Doc", "overview")

    return fetch, calls


def _unlocked_manifest_for_offline_fakes() -> CorpusManifest:
    """Copy the bundled manifest with empty `sha256` fields so offline synthetic fixtures can exercise builds."""
    base = load_corpus_manifest()
    unlocked_targets = tuple(
        ManifestTarget(
            target_id=t.target_id,
            source_kind=t.source_kind,
            corpus=t.corpus,
            title=t.title,
            spdx_license=t.spdx_license,
            tier=t.tier,
            url=t.url,
            source_url=t.source_url,
            year=t.year,
            version=t.version,
            sha256="",
        )
        for t in base.targets
    )
    return CorpusManifest(
        schema_version=base.schema_version,
        manifest_id=base.manifest_id,
        description=base.description,
        targets=unlocked_targets,
        sha256=base.sha256,
    )


def test_bundled_manifest_profiles_version_pins_and_spdx_gate(tmp_path: Path) -> None:
    manifest = load_corpus_manifest()
    assert manifest.schema_version == "1"
    assert manifest.manifest_id == "pageground-corpus-v1"
    assert len(manifest.sha256) == 64

    smoke = manifest.select(profile="smoke")
    full = manifest.select(profile="full")
    assert 3 <= len(smoke) <= 4
    assert 10 <= len(full) <= 15
    assert {t.source_kind for t in smoke} == {"openstax", "arxiv", "docs"}
    assert {t.source_kind for t in full} == {"openstax", "arxiv", "docs"}

    for target in full:
        assert target.spdx_license in ALLOWED_OPEN_LICENSES
        if target.source_kind == "arxiv":
            assert _ARXIV_VERSION_RE.search(target.target_id), f"missing version pin: {target.target_id}"
            assert _ARXIV_VERSION_RE.search(target.version), f"missing version field: {target.version}"

    # OpenStax catalog and manifest.toml stay in lockstep with zero stale URLs
    manifest_openstax = [(t.target_id, t.url) for t in full if t.source_kind == "openstax"]
    catalog_openstax = [(e.document_id, e.pdf_url) for e in DEFAULT_OPENSTAX_CATALOG]
    assert manifest_openstax == catalog_openstax

    # 12 immutable targets (5 OpenStax + 5 arXiv + 2 IETF RFCs) carry pinned SHA-256 digests;
    # 2 Sphinx/ReadTheDocs HTML targets stay unlocked so upstream chrome tweaks do not break builds.
    pinned_ids = {t.target_id for t in full if len(t.normalized_sha256) == 64}
    unlocked_ids = {t.target_id for t in full if not t.normalized_sha256}
    assert len(pinned_ids) == 12
    assert unlocked_ids == {"pytorch-2.6-cuda-semantics", "ray-2.43.0-serve-architecture"}

    # Fail closed on non-allowlisted SPDX license in custom manifest
    bad_license_toml = tmp_path / "bad_license.toml"
    bad_license_toml.write_text(
        """
schema_version = "1"
manifest_id = "bad"
description = "Should fail closed"

[[targets]]
target_id = "closed-book"
source_kind = "openstax"
corpus = "books"
title = "Non-Commercial Book"
spdx_license = "CC-BY-NC-SA-4.0"
tier = "smoke"
url = "https://example.org/book.pdf"
source_url = "https://example.org/book"
sha256 = ""
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LicenseViolationError):
        load_corpus_manifest(bad_license_toml)

    # Fail closed on malformed sha256 or duplicate target_id
    bad_sha_toml = tmp_path / "bad_sha.toml"
    bad_sha_toml.write_text(
        """
schema_version = "1"
manifest_id = "bad-sha"
description = "Bad checksum format"

[[targets]]
target_id = "doc-1"
source_kind = "docs"
corpus = "docs"
title = "Doc 1"
spdx_license = "MIT"
tier = "smoke"
url = "https://example.org/doc1.html"
source_url = "https://example.org/doc1.html"
sha256 = "not-a-valid-hex-digest"
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="64-char"):
        load_corpus_manifest(bad_sha_toml)


def test_download_cache_hit_and_fail_closed_sha256_verification(tmp_path: Path) -> None:
    payload = _make_html("Spec Doc", "intro")
    good_sha = hashlib.sha256(payload).hexdigest()
    fetches: list[str] = []

    def fake_fetch(url: str) -> bytes:
        fetches.append(url)
        return payload

    cache = DownloadCache(tmp_path / "cache", fetch_bytes=fake_fetch)
    target = ManifestTarget(
        target_id="spec-doc-v1",
        source_kind="docs",
        corpus="docs",
        title="Spec Doc",
        spdx_license="Apache-2.0",
        tier="smoke",
        url="https://example.org/spec/v1.html",
        source_url="https://example.org/spec/v1.html",
        sha256=good_sha,
    )

    first = cache.get(target)
    assert first.cache_hit is False
    assert first.sha256 == good_sha
    assert first.checksum_locked is True
    assert len(fetches) == 1

    # Second fetch is an instant cache hit (zero network calls)
    second = cache.get(target)
    assert second.cache_hit is True
    assert second.payload == payload
    assert len(fetches) == 1

    # Tampering with cached file fails closed immediately on cache hit
    cache.path_for(target).write_bytes(b"corrupted bytes")
    with pytest.raises(ChecksumMismatchError, match="cached target"):
        cache.get(target)

    # Mismatched checksum on fresh fetch fails closed and does NOT poison cache
    wrong_target = ManifestTarget(
        target_id="wrong-doc",
        source_kind="docs",
        corpus="docs",
        title="Wrong Checksum Doc",
        spdx_license="MIT",
        tier="smoke",
        url="https://example.org/wrong.html",
        source_url="https://example.org/wrong.html",
        sha256="0" * 64,
    )
    with pytest.raises(ChecksumMismatchError, match="fetched target"):
        cache.get(wrong_target)
    assert not cache.path_for(wrong_target).exists()


def test_deterministic_parquet_rebuild_cache_reuse_lock_and_lancedb_index(tmp_path: Path) -> None:
    fetch, calls = _fake_fetcher_factory()
    cache_dir = tmp_path / "cache"
    out_1 = tmp_path / "build_1"
    out_2 = tmp_path / "build_2"

    # Bundled pinned manifest must fail closed against synthetic mismatched bytes.
    with pytest.raises(ChecksumMismatchError, match="fetched target"):
        build_corpus_from_manifest(
            profile="smoke",
            out_dir=tmp_path / "should_fail",
            cache_dir=tmp_path / "should_fail_cache",
            output_format="parquet",
            fetch_bytes=fetch,
        )
    calls.clear()

    offline_manifest = _unlocked_manifest_for_offline_fakes()
    r1 = build_corpus_from_manifest(
        manifest=offline_manifest,
        profile="smoke",
        out_dir=out_1,
        cache_dir=cache_dir,
        output_format="parquet",
        lock_checksums=True,
        fetch_bytes=fetch,
    )
    assert r1.cache_misses == 4
    assert r1.cache_hits == 0
    assert len(calls) == 4
    assert r1.counts["documents"] == 4
    assert r1.counts["pages"] >= 8
    assert r1.counts["chunks"] >= 8
    assert r1.locked_manifest_path is not None
    assert r1.locked_manifest_path.is_file()

    # Second build reuses cache (0 new fetches!) and produces byte-identical Parquet + build_manifest.json
    r2 = build_corpus_from_manifest(
        manifest=offline_manifest,
        profile="smoke",
        out_dir=out_2,
        cache_dir=cache_dir,
        output_format="parquet",
        max_workers=2,
        fetch_bytes=fetch,
    )
    assert r2.cache_misses == 0
    assert r2.cache_hits == 4
    assert len(calls) == 4
    assert r1.build_sha256 == r2.build_sha256
    assert r1.build_manifest_path.read_bytes() == r2.build_manifest_path.read_bytes()

    for artifact in ("documents.parquet", "pages.parquet", "sections.parquet", "chunks.parquet"):
        h1 = hashlib.sha256((out_1 / artifact).read_bytes()).hexdigest()
        h2 = hashlib.sha256((out_2 / artifact).read_bytes()).hexdigest()
        assert h1 == h2

    # Verify deterministic row ordering in exported Parquet tables
    doc_ids = [row["document_id"] for row in pq.read_table(out_1 / "documents.parquet").to_pylist()]
    assert doc_ids == sorted(doc_ids)
    page_keys = [(row["document_id"], row["pdf_page"]) for row in pq.read_table(out_1 / "pages.parquet").to_pylist()]
    assert page_keys == sorted(page_keys)

    # Verify locked manifest reloads and enforces exact checksums
    locked = load_corpus_manifest(r1.locked_manifest_path)
    smoke_locked = locked.select(profile="smoke")
    assert all(len(t.normalized_sha256) == 64 for t in smoke_locked)

    # Verify build_manifest.json passes fail-closed verify_built_corpus, and tampering is rejected
    report = verify_built_corpus(out_1)
    assert report.document_count == 4
    assert report.manifest_sha256 == r1.build_sha256
    assert set(report.verified_files) == {
        "chunks.parquet",
        "documents.parquet",
        "pages.parquet",
        "sections.parquet",
    }

    (out_2 / "documents.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        verify_built_corpus(out_2)

    # Verify optional LanceDB index build with injected fake lancedb module
    fake_lance = FakeLanceDBModule()
    out_3 = tmp_path / "build_with_index"
    r3 = build_corpus_from_manifest(
        manifest=locked,
        profile="smoke",
        out_dir=out_3,
        cache_dir=cache_dir,
        output_format="parquet",
        build_index=True,
        fetch_bytes=fetch,
        lancedb_module=fake_lance,
    )
    assert r3.lancedb_index["built"] is True
    assert r3.lancedb_index["fts_index"] is True
    assert set(fake_lance.last_connection.tables) == {"documents", "pages", "toc", "chunks"}
    assert fake_lance.last_connection.tables["chunks"].fts_columns == ["text"]


def test_cli_build_corpus_profiles_execute_and_validate_corpus(tmp_path: Path) -> None:
    fetch, calls = _fake_fetcher_factory()
    cli_app = create_app(fetch_bytes=fetch)
    runner = CliRunner()

    # 1. Dry-run smoke vs full profiles without hitting network
    res_smoke_dry = runner.invoke(cli_app, ["build-corpus", "--profile", "smoke", "--dry-run"])
    assert res_smoke_dry.exit_code == 0
    assert "[DRY-RUN]" in res_smoke_dry.stdout
    assert "profile=smoke 4 target(s)" in res_smoke_dry.stdout
    assert len(calls) == 0

    res_full_dry = runner.invoke(cli_app, ["build-corpus", "--profile", "full", "--dry-run"])
    assert res_full_dry.exit_code == 0
    assert "profile=full 14 target(s)" in res_full_dry.stdout
    assert len(calls) == 0

    # 2. Execute smoke build via CLI with fake fetcher + checksum locking
    offline_manifest_path = tmp_path / "offline_manifest.toml"
    offline_manifest_path.write_text(
        render_locked_manifest_toml(_unlocked_manifest_for_offline_fakes(), {}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "smoke_out"
    cache_dir = tmp_path / "smoke_cache"
    res_exec = runner.invoke(
        cli_app,
        [
            "build-corpus",
            "--manifest",
            str(offline_manifest_path),
            "--profile",
            "smoke",
            "--out-dir",
            str(out_dir),
            "--cache-dir",
            str(cache_dir),
            "--lock-checksums",
            "--no-dry-run",
        ],
    )
    assert res_exec.exit_code == 0
    assert "Built parquet corpus" in res_exec.stdout
    assert "4 docs" in res_exec.stdout
    assert "omitted" in res_exec.stdout
    assert (out_dir / "build_manifest.json").is_file()
    assert (out_dir / "corpus_manifest.lock.toml").is_file()

    # 3. Validate built corpus directory & locked TOML manifest via `validate-corpus`
    res_val = runner.invoke(cli_app, ["validate-corpus", "--path", str(out_dir)])
    assert res_val.exit_code == 0
    assert "OK: verified parquet corpus (4 docs" in res_val.stdout
    assert "SHA-256 OK" in res_val.stdout

    res_val_toml = runner.invoke(cli_app, ["validate-corpus", "--path", str(out_dir / "corpus_manifest.lock.toml")])
    assert res_val_toml.exit_code == 0
    assert "OK: manifest pageground-corpus-v1" in res_val_toml.stdout

    # 4. Tamper with an artifact -> `validate-corpus` fails closed with non-zero exit code
    (out_dir / "pages.parquet").write_bytes(b"corrupt")
    res_bad = runner.invoke(cli_app, ["validate-corpus", "--path", str(out_dir)])
    assert res_bad.exit_code != 0
    assert "sha256 mismatch" in res_bad.output

    # 5. Invalid profile fails fast
    res_bad_prof = runner.invoke(cli_app, ["build-corpus", "--profile", "mega", "--dry-run"])
    assert res_bad_prof.exit_code != 0

    # 6. Verify `build_manifest.json` JSON structure directly
    bm = json.loads((out_dir / "build_manifest.json").read_text(encoding="utf-8"))
    assert bm["profile"] == "smoke"
    assert len(bm["input_manifest_sha256"]) == 64
    assert len(bm["build_sha256"]) == 64
    assert "pyarrow" in bm["tool_versions"]


def test_parse_html_sections_large_rfc_scale_avoids_quadratic_tag_hashing() -> None:
    # Regression test for O(N^2) bs4.Tag set membership on large (~300 KB, 250-heading) RFC-like HTML.
    paragraph = (
        "<p>HTTP semantics define stateless request and response framing with deterministic header "
        "field validation, caching directives, content negotiation, and conditional requests across "
        "intermediaries and origin servers.</p>"
    )
    sections_html = "".join(
        f"<section id='section-{i}'>"
        f"<h2><a class='selfRef' href='#section-{i}'>{i}.</a> "
        f"<a class='selfRef' href='#name-sec-{i}'>Specification Section {i}</a></h2>"
        f"{paragraph * 5}"
        f"</section>"
        for i in range(1, 251)
    )
    large_html = f"<!doctype html><html><body><main><div id='rfc-body'>{sections_html}</div></main></body></html>"
    assert len(large_html) > 250_000

    t0 = time.perf_counter()
    parsed = parse_html_sections(large_html, document_id="synthetic-rfc-large")
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.0, f"parse_html_sections took {elapsed:.2f}s (expected < 2.0s)"
    assert len(parsed.sections) == 250
    assert len(parsed.pages) == 250
    assert parsed.sections[0].anchor == "section-1"
    assert parsed.sections[249].anchor == "section-250"
    assert "stateless request" in parsed.sections[0].text
    assert "Specification Section 1" not in parsed.sections[0].text


def test_build_corpus_defaults_to_single_worker_safe_for_unguarded_scripts(tmp_path: Path) -> None:
    """PG-P1-3: Library API defaults to max_workers=1 so unguarded scripts never re-execute via macOS spawn."""
    import inspect
    import subprocess
    import sys

    sig = inspect.signature(build_corpus_from_manifest)
    assert sig.parameters["max_workers"].default == 1

    # Run a real unguarded script (no `if __name__ == "__main__":`) over >512 KB cached PDFs.
    big_pdf = _make_pdf("Large Textbook " + ("content " * 500))
    manifest_toml = tmp_path / "m.toml"
    manifest_toml.write_text(
        'schema_version = "1"\nmanifest_id = "spawn-guard"\ndescription = "test"\n\n'
        '[[targets]]\ntarget_id = "b1"\nsource_kind = "openstax"\ncorpus = "books"\n'
        'title = "B1"\nspdx_license = "CC-BY-4.0"\ntier = "full"\n'
        'url = "https://example.org/b1.pdf"\nsource_url = "https://example.org/b1"\nsha256 = ""\n\n'
        '[[targets]]\ntarget_id = "b2"\nsource_kind = "openstax"\ncorpus = "books"\n'
        'title = "B2"\nspdx_license = "CC-BY-4.0"\ntier = "full"\n'
        'url = "https://example.org/b2.pdf"\nsource_url = "https://example.org/b2"\nsha256 = ""\n',
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache" / "openstax"
    cache_dir.mkdir(parents=True)
    for tid in ("b1", "b2"):
        (cache_dir / f"{tid}.pdf").write_bytes(big_pdf)
    out_dir = tmp_path / "out"
    script = tmp_path / "unguarded_runner.py"
    script.write_text(
        "from pathlib import Path\n"
        "from pageground_core.sources import build_corpus_from_manifest\n"
        f"r = build_corpus_from_manifest(manifest_path=Path({str(manifest_toml)!r}), "
        f"out_dir=Path({str(out_dir)!r}), cache_dir=Path({str(tmp_path / 'cache')!r}))\n"
        "print('BUILD_OK', r.build_sha256)\n",
        encoding="utf-8",
    )
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("BUILD_OK ")]
    assert len(lines) == 1, f"expected 1 execution, got {lines!r} (stderr={proc.stderr!r})"
