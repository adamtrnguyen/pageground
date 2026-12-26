"""Open-license corpus ingestion contract, deterministic chunking, and holdout decontamination."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pageground_core.schema import (
    BenchTask,
    ChunkRecord,
    CorpusBundle,
    CorpusKind,
    DocumentRecord,
    PageRecord,
    SectionRecord,
    load_sample_bundle,
    load_tasks_file,
    validate_open_license,
)

_WS_RE = re.compile(r"\s+")
_PDF_TOC_PAGE_RE = re.compile(r"-p(\d+)$")


def resolve_section_page(
    document_id: str,
    anchor: str,
    anchor_to_page: Mapping[tuple[str, str], int],
) -> int:
    """Resolve a section's 1-based `pdf_page` from an anchor-to-page map or trailing `-p<N>` suffix."""
    direct = anchor_to_page.get((document_id, anchor))
    if direct is not None:
        return direct
    match = _PDF_TOC_PAGE_RE.search(anchor)
    if match is not None:
        return int(match.group(1))
    return 1


class CorpusSource(ABC):
    """Explicit interface for open-license corpus fetchers (OpenStax, arXiv CC-BY, pinned docs)."""

    @property
    @abstractmethod
    def source_name(self) -> str: ...

    @abstractmethod
    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]: ...


@dataclass(frozen=True)
class DecontamManifest:
    """SHA-256 fingerprint manifest preventing holdout prompt leakage into SFT/RLVR training data."""

    holdout_ids: tuple[str, ...]
    prompt_hashes: frozenset[str]
    manifest_sha256: str


def normalize_for_hash(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode("utf-8")).hexdigest()


def build_decontam_manifest(tasks: Sequence[BenchTask]) -> DecontamManifest:
    holdout = [t for t in tasks if t.split == "holdout"]
    ids = tuple(sorted(t.task_id for t in holdout))
    hashes = frozenset(prompt_hash(t.prompt) for t in holdout)
    digest = hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest()
    return DecontamManifest(holdout_ids=ids, prompt_hashes=hashes, manifest_sha256=digest)


def assert_no_holdout_leakage(train_prompts: Sequence[str], manifest: DecontamManifest) -> None:
    """Fail closed if any training prompt matches a frozen holdout prompt hash."""
    leaked = [p for p in train_prompts if prompt_hash(p) in manifest.prompt_hashes]
    if leaked:
        raise ValueError(f"holdout decontamination failure: {len(leaked)} training prompt(s) match holdout hashes")


def chunk_page(
    page: PageRecord,
    *,
    corpus: CorpusKind,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
    anchor: str | None = None,
) -> list[ChunkRecord]:
    """Deterministically slice one verbatim page into overlapping retrieval chunks."""
    if chunk_chars <= overlap_chars or chunk_chars <= 0:
        raise ValueError("chunk_chars must exceed overlap_chars and be positive")
    text = page.text.strip()
    if not text:
        return []
    step = chunk_chars - overlap_chars
    chunks: list[ChunkRecord] = []
    for idx, start in enumerate(range(0, len(text), step)):
        piece = text[start : start + chunk_chars].strip()
        if not piece:
            continue
        raw_key = f"{page.document_id}|{page.pdf_page}|{anchor or ''}|{idx}|{piece[:64]}"
        cid = hashlib.sha1(raw_key.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        chunks.append(
            ChunkRecord(
                chunk_id=cid,
                document_id=page.document_id,
                corpus=corpus,
                text=piece,
                pdf_page=page.pdf_page,
                anchor=anchor,
            )
        )
        if start + chunk_chars >= len(text):
            break
    return chunks


def _page_anchor_for(doc: DocumentRecord, pg: PageRecord) -> str | None:
    if doc.corpus == "docs" and pg.printed_page and pg.printed_page.startswith("#"):
        return pg.printed_page[1:]
    return None


def _sort_corpus_tables(tables: dict[str, list[dict[str, object]]]) -> None:
    tables["documents"].sort(key=lambda r: str(r["document_id"]))
    tables["pages"].sort(key=lambda r: (str(r["document_id"]), int(str(r["pdf_page"]))))
    tables["sections"].sort(
        key=lambda r: (str(r["document_id"]), str(r["anchor"]), int(str(r["level"])), str(r["heading"]))
    )
    tables["chunks"].sort(
        key=lambda r: (
            str(r["document_id"]),
            int(str(r["pdf_page"])) if r["pdf_page"] is not None else 0,
            str(r["anchor"] or ""),
            str(r["chunk_id"]),
        )
    )


def _append_document_rows(
    doc: DocumentRecord,
    doc_pages: Sequence[PageRecord],
    doc_sections: Sequence[SectionRecord],
    tables: dict[str, list[dict[str, object]]],
    *,
    chunk_chars: int,
    overlap_chars: int,
) -> str:
    spdx = validate_open_license(doc.license, document_id=doc.document_id)
    tables["documents"].append(asdict(doc))
    for pg in doc_pages:
        tables["pages"].append(asdict(pg))
        pg_anchor = _page_anchor_for(doc, pg)
        tables["chunks"].extend(
            asdict(ch)
            for ch in chunk_page(
                pg,
                corpus=doc.corpus,
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
                anchor=pg_anchor,
            )
        )
    tables["sections"].extend(asdict(sec) for sec in doc_sections)
    return spdx


def _collect_corpus_tables(
    sources: Sequence[CorpusSource],
    *,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, int], list[str]]:
    tables: dict[str, list[dict[str, object]]] = {
        "documents": [],
        "pages": [],
        "sections": [],
        "chunks": [],
    }
    license_counts: Counter[str] = Counter()
    source_names = [src.source_name for src in sources]

    for src in sources:
        for doc, doc_pages, doc_sections in src.iter_documents():
            spdx = _append_document_rows(
                doc,
                doc_pages,
                doc_sections,
                tables,
                chunk_chars=chunk_chars,
                overlap_chars=overlap_chars,
            )
            license_counts[spdx] += 1

    _sort_corpus_tables(tables)
    ordered_sources = sorted(dict.fromkeys(source_names))
    return tables, dict(sorted(license_counts.items())), ordered_sources


def export_corpus_bundle(
    sources: Sequence[CorpusSource],
    out_dir: Path,
    *,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
) -> dict[str, int]:
    """Validate every document against the SPDX allowlist and write HF-ready JSONL tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables, _, _ = _collect_corpus_tables(sources, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
    for name, rows in tables.items():
        target = out_dir / f"{name}.jsonl"
        with target.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {name: len(rows) for name, rows in tables.items()}


def export_corpus_parquet(
    sources: Sequence[CorpusSource],
    out_dir: Path,
    *,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
) -> dict[str, int]:
    """Validate every document against the SPDX allowlist and write typed Parquet tables + `manifest.json`."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - installed in parquet/ingest/dev extras
        raise ImportError("Install `pageground-core[parquet]` or `pageground-core[ingest]` to export Parquet.") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    tables, license_counts, source_names = _collect_corpus_tables(
        sources, chunk_chars=chunk_chars, overlap_chars=overlap_chars
    )

    schemas = {
        "documents": pa.schema(
            [
                ("document_id", pa.string()),
                ("corpus", pa.string()),
                ("title", pa.string()),
                ("license", pa.string()),
                ("source_url", pa.string()),
                ("year", pa.int64()),
                ("page_count", pa.int64()),
                ("has_toc", pa.bool_()),
                ("sha256", pa.string()),
            ]
        ),
        "pages": pa.schema(
            [
                ("document_id", pa.string()),
                ("pdf_page", pa.int64()),
                ("text", pa.string()),
                ("printed_page", pa.string()),
            ]
        ),
        "sections": pa.schema(
            [
                ("document_id", pa.string()),
                ("anchor", pa.string()),
                ("heading", pa.string()),
                ("level", pa.int64()),
                ("text", pa.string()),
            ]
        ),
        "chunks": pa.schema(
            [
                ("chunk_id", pa.string()),
                ("document_id", pa.string()),
                ("corpus", pa.string()),
                ("text", pa.string()),
                ("pdf_page", pa.int64()),
                ("anchor", pa.string()),
            ]
        ),
    }

    counts = {name: len(rows) for name, rows in tables.items()}
    file_digests: dict[str, dict[str, object]] = {}
    for name, schema in schemas.items():
        target = out_dir / f"{name}.parquet"
        table = pa.Table.from_pylist(tables[name], schema=schema)
        pq.write_table(table, target)
        raw_bytes = target.read_bytes()
        file_digests[f"{name}.parquet"] = {
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
        }

    manifest_body = {
        "format": "parquet",
        "sources": source_names,
        "counts": counts,
        "license_counts": license_counts,
        "files": file_digests,
    }
    manifest_digest = hashlib.sha256(json.dumps(manifest_body, sort_keys=True).encode("utf-8")).hexdigest()
    manifest = {**manifest_body, "manifest_sha256": manifest_digest}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return counts


@dataclass(frozen=True)
class CorpusValidationReport:
    """Result of fail-closed checksum and SPDX verification over a built corpus directory or manifest."""

    manifest_path: Path
    format: str
    document_count: int
    page_count: int
    section_count: int
    chunk_count: int
    verified_files: tuple[str, ...]
    licenses: tuple[str, ...]
    manifest_sha256: str


_CORPUS_KINDS: dict[str, CorpusKind] = {
    "books": "books",
    "papers": "papers",
    "docs": "docs",
    "web": "web",
}


def _parse_corpus_kind(raw: object) -> CorpusKind:
    cleaned = str(raw or "docs").strip().lower()
    if cleaned not in _CORPUS_KINDS:
        raise ValueError(f"unsupported corpus kind {raw!r}")
    return _CORPUS_KINDS[cleaned]


@dataclass(frozen=True)
class BuiltCorpus:
    """In-memory typed view of a verified Parquet open-license corpus directory."""

    corpus_dir: Path
    documents: tuple[DocumentRecord, ...]
    pages: tuple[PageRecord, ...]
    sections: tuple[SectionRecord, ...]
    chunks: tuple[ChunkRecord, ...]
    manifest_sha256: str = ""
    lancedb_path: Path | None = None

    def page_map(self) -> dict[tuple[str, int], str]:
        return {(p.document_id, p.pdf_page): p.text for p in self.pages}

    def lookup_page(self, document_id: str, pdf_page: int) -> str:
        return self.page_map().get((document_id, pdf_page), "")

    def documents_by_id(self) -> dict[str, DocumentRecord]:
        return {d.document_id: d for d in self.documents}

    def to_bundle(self, tasks: Sequence[BenchTask] = ()) -> CorpusBundle:
        return CorpusBundle(documents=self.documents, pages=self.pages, tasks=tuple(tasks))


def load_parquet_corpus(corpus_dir: Path, *, verify_manifest: bool = True) -> BuiltCorpus:
    """Load and SPDX-validate a built Parquet corpus (`documents`, `pages`, `sections`, `chunks`)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - installed in parquet/ingest/dev extras
        raise ImportError("Install `pageground-core[parquet]` or `pageground-core[ingest]` to load Parquet.") from exc

    resolved = corpus_dir.resolve()
    manifest_sha = ""
    if verify_manifest and ((resolved / "build_manifest.json").is_file() or (resolved / "manifest.json").is_file()):
        report = verify_built_corpus(resolved)
        manifest_sha = report.manifest_sha256

    docs_rows = pq.read_table(resolved / "documents.parquet").to_pylist()
    pages_rows = pq.read_table(resolved / "pages.parquet").to_pylist()
    sections_path = resolved / "sections.parquet"
    chunks_path = resolved / "chunks.parquet"
    sections_rows = pq.read_table(sections_path).to_pylist() if sections_path.is_file() else []
    chunks_rows = pq.read_table(chunks_path).to_pylist() if chunks_path.is_file() else []

    documents = tuple(
        DocumentRecord(
            document_id=str(r["document_id"]),
            corpus=_parse_corpus_kind(r.get("corpus")),
            title=str(r["title"]),
            license=str(r["license"]),
            source_url=str(r["source_url"]),
            year=int(r["year"]) if r.get("year") is not None else None,
            page_count=int(r.get("page_count") or 1),
            has_toc=bool(r.get("has_toc", False)),
            sha256=str(r.get("sha256") or ""),
        )
        for r in docs_rows
    )
    pages = tuple(
        PageRecord(
            document_id=str(r["document_id"]),
            pdf_page=int(r["pdf_page"]),
            text=str(r["text"]),
            printed_page=str(r["printed_page"]) if r.get("printed_page") not in (None, "") else None,
        )
        for r in pages_rows
    )
    sections = tuple(
        SectionRecord(
            document_id=str(r["document_id"]),
            anchor=str(r["anchor"]),
            heading=str(r["heading"]),
            level=int(r["level"]),
            text=str(r["text"]),
        )
        for r in sections_rows
    )
    chunks = tuple(
        ChunkRecord(
            chunk_id=str(r["chunk_id"]),
            document_id=str(r["document_id"]),
            corpus=_parse_corpus_kind(r.get("corpus")),
            text=str(r["text"]),
            pdf_page=int(r["pdf_page"]) if r.get("pdf_page") is not None else None,
            anchor=str(r["anchor"]) if r.get("anchor") not in (None, "") else None,
        )
        for r in chunks_rows
    )
    lance_dir = resolved / "index.lance"
    return BuiltCorpus(
        corpus_dir=resolved,
        documents=documents,
        pages=pages,
        sections=sections,
        chunks=chunks,
        manifest_sha256=manifest_sha,
        lancedb_path=lance_dir if lance_dir.exists() else None,
    )


def load_corpus_bundle(
    path: Path,
    *,
    tasks_path: Path | None = None,
    verify_manifest: bool = True,
) -> CorpusBundle:
    """Load a `CorpusBundle` from either a built Parquet corpus directory or a JSON bundle file."""
    if path.is_dir():
        built = load_parquet_corpus(path, verify_manifest=verify_manifest)
        tasks = load_tasks_file(tasks_path) if tasks_path is not None else ()
        return built.to_bundle(tasks=tasks)
    bundle = load_sample_bundle(path)
    if tasks_path is not None:
        return CorpusBundle(
            documents=bundle.documents,
            pages=bundle.pages,
            tasks=load_tasks_file(tasks_path),
            web_t2=bundle.web_t2,
            web_t3=bundle.web_t3,
        )
    return bundle


def _load_lancedb_module(lancedb_module: Any | None) -> Any:
    if lancedb_module is not None:
        return lancedb_module
    try:
        return importlib.import_module("lancedb")
    except ImportError as exc:
        raise ImportError("LanceDB is not installed. Run `uv sync --extra lancedb` (or omit `--build-index`).") from exc


def _enrich_lancedb_rows(
    docs_rows: Sequence[Mapping[str, Any]],
    pages_rows: Sequence[Mapping[str, Any]],
    sections_rows: Sequence[Mapping[str, Any]],
    chunks_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    titles_by_doc = {str(row["document_id"]): str(row["title"]) for row in docs_rows}
    corpus_by_doc = {str(row["document_id"]): str(row["corpus"]) for row in docs_rows}
    printed_by_page = {(str(row["document_id"]), int(row["pdf_page"])): row.get("printed_page") for row in pages_rows}
    anchor_to_page: dict[tuple[str, str], int] = {}
    for row in pages_rows:
        printed = row.get("printed_page")
        if isinstance(printed, str) and printed.startswith("#"):
            anchor_to_page[(str(row["document_id"]), printed[1:])] = int(row["pdf_page"])

    enriched_pages: list[dict[str, object]] = [
        {
            "document_id": str(row["document_id"]),
            "corpus": corpus_by_doc.get(str(row["document_id"]), "docs"),
            "title": titles_by_doc.get(str(row["document_id"]), str(row["document_id"])),
            "pdf_page": int(row["pdf_page"]),
            "printed_page": row.get("printed_page") or "",
            "text": str(row["text"]),
        }
        for row in pages_rows
    ]
    toc_rows: list[dict[str, object]] = [
        {
            "document_id": str(row["document_id"]),
            "title": str(row["heading"]),
            "pdf_page": resolve_section_page(str(row["document_id"]), str(row["anchor"]), anchor_to_page),
            "printed_page": f"#{row['anchor']}",
            "level": int(row["level"]),
        }
        for row in sections_rows
    ]
    enriched_chunks: list[dict[str, object]] = [
        {
            "chunk_id": str(row["chunk_id"]),
            "document_id": str(row["document_id"]),
            "title": titles_by_doc.get(str(row["document_id"]), str(row["document_id"])),
            "corpus": str(row["corpus"]),
            "pdf_page": int(row["pdf_page"]) if row.get("pdf_page") is not None else 0,
            "printed_page": (
                printed_by_page.get((str(row["document_id"]), int(row["pdf_page"]))) or ""
                if row.get("pdf_page") is not None
                else ""
            ),
            "anchor": row.get("anchor") or "",
            "text": str(row["text"]),
        }
        for row in chunks_rows
    ]
    return enriched_pages, toc_rows, enriched_chunks


def build_lancedb_index(
    parquet_dir: Path,
    db_path: Path,
    *,
    lancedb_module: Any | None = None,
) -> dict[str, object]:
    """Build a frozen LanceDB snapshot (`documents`, `pages`, `toc`, `chunks` + FTS) from Parquet tables."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - installed in parquet/ingest/dev extras
        raise ImportError("Install `pageground-core[parquet]` or `pageground-core[ingest]` to read Parquet.") from exc

    lancedb = _load_lancedb_module(lancedb_module)
    docs_rows = pq.read_table(parquet_dir / "documents.parquet").to_pylist()
    pages_rows = pq.read_table(parquet_dir / "pages.parquet").to_pylist()
    sections_rows = pq.read_table(parquet_dir / "sections.parquet").to_pylist()
    chunks_rows = pq.read_table(parquet_dir / "chunks.parquet").to_pylist()
    enriched_pages, toc_rows, enriched_chunks = _enrich_lancedb_rows(docs_rows, pages_rows, sections_rows, chunks_rows)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(db_path))
    table_counts: dict[str, int] = {}
    for tbl_name, rows in (
        ("documents", docs_rows),
        ("pages", enriched_pages),
        ("toc", toc_rows),
        ("chunks", enriched_chunks),
    ):
        if rows:
            db.create_table(tbl_name, data=rows, mode="overwrite")
        table_counts[tbl_name] = len(rows)

    fts_built = False
    if enriched_chunks:
        chunks_tbl = db.open_table("chunks")
        chunks_tbl.create_fts_index("text", replace=True)
        fts_built = True

    return {
        "built": True,
        "db_path": str(db_path),
        "tables": table_counts,
        "fts_index": fts_built,
    }


def _verify_parquet_document_licenses(corpus_dir: Path) -> None:
    docs_pq = corpus_dir / "documents.parquet"
    if not docs_pq.is_file():
        raise FileNotFoundError(f"missing documents table: {docs_pq}")
    import pyarrow.parquet as pq

    for row in pq.read_table(docs_pq).to_pylist():
        validate_open_license(str(row.get("license") or ""), document_id=str(row.get("document_id") or ""))


def _verify_jsonl_document_licenses(corpus_dir: Path) -> None:
    docs_jsonl = corpus_dir / "documents.jsonl"
    if not docs_jsonl.is_file():
        raise FileNotFoundError(f"missing documents table: {docs_jsonl}")
    for line in docs_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        validate_open_license(str(row.get("license") or ""), document_id=str(row.get("document_id") or ""))


def _verify_document_table_licenses(corpus_dir: Path, fmt: str) -> None:
    if fmt == "parquet":
        _verify_parquet_document_licenses(corpus_dir)
    elif fmt == "jsonl":
        _verify_jsonl_document_licenses(corpus_dir)


def _resolve_manifest_path(path: Path) -> tuple[Path, Path]:
    if not path.is_dir():
        return path, path.parent
    candidates = (path / "build_manifest.json", path / "manifest.json")
    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        raise FileNotFoundError(f"no build_manifest.json or manifest.json found in {path}")
    return found, path


def _verify_manifest_files(corpus_dir: Path, manifest_path: Path, raw_files: object) -> list[str]:
    if not isinstance(raw_files, Mapping) or not raw_files:
        raise ValueError(f"{manifest_path}: missing non-empty 'files' checksum table")
    verified_files: list[str] = []
    for filename, meta in sorted(raw_files.items()):
        if not isinstance(meta, Mapping):
            raise ValueError(f"{manifest_path}: invalid file entry for {filename!r}")
        file_path = corpus_dir / str(filename)
        if not file_path.is_file():
            raise FileNotFoundError(f"{manifest_path}: missing corpus artifact {file_path}")
        payload = file_path.read_bytes()
        actual_sha = hashlib.sha256(payload).hexdigest()
        want_sha = str(meta.get("sha256") or "").strip().lower()
        want_bytes = meta.get("bytes")
        if actual_sha != want_sha:
            raise ValueError(f"{file_path}: sha256 mismatch (expected {want_sha}, got {actual_sha})")
        if isinstance(want_bytes, int) and len(payload) != want_bytes:
            raise ValueError(f"{file_path}: byte size mismatch (expected {want_bytes}, got {len(payload)})")
        verified_files.append(str(filename))
    return verified_files


def verify_built_corpus(path: Path) -> CorpusValidationReport:
    """Fail-closed verify SHA-256 checksums, manifest integrity, and SPDX licenses of a built corpus."""
    manifest_path, corpus_dir = _resolve_manifest_path(path)
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{manifest_path}: manifest must be a JSON object")

    digest_key = "build_sha256" if "build_sha256" in raw else "manifest_sha256"
    recorded_digest = str(raw.get(digest_key) or "").strip().lower()
    if not recorded_digest:
        raise ValueError(f"{manifest_path}: missing {digest_key}")
    body = {k: v for k, v in raw.items() if k != digest_key}
    expected_digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    if recorded_digest != expected_digest:
        raise ValueError(
            f"{manifest_path}: {digest_key} mismatch (recorded={recorded_digest}, computed={expected_digest})"
        )

    verified_files = _verify_manifest_files(corpus_dir, manifest_path, raw.get("files"))

    raw_licenses = raw.get("license_counts")
    licenses = (
        [validate_open_license(str(lic)) for lic in sorted(raw_licenses)] if isinstance(raw_licenses, Mapping) else []
    )

    fmt = str(raw.get("format") or "parquet").strip().lower()
    _verify_document_table_licenses(corpus_dir, fmt)

    raw_counts = raw.get("counts")
    counts = raw_counts if isinstance(raw_counts, Mapping) else {}
    return CorpusValidationReport(
        manifest_path=manifest_path,
        format=fmt,
        document_count=int(counts.get("documents", 0)),
        page_count=int(counts.get("pages", 0)),
        section_count=int(counts.get("sections", 0)),
        chunk_count=int(counts.get("chunks", 0)),
        verified_files=tuple(verified_files),
        licenses=tuple(licenses),
        manifest_sha256=recorded_digest,
    )
