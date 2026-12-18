"""Open-license corpus ingestion contract, deterministic chunking, and holdout decontamination."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from pageground_core.schema import (
    BenchTask,
    ChunkRecord,
    CorpusKind,
    DocumentRecord,
    PageRecord,
    SectionRecord,
    validate_open_license,
)

_WS_RE = re.compile(r"\s+")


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


def _collect_corpus_tables(
    sources: Sequence[CorpusSource],
    *,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, int], list[str]]:
    docs: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    sections: list[dict[str, object]] = []
    chunks: list[dict[str, object]] = []
    license_counts: Counter[str] = Counter()
    source_names = [src.source_name for src in sources]

    for src in sources:
        for doc, doc_pages, doc_sections in src.iter_documents():
            spdx = validate_open_license(doc.license, document_id=doc.document_id)
            license_counts[spdx] += 1
            docs.append(asdict(doc))
            for pg in doc_pages:
                pages.append(asdict(pg))
                pg_anchor = (
                    pg.printed_page[1:]
                    if doc.corpus == "docs" and pg.printed_page and pg.printed_page.startswith("#")
                    else None
                )
                chunks.extend(
                    asdict(ch)
                    for ch in chunk_page(
                        pg,
                        corpus=doc.corpus,
                        chunk_chars=chunk_chars,
                        overlap_chars=overlap_chars,
                        anchor=pg_anchor,
                    )
                )
            sections.extend(asdict(sec) for sec in doc_sections)

    tables = {
        "documents": docs,
        "pages": pages,
        "sections": sections,
        "chunks": chunks,
    }
    return tables, dict(sorted(license_counts.items())), source_names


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
