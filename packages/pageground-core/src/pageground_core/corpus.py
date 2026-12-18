"""Open-license corpus ingestion contract, deterministic chunking, and holdout decontamination."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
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
        raw_key = f"{page.document_id}|{page.pdf_page}|{idx}|{piece[:64]}"
        cid = hashlib.sha1(raw_key.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
        chunks.append(
            ChunkRecord(
                chunk_id=cid,
                document_id=page.document_id,
                corpus=corpus,
                text=piece,
                pdf_page=page.pdf_page,
            )
        )
        if start + chunk_chars >= len(text):
            break
    return chunks


def export_corpus_bundle(
    sources: Sequence[CorpusSource],
    out_dir: Path,
    *,
    chunk_chars: int = 1000,
    overlap_chars: int = 150,
) -> dict[str, int]:
    """Validate every document against the SPDX allowlist and write HF-ready JSONL tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    docs: list[dict[str, object]] = []
    pages: list[dict[str, object]] = []
    sections: list[dict[str, object]] = []
    chunks: list[dict[str, object]] = []

    for src in sources:
        for doc, doc_pages, doc_sections in src.iter_documents():
            validate_open_license(doc.license, document_id=doc.document_id)
            docs.append(asdict(doc))
            for pg in doc_pages:
                pages.append(asdict(pg))
                chunks.extend(
                    asdict(ch)
                    for ch in chunk_page(pg, corpus=doc.corpus, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
                )
            sections.extend(asdict(sec) for sec in doc_sections)

    tables = {
        "documents": docs,
        "pages": pages,
        "sections": sections,
        "chunks": chunks,
    }
    for name, rows in tables.items():
        target = out_dir / f"{name}.jsonl"
        with target.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    return {name: len(rows) for name, rows in tables.items()}
