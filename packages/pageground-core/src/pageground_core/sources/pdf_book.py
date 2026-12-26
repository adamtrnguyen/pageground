"""PDF page, explicit `/PageLabels` folio, and embedded TOC extraction for open-license books and papers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from pageground_core.schema import PageRecord, SectionRecord


@dataclass(frozen=True)
class PdfTocEntry:
    """One bookmark entry extracted from a PDF's embedded table of contents."""

    level: int
    title: str
    pdf_page: int | None
    printed_page: str | None = None


@dataclass(frozen=True)
class ExtractedPdf:
    """Verbatim per-page text, explicit printed folios, TOC entries, and sections for one PDF."""

    pages: tuple[PageRecord, ...]
    toc: tuple[PdfTocEntry, ...]
    sections: tuple[SectionRecord, ...]
    page_count: int
    has_toc: bool
    sha256: str


def _read_doc_page_labels(doc: Any, page_count: int) -> list[str | None]:
    """Read explicit `/PageLabels` directly from an already-open PyMuPDF document (never guesses)."""
    if page_count <= 0:
        return []
    blank: list[str | None] = [None] * page_count
    try:
        catalog = doc.pdf_catalog()
        if not catalog:
            return blank
        key_type, _ = doc.xref_get_key(catalog, "PageLabels")
        if key_type == "null":
            return blank
        out: list[str | None] = []
        for i in range(page_count):
            raw_label = doc.load_page(i).get_label()
            cleaned = str(raw_label).strip() if raw_label else ""
            out.append(cleaned or None)
        return out
    except Exception:  # noqa: BLE001 - malformed /PageLabels must not fail the document
        return blank


def read_pdf_page_labels(pdf_bytes: bytes, page_count: int) -> list[str | None]:
    """Return exact `/PageLabels` folios via PyMuPDF `get_label()`, or `None` per page when absent (never guesses)."""
    if page_count <= 0:
        return []
    blank: list[str | None] = [None] * page_count
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`pymupdf`) to read PDF page labels.") from exc

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return _read_doc_page_labels(doc, page_count)
    except Exception:  # noqa: BLE001 - malformed PDF bytes must not fail closed callers
        return blank


def _section_end_page(
    toc: tuple[PdfTocEntry, ...],
    idx: int,
    start_page: int,
    page_count: int,
) -> int:
    for later in toc[idx + 1 :]:
        if later.pdf_page is not None and later.pdf_page >= start_page:
            return later.pdf_page - 1 if later.pdf_page > start_page else start_page
    return page_count


def _toc_entry_to_section(
    document_id: str,
    idx: int,
    entry: PdfTocEntry,
    toc: tuple[PdfTocEntry, ...],
    page_text_by_num: dict[int, str],
    page_count: int,
) -> SectionRecord:
    start_page = entry.pdf_page
    if start_page is None or start_page < 1 or start_page > page_count:
        return SectionRecord(
            document_id=document_id,
            anchor=f"toc-{idx + 1}",
            heading=entry.title,
            level=max(1, entry.level),
            text="",
        )
    end_page = _section_end_page(toc, idx, start_page, page_count)
    chunks = [page_text_by_num[p] for p in range(start_page, end_page + 1) if p in page_text_by_num]
    return SectionRecord(
        document_id=document_id,
        anchor=f"toc-{idx + 1}-p{start_page}",
        heading=entry.title,
        level=max(1, entry.level),
        text="\n\n".join(chunks),
    )


def _toc_to_sections(
    document_id: str,
    toc: tuple[PdfTocEntry, ...],
    page_text_by_num: dict[int, str],
    page_count: int,
) -> tuple[SectionRecord, ...]:
    return tuple(
        _toc_entry_to_section(document_id, idx, entry, toc, page_text_by_num, page_count)
        for idx, entry in enumerate(toc)
    )


def _extract_pdf_pages(
    doc: Any,
    document_id: str,
    page_count: int,
    labels: list[str | None],
) -> tuple[list[PageRecord], dict[int, str]]:
    pages: list[PageRecord] = []
    page_text_by_num: dict[int, str] = {}
    for pno in range(1, page_count + 1):
        raw_text = doc.load_page(pno - 1).get_text("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if not text:
            continue
        printed = labels[pno - 1] if pno - 1 < len(labels) else None
        pages.append(PageRecord(document_id=document_id, pdf_page=pno, text=text, printed_page=printed))
        page_text_by_num[pno] = text
    return pages, page_text_by_num


def _extract_pdf_toc(doc: Any, page_count: int, labels: list[str | None]) -> tuple[PdfTocEntry, ...]:
    toc_entries: list[PdfTocEntry] = []
    for row in doc.get_toc(simple=True):
        if len(row) < 3:
            continue
        title = " ".join(str(row[1]).split())
        if not title:
            continue
        pno_int = int(row[2])
        pno = pno_int if 1 <= pno_int <= page_count else None
        printed = labels[pno - 1] if pno is not None and pno - 1 < len(labels) else None
        toc_entries.append(PdfTocEntry(level=max(1, int(row[0])), title=title, pdf_page=pno, printed_page=printed))
    return tuple(toc_entries)


def extract_pdf_pages_and_toc(
    pdf_bytes: bytes,
    document_id: str,
    *,
    sha256: str | None = None,
) -> ExtractedPdf:
    """Extract verbatim pages, exact `/PageLabels` (`get_label()`), and embedded TOC via a single PyMuPDF parse."""
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`pymupdf`) to parse PDF documents.") from exc

    digest = sha256 if sha256 is not None else hashlib.sha256(pdf_bytes).hexdigest()
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = int(doc.page_count)
        labels = _read_doc_page_labels(doc, page_count)
        pages, page_text_by_num = _extract_pdf_pages(doc, document_id, page_count, labels)
        toc_tuple = _extract_pdf_toc(doc, page_count, labels)

    sections = _toc_to_sections(document_id, toc_tuple, page_text_by_num, page_count)
    return ExtractedPdf(
        pages=tuple(pages),
        toc=toc_tuple,
        sections=sections,
        page_count=page_count,
        has_toc=bool(toc_tuple),
        sha256=digest,
    )
