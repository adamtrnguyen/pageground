"""PDF page, explicit `/PageLabels` folio, and embedded TOC extraction for open-license books and papers."""

from __future__ import annotations

import hashlib
import io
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


def read_pdf_page_labels(pdf_bytes: bytes, page_count: int) -> list[str | None]:
    """Return exact `/PageLabels` folios via `pypdf`, or `None` per page when absent (never guesses)."""
    blank: list[str | None] = [None] * page_count
    if page_count <= 0:
        return []
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`pypdf`) to read PDF page labels.") from exc

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
        raw_root: Any = reader.trailer.get("/Root")
        root: Any = raw_root.get_object() if hasattr(raw_root, "get_object") else raw_root
        # Only trust explicit /PageLabels; otherwise pypdf fabricates 1-based sheet numbers.
        if not root or "/PageLabels" not in root:
            return blank
        labels = reader.page_labels
    except Exception:  # noqa: BLE001 - malformed /PageLabels must not fail the document
        return blank

    out: list[str | None] = []
    for i in range(page_count):
        raw_label = labels[i] if i < len(labels) and labels[i] is not None else ""
        cleaned = str(raw_label).strip()
        out.append(cleaned or None)
    return out


def _toc_to_sections(
    document_id: str,
    toc: tuple[PdfTocEntry, ...],
    page_text_by_num: dict[int, str],
    page_count: int,
) -> tuple[SectionRecord, ...]:
    if not toc:
        return ()
    sections: list[SectionRecord] = []
    for idx, entry in enumerate(toc):
        start_page = entry.pdf_page
        if start_page is None or start_page < 1 or start_page > page_count:
            sections.append(
                SectionRecord(
                    document_id=document_id,
                    anchor=f"toc-{idx + 1}",
                    heading=entry.title,
                    level=max(1, entry.level),
                    text="",
                )
            )
            continue
        next_start: int | None = None
        for later in toc[idx + 1 :]:
            if later.pdf_page is not None and later.pdf_page >= start_page:
                next_start = later.pdf_page
                break
        if next_start is None:
            end_page = page_count
        elif next_start > start_page:
            end_page = next_start - 1
        else:
            end_page = start_page
        chunks = [page_text_by_num[p] for p in range(start_page, end_page + 1) if p in page_text_by_num]
        sections.append(
            SectionRecord(
                document_id=document_id,
                anchor=f"toc-{idx + 1}-p{start_page}",
                heading=entry.title,
                level=max(1, entry.level),
                text="\n\n".join(chunks),
            )
        )
    return tuple(sections)


def extract_pdf_pages_and_toc(pdf_bytes: bytes, document_id: str) -> ExtractedPdf:
    """Extract verbatim pages (`pymupdf`), exact `/PageLabels` (`pypdf`), and embedded TOC from PDF bytes."""
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`pymupdf`) to parse PDF documents.") from exc

    digest = hashlib.sha256(pdf_bytes).hexdigest()
    pages: list[PageRecord] = []
    page_text_by_num: dict[int, str] = {}
    toc_entries: list[PdfTocEntry] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page_count = int(doc.page_count)
        labels = read_pdf_page_labels(pdf_bytes, page_count)
        for pno in range(1, page_count + 1):
            page = doc.load_page(pno - 1)
            raw_text = page.get_text("text")
            text = raw_text.strip() if isinstance(raw_text, str) else ""
            if not text:
                continue
            printed = labels[pno - 1] if pno - 1 < len(labels) else None
            pages.append(PageRecord(document_id=document_id, pdf_page=pno, text=text, printed_page=printed))
            page_text_by_num[pno] = text

        raw_toc = doc.get_toc(simple=True)
        for row in raw_toc:
            if len(row) < 3:
                continue
            level, raw_title, raw_page = row[0], row[1], row[2]
            title = " ".join(str(raw_title).split())
            if not title:
                continue
            pno_int = int(raw_page)
            pno = pno_int if 1 <= pno_int <= page_count else None
            printed = labels[pno - 1] if pno is not None and pno - 1 < len(labels) else None
            toc_entries.append(PdfTocEntry(level=max(1, int(level)), title=title, pdf_page=pno, printed_page=printed))

    toc_tuple = tuple(toc_entries)
    sections = _toc_to_sections(document_id, toc_tuple, page_text_by_num, page_count)
    return ExtractedPdf(
        pages=tuple(pages),
        toc=toc_tuple,
        sections=sections,
        page_count=page_count,
        has_toc=bool(toc_tuple),
        sha256=digest,
    )
