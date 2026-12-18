"""OpenStax CC-BY-4.0 open-textbook `CorpusSource` over verified public PDF endpoints."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from pageground_core.corpus import CorpusSource
from pageground_core.schema import DocumentRecord, PageRecord, SectionRecord, validate_open_license
from pageground_core.sources.common import FetchBytesFn, PlannedTarget, default_fetch_bytes
from pageground_core.sources.pdf_book import extract_pdf_pages_and_toc


@dataclass(frozen=True)
class OpenStaxEntry:
    """One verified CC-BY-4.0 OpenStax textbook entry."""

    document_id: str
    title: str
    pdf_url: str
    source_url: str
    year: int
    license: str = "CC-BY-4.0"

    def __post_init__(self) -> None:
        validate_open_license(self.license, document_id=self.document_id)


DEFAULT_OPENSTAX_CATALOG: Final[tuple[OpenStaxEntry, ...]] = (
    OpenStaxEntry(
        document_id="openstax-calculus-volume-1",
        title="Calculus Volume 1",
        pdf_url="https://assets.openstax.org/oscms-prodcms/media/documents/CalculusVolume1-OP.pdf",
        source_url="https://openstax.org/details/books/calculus-volume-1",
        year=2016,
    ),
    OpenStaxEntry(
        document_id="openstax-introductory-statistics-2e",
        title="Introductory Statistics 2e",
        pdf_url="https://assets.openstax.org/oscms-prodcms/media/documents/IntroductoryStatistics2e-WEB.pdf",
        source_url="https://openstax.org/details/books/introductory-statistics-2e",
        year=2023,
    ),
    OpenStaxEntry(
        document_id="openstax-university-physics-volume-1",
        title="University Physics Volume 1",
        pdf_url="https://assets.openstax.org/oscms-prodcms/media/documents/UniversityPhysicsVolume1-WEB.pdf",
        source_url="https://openstax.org/details/books/university-physics-volume-1",
        year=2016,
    ),
    OpenStaxEntry(
        document_id="openstax-principles-of-economics-3e",
        title="Principles of Economics 3e",
        pdf_url="https://assets.openstax.org/oscms-prodcms/media/documents/PrinciplesofEconomics3e-WEB.pdf",
        source_url="https://openstax.org/details/books/principles-economics-3e",
        year=2022,
    ),
    OpenStaxEntry(
        document_id="openstax-precalculus-2e",
        title="Precalculus 2e",
        pdf_url="https://assets.openstax.org/oscms-prodcms/media/documents/Precalculus2e-WEB.pdf",
        source_url="https://openstax.org/details/books/precalculus-2e",
        year=2021,
    ),
)


class OpenStaxSource(CorpusSource):
    """Fetch and extract curated CC-BY-4.0 OpenStax open textbooks into verbatim page records."""

    def __init__(
        self,
        entries: Sequence[OpenStaxEntry] = DEFAULT_OPENSTAX_CATALOG,
        *,
        limit: int | None = None,
        fetch_bytes: FetchBytesFn | None = None,
    ) -> None:
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        self._entries = tuple(entries[:limit] if limit is not None else entries)
        self._fetch_bytes: FetchBytesFn = fetch_bytes or default_fetch_bytes

    @property
    def source_name(self) -> str:
        return "openstax"

    def planned_targets(self) -> tuple[PlannedTarget, ...]:
        """Return planned CC-BY-4.0 textbook targets without performing network I/O."""
        return tuple(
            PlannedTarget(
                source=self.source_name,
                target_id=entry.document_id,
                title=entry.title,
                license=entry.license,
                url=entry.pdf_url,
            )
            for entry in self._entries
        )

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        for entry in self._entries:
            spdx = validate_open_license(entry.license, document_id=entry.document_id)
            pdf_bytes = self._fetch_bytes(entry.pdf_url)
            extracted = extract_pdf_pages_and_toc(pdf_bytes, entry.document_id)
            doc = DocumentRecord(
                document_id=entry.document_id,
                corpus="books",
                title=entry.title,
                license=spdx,
                source_url=entry.source_url,
                year=entry.year,
                page_count=extracted.page_count,
                has_toc=extracted.has_toc,
                sha256=extracted.sha256,
            )
            yield doc, extracted.pages, extracted.sections
