"""Fail-closed arXiv CC-BY `CorpusSource` (Atom API + OAI-PMH license verification + PDF extraction)."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from urllib.parse import urlencode

from pageground_core.corpus import CorpusSource
from pageground_core.schema import (
    DocumentRecord,
    LicenseViolationError,
    PageRecord,
    SectionRecord,
    validate_open_license,
)
from pageground_core.sources.common import (
    FetchBytesFn,
    FetchTextFn,
    PlannedTarget,
    default_fetch_bytes,
    default_fetch_text,
)
from pageground_core.sources.pdf_book import extract_pdf_pages_and_toc

DEFAULT_ARXIV_QUERY: Final[str] = 'cat:cs.CL AND (all:"retrieval-augmented" OR all:"citation" OR all:"abstention")'
ARXIV_ATOM_ENDPOINT: Final[str] = "https://export.arxiv.org/api/query"
ARXIV_OAI_ENDPOINT: Final[str] = "https://oaipmh.arxiv.org/oai"

# Fail-closed allowlist: only exact open-redistribution license URLs map to SPDX IDs.
ARXIV_OPEN_LICENSE_URLS: Final[Mapping[str, str]] = {
    "creativecommons.org/licenses/by/4.0": "CC-BY-4.0",
    "creativecommons.org/licenses/by-sa/4.0": "CC-BY-SA-4.0",
    "creativecommons.org/publicdomain/zero/1.0": "CC0-1.0",
}

_ARXIV_ID_RE = re.compile(r"arxiv\.org/abs/([^?#\s]+)", re.IGNORECASE)
_VERSION_SUFFIX_RE = re.compile(r"v\d+$")
_YEAR_RE = re.compile(r"^(\d{4})")


@dataclass(frozen=True)
class ArxivPaperMeta:
    """Metadata parsed from one arXiv Atom API `<entry>` before PDF download."""

    arxiv_id: str
    title: str
    pdf_url: str
    source_url: str
    year: int | None
    inline_license_url: str | None = None


def parse_arxiv_license_url(license_url: str | None) -> str | None:
    """Map an arXiv license URL to an allowlisted SPDX identifier, or `None` if disallowed (fail-closed)."""
    if not license_url:
        return None
    cleaned = license_url.strip().lower().rstrip("/")
    for prefix in ("https://", "http://"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    spdx = ARXIV_OPEN_LICENSE_URLS.get(cleaned)
    if spdx is None:
        return None
    return validate_open_license(spdx)


def build_arxiv_atom_url(query: str, *, start: int = 0, max_results: int = 20) -> str:
    params = urlencode({"search_query": query, "start": start, "max_results": max_results})
    return f"{ARXIV_ATOM_ENDPOINT}?{params}"


def build_arxiv_oai_url(arxiv_id: str) -> str:
    base_id = _VERSION_SUFFIX_RE.sub("", arxiv_id.strip())
    params = urlencode({"verb": "GetRecord", "metadataPrefix": "arXiv", "identifier": f"oai:arXiv.org:{base_id}"})
    return f"{ARXIV_OAI_ENDPOINT}?{params}"


def _extract_entry_pdf_url(entry: Any, arxiv_id: str) -> str:
    for link in entry.find_all("link"):
        href = str(link.get("href") or "").strip()
        link_title = str(link.get("title") or "").strip().lower()
        link_type = str(link.get("type") or "").strip().lower()
        if href and (link_title == "pdf" or link_type == "application/pdf"):
            return href
    return f"https://arxiv.org/pdf/{arxiv_id}.pdf"


def _extract_entry_year(entry: Any) -> int | None:
    published_tag = entry.find("published")
    if published_tag is None:
        return None
    year_match = _YEAR_RE.match(published_tag.get_text(" ", strip=True))
    return int(year_match.group(1)) if year_match else None


def _parse_atom_entry(entry: Any) -> ArxivPaperMeta | None:
    id_tag = entry.find("id")
    title_tag = entry.find("title")
    if id_tag is None or title_tag is None:
        return None
    raw_id_url = id_tag.get_text(" ", strip=True)
    match = _ARXIV_ID_RE.search(raw_id_url)
    arxiv_id = match.group(1).strip() if match else raw_id_url.rsplit("/", 1)[-1].strip()
    if not arxiv_id:
        return None
    title = " ".join(title_tag.get_text(" ", strip=True).split())
    lic_tag = entry.find("arxiv:license") or entry.find("license")
    inline_lic = lic_tag.get_text(" ", strip=True) if lic_tag is not None else None
    return ArxivPaperMeta(
        arxiv_id=arxiv_id,
        title=title,
        pdf_url=_extract_entry_pdf_url(entry, arxiv_id),
        source_url=f"https://arxiv.org/abs/{arxiv_id}",
        year=_extract_entry_year(entry),
        inline_license_url=inline_lic or None,
    )


def parse_arxiv_atom_feed(atom_xml: str) -> list[ArxivPaperMeta]:
    """Parse arXiv Atom API XML into `ArxivPaperMeta` entries without using unsafe XML parsers."""
    try:
        from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`beautifulsoup4`) to parse arXiv Atom feeds.") from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(atom_xml, "html.parser")
    entries: list[ArxivPaperMeta] = []
    for entry in soup.find_all("entry"):
        parsed = _parse_atom_entry(entry)
        if parsed is not None:
            entries.append(parsed)
    return entries


def parse_oai_license_url(oai_xml: str) -> str | None:
    """Extract the `<license>` URL from an arXiv OAI-PMH `GetRecord` response."""
    try:
        from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
    except ImportError as exc:  # pragma: no cover - installed in ingest/dev extras
        raise ImportError("Install `pageground-core[ingest]` (`beautifulsoup4`) to parse arXiv OAI metadata.") from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(oai_xml, "html.parser")
    lic_tag = soup.find("license")
    if lic_tag is None:
        return None
    val = lic_tag.get_text(" ", strip=True)
    return val or None


class ArxivCcBySource(CorpusSource):
    """Query arXiv Atom API, fail-closed verify CC-BY/CC0 license via OAI-PMH, and extract PDF pages."""

    def __init__(
        self,
        query: str = DEFAULT_ARXIV_QUERY,
        *,
        max_results: int = 20,
        limit: int | None = None,
        strict_license: bool = False,
        fetch_text: FetchTextFn | None = None,
        fetch_bytes: FetchBytesFn | None = None,
    ) -> None:
        if max_results < 1:
            raise ValueError("max_results must be >= 1")
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        self._query = query
        self._max_results = max_results
        self._limit = limit
        self._strict_license = strict_license
        self._fetch_text: FetchTextFn = fetch_text or default_fetch_text
        self._fetch_bytes: FetchBytesFn = fetch_bytes or default_fetch_bytes
        self.skipped_licenses: list[tuple[str, str | None]] = []

    @property
    def source_name(self) -> str:
        return "arxiv"

    def planned_targets(self) -> tuple[PlannedTarget, ...]:
        """Return planned arXiv query target descriptor without performing network I/O."""
        atom_url = build_arxiv_atom_url(self._query, max_results=self._max_results)
        return (
            PlannedTarget(
                source=self.source_name,
                target_id=f"arxiv-query(limit={self._limit if self._limit is not None else self._max_results})",
                title=f"arXiv Atom + OAI-PMH CC-BY gate ({self._query})",
                license="CC-BY-4.0|CC-BY-SA-4.0|CC0-1.0",
                url=atom_url,
            ),
        )

    def _resolve_license_url(self, paper: ArxivPaperMeta) -> str | None:
        if paper.inline_license_url:
            return paper.inline_license_url
        oai_xml = self._fetch_text(build_arxiv_oai_url(paper.arxiv_id))
        return parse_oai_license_url(oai_xml)

    def iter_documents(self) -> Iterable[tuple[DocumentRecord, Sequence[PageRecord], Sequence[SectionRecord]]]:
        self.skipped_licenses = []
        if self._limit == 0:
            return
        atom_xml = self._fetch_text(build_arxiv_atom_url(self._query, max_results=self._max_results))
        papers = parse_arxiv_atom_feed(atom_xml)
        emitted = 0
        for paper in papers:
            if self._limit is not None and emitted >= self._limit:
                break
            license_url = self._resolve_license_url(paper)
            spdx = parse_arxiv_license_url(license_url)
            if spdx is None:
                self.skipped_licenses.append((paper.arxiv_id, license_url))
                if self._strict_license:
                    raise LicenseViolationError(
                        f"arXiv {paper.arxiv_id}: license URL {license_url!r} is not an allowlisted open license"
                    )
                continue
            doc_id = f"arxiv-{paper.arxiv_id.replace('/', '-')}"
            spdx = validate_open_license(spdx, document_id=doc_id)
            pdf_bytes = self._fetch_bytes(paper.pdf_url)
            extracted = extract_pdf_pages_and_toc(pdf_bytes, doc_id)
            doc = DocumentRecord(
                document_id=doc_id,
                corpus="papers",
                title=paper.title,
                license=spdx,
                source_url=paper.source_url,
                year=paper.year,
                page_count=extracted.page_count,
                has_toc=extracted.has_toc,
                sha256=extracted.sha256,
            )
            emitted += 1
            yield doc, extracted.pages, extracted.sections
