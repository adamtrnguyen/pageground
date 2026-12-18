"""Open-license `CorpusSource` implementations (OpenStax CC-BY books, arXiv CC-BY papers, pinned docs)."""

from pageground_core.sources.arxiv import (
    ARXIV_OPEN_LICENSE_URLS,
    DEFAULT_ARXIV_QUERY,
    ArxivCcBySource,
    ArxivPaperMeta,
    build_arxiv_atom_url,
    build_arxiv_oai_url,
    parse_arxiv_atom_feed,
    parse_arxiv_license_url,
    parse_oai_license_url,
)
from pageground_core.sources.common import (
    FetchBytesFn,
    FetchTextFn,
    PlannedTarget,
    default_fetch_bytes,
    default_fetch_text,
)
from pageground_core.sources.openstax import (
    DEFAULT_OPENSTAX_CATALOG,
    OpenStaxEntry,
    OpenStaxSource,
)
from pageground_core.sources.pdf_book import (
    ExtractedPdf,
    PdfTocEntry,
    extract_pdf_pages_and_toc,
    read_pdf_page_labels,
)
from pageground_core.sources.pinned_docs import (
    DEFAULT_PINNED_DOCS,
    ParsedHtmlDoc,
    PinnedDocSpec,
    PinnedDocsSource,
    parse_html_sections,
)

__all__ = [
    "ARXIV_OPEN_LICENSE_URLS",
    "DEFAULT_ARXIV_QUERY",
    "DEFAULT_OPENSTAX_CATALOG",
    "DEFAULT_PINNED_DOCS",
    "ArxivCcBySource",
    "ArxivPaperMeta",
    "ExtractedPdf",
    "FetchBytesFn",
    "FetchTextFn",
    "OpenStaxEntry",
    "OpenStaxSource",
    "ParsedHtmlDoc",
    "PdfTocEntry",
    "PinnedDocSpec",
    "PinnedDocsSource",
    "PlannedTarget",
    "build_arxiv_atom_url",
    "build_arxiv_oai_url",
    "default_fetch_bytes",
    "default_fetch_text",
    "extract_pdf_pages_and_toc",
    "parse_arxiv_atom_feed",
    "parse_arxiv_license_url",
    "parse_html_sections",
    "parse_oai_license_url",
    "read_pdf_page_labels",
]
